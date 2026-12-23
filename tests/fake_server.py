"""A stand-in OpenAI-compatible completions server for testing the harness without a GPU.

Streams one SSE chunk per token with a fixed prefill delay and per-token delay, supports
``echo`` + ``logprobs`` (for the perplexity path) and ``/health`` / ``/version``. Its
numbers mean nothing; it exists so the pipeline can be exercised end to end.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PREFILL_S_PER_TOKEN = 2e-6
DECODE_S_PER_TOKEN = 2e-3
# Set to N to make every Nth generated token one that the scoring pass does not rank first,
# as a damaged KV cache would.
BREAK_EVERY = 0
GOOD_ID, BAD_ID = 7, 666

# Minimal engine state exposed on /metrics with vLLM's metric names and types, so the
# server-metrics scraper can be tested end to end. Values follow the fake's own traffic.
_STATE = {"running": 0, "prompt_tokens": 0, "generation_tokens": 0, "requests": 0}
_LOCK = threading.Lock()


def metrics_text() -> str:
    with _LOCK:
        s = dict(_STATE)
    lab = '{engine="0",model_name="fake"}'
    return (
        "# HELP vllm:num_requests_running Number of requests in model execution batches.\n"
        "# TYPE vllm:num_requests_running gauge\n"
        f"vllm:num_requests_running{lab} {s['running']}\n"
        "# TYPE vllm:num_requests_waiting gauge\n"
        f"vllm:num_requests_waiting{lab} 0.0\n"
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        f"vllm:kv_cache_usage_perc{lab} {min(1.0, s['running'] / 64):.4f}\n"
        "# TYPE vllm:prompt_tokens counter\n"
        f"vllm:prompt_tokens_total{lab} {float(s['prompt_tokens'])}\n"
        f"vllm:prompt_tokens_created{lab} 1.7e9\n"
        "# TYPE vllm:generation_tokens counter\n"
        f"vllm:generation_tokens_total{lab} {float(s['generation_tokens'])}\n"
        "# TYPE vllm:num_preemptions counter\n"
        f"vllm:num_preemptions_total{lab} 0.0\n"
        "# TYPE vllm:time_to_first_token_seconds histogram\n"
        f'vllm:time_to_first_token_seconds_bucket{{engine="0",le="+Inf",model_name="fake"}} '
        f"{float(s['requests'])}\n"
        f"vllm:time_to_first_token_seconds_count{lab} {float(s['requests'])}\n"
        f"vllm:time_to_first_token_seconds_sum{lab} {s['requests'] * 0.001}\n"
    )


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({})
        elif self.path == "/version":
            self._json({"version": "fake-0"})
        elif self.path == "/metrics":
            body = metrics_text().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["prompt"]
        n_in = len(prompt) if isinstance(prompt, list) else max(1, len(prompt) // 4)
        n_out = int(req.get("max_tokens", 16))
        if not req.get("stream"):
            choice = {"text": " fake" * n_out, "index": 0}
            if req.get("return_token_ids"):
                choice["prompt_token_ids"] = [GOOD_ID] * n_in
                choice["token_ids"] = [BAD_ID if BREAK_EVERY and i % BREAK_EVERY == BREAK_EVERY - 1
                                       else GOOD_ID for i in range(n_out)]
            if req.get("echo") and req.get("logprobs") is not None:
                ids = prompt if isinstance(prompt, list) else [GOOD_ID] * n_in
                choice["logprobs"] = {
                    "token_logprobs": [None] + [-2.0] * (n_in - 1) + [-1.0],
                    "top_logprobs": [None] + [{"top": -0.5, "tok": -2.0} if t == BAD_ID else {"tok": -2.0}
                                              for t in ids[1:]] + [{"tok": -1.0}]}
            self._json({"choices": [choice]})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(obj):
            data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        with _LOCK:
            _STATE["running"] += 1
        try:
            time.sleep(n_in * PREFILL_S_PER_TOKEN)
            for _ in range(n_out):
                send({"choices": [{"text": " tok", "index": 0}]})
                time.sleep(DECODE_S_PER_TOKEN)
        finally:
            with _LOCK:
                _STATE["running"] -= 1
                _STATE["requests"] += 1
                _STATE["prompt_tokens"] += n_in
                _STATE["generation_tokens"] += n_out
        send({"choices": [], "usage": {"prompt_tokens": n_in, "completion_tokens": n_out}})
        send(b"[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def start(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


if __name__ == "__main__":
    s, url = start(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    print(url)
    s.serve_forever()
