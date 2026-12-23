// Native load generator: the timed part of a benchmark cell, without Python in the loop.
//
// Why it exists: a Python asyncio client shares one core and one GIL across every
// in-flight stream; under high concurrency its own scheduling delay lands in the measured
// TTFT/ITL. Running the same cell with both generators measures that client overhead
// (journal entry 01) instead of assuming it away.
//
// Usage: loadgen <url> <requests.tsv> <results.tsv> <concurrency>
//   requests.tsv : idx \t send_offset_ns \t json_body          (written by run_sweep.py)
//   results.tsv  : idx \t t_send_ns \t http_status \t chunk_ts_ns,chunk_ts_ns,...
//   concurrency  : N > 0 = closed loop with N workers; 0 = open loop at the given offsets
//
// All timestamps come from one steady clock with a common origin; only differences are
// meaningful. Dependencies: libcurl and a C++17 compiler.
#include <curl/curl.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static Clock::time_point g_t0;

static inline long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - g_t0).count();
}

struct Req {
    long idx = 0;
    long long offset_ns = 0;
    std::string body;
};

struct Res {
    long idx = 0;
    long long t_send = 0;
    long status = 0;
    std::vector<long long> chunks;
    std::string pending;  // partial SSE line carried across callbacks
};

// A chunk counts as a token event when it is an SSE data line carrying non-empty "text".
// The final usage-only chunk (choices: []) and [DONE] are not tokens.
static bool is_token_line(const std::string& line) {
    if (line.rfind("data:", 0) != 0) return false;
    if (line.find("[DONE]") != std::string::npos) return false;
    if (line.find("\"text\"") == std::string::npos) return false;
    if (line.find("\"text\":\"\"") != std::string::npos) return false;
    if (line.find("\"text\": \"\"") != std::string::npos) return false;
    return true;
}

static size_t on_data(char* ptr, size_t size, size_t nmemb, void* userdata) {
    const long long t = now_ns();  // one timestamp per network read, taken first
    auto* r = static_cast<Res*>(userdata);
    const size_t n = size * nmemb;
    r->pending.append(ptr, n);
    size_t pos;
    while ((pos = r->pending.find('\n')) != std::string::npos) {
        std::string line = r->pending.substr(0, pos);
        r->pending.erase(0, pos + 1);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (is_token_line(line)) r->chunks.push_back(t);
    }
    return n;
}

// ponytail: one easy handle (and therefore one TCP connection) per request; the
// handshake is included in TTFT, which is negligible on loopback but not across a
// network. Path out: a per-worker reused handle in closed-loop mode, or the multi API.
static void do_request(const std::string& url, const Req& q, Res& r) {
    CURL* c = curl_easy_init();
    curl_slist* headers = curl_slist_append(nullptr, "Content-Type: application/json");
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, q.body.c_str());
    curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, static_cast<long>(q.body.size()));
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_data);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &r);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_TCP_NODELAY, 1L);
    r.idx = q.idx;
    r.t_send = now_ns();
    const CURLcode rc = curl_easy_perform(c);
    if (rc == CURLE_OK) {
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &r.status);
    } else {
        r.status = -static_cast<long>(rc);
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(c);
}

static bool read_requests(const char* path, std::vector<Req>& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        const size_t a = line.find('\t');
        const size_t b = (a == std::string::npos) ? a : line.find('\t', a + 1);
        if (b == std::string::npos) continue;
        Req q;
        q.idx = std::stol(line.substr(0, a));
        q.offset_ns = std::stoll(line.substr(a + 1, b - a - 1));
        q.body = line.substr(b + 1);
        out.push_back(std::move(q));
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: loadgen <url> <requests.tsv> <results.tsv> <concurrency>\n";
        return 2;
    }
    const std::string url = argv[1];
    const int concurrency = std::stoi(argv[4]);
    std::vector<Req> reqs;
    if (!read_requests(argv[2], reqs)) {
        std::cerr << "cannot read " << argv[2] << "\n";
        return 1;
    }
    std::vector<Res> res(reqs.size());

    curl_global_init(CURL_GLOBAL_DEFAULT);
    g_t0 = Clock::now();

    if (concurrency > 0) {  // closed loop
        std::atomic<size_t> next{0};
        std::vector<std::thread> workers;
        for (int w = 0; w < concurrency; ++w) {
            workers.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < reqs.size();) do_request(url, reqs[i], res[i]);
            });
        }
        for (auto& t : workers) t.join();
    } else {  // open loop: send at the scheduled offset whatever the server is doing
        std::vector<std::thread> inflight;
        inflight.reserve(reqs.size());
        for (size_t i = 0; i < reqs.size(); ++i) {
            std::this_thread::sleep_until(g_t0 + std::chrono::nanoseconds(reqs[i].offset_ns));
            inflight.emplace_back(do_request, std::cref(url), std::cref(reqs[i]), std::ref(res[i]));
        }
        for (auto& t : inflight) t.join();
    }
    curl_global_cleanup();

    std::FILE* f = std::fopen(argv[3], "w");
    if (!f) {
        std::cerr << "cannot write " << argv[3] << "\n";
        return 1;
    }
    for (const Res& r : res) {
        std::fprintf(f, "%ld\t%lld\t%ld\t", r.idx, r.t_send, r.status);
        for (size_t k = 0; k < r.chunks.size(); ++k) {
            std::fprintf(f, k ? ",%lld" : "%lld", r.chunks[k]);
        }
        std::fputc('\n', f);
    }
    std::fclose(f);
    return 0;
}
