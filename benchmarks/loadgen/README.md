# loadgen — native load generator

Same cells as the Python client, with the timed path in C++ (libcurl, one thread per
in-flight request). Use it to measure how much of the reported tail is the client.

```bash
sudo apt-get install -y libcurl4-openssl-dev cmake g++
cmake -S benchmarks/loadgen -B benchmarks/loadgen/build
cmake --build benchmarks/loadgen/build
python -m benchmarks.run_sweep --config configs/sweeps/01-baseline-prefill-vs-decode.yaml --loadgen native
```

Known limits (also marked `ponytail:` in the source):
- one TCP connection per request (handshake included in TTFT);
- output length is taken as the requested length, which is exact on vLLM because the
  harness sends `ignore_eos` + `min_tokens`; on other engines compare `n_chunks`.
