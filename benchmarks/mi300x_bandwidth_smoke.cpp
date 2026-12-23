#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void copy_kernel(const float* src, float* dst, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}

static bool check(hipError_t status, const char* operation) {
    if (status == hipSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
    return false;
}

int main(int argc, char** argv) {
    size_t bytes = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 256ULL * 1024 * 1024;
    int repetitions = argc > 2 ? std::atoi(argv[2]) : 100;
    int trials = argc > 3 ? std::atoi(argv[3]) : 5;
    if (bytes < sizeof(float) || repetitions < 1 || trials < 1) return 2;
    size_t count = bytes / sizeof(float);
    bytes = count * sizeof(float);
    float* src = nullptr;
    float* dst = nullptr;
    if (!check(hipMalloc(&src, bytes), "hipMalloc src")) return 1;
    if (!check(hipMalloc(&dst, bytes), "hipMalloc dst")) return 1;
    if (!check(hipMemset(src, 0x3f, bytes), "hipMemset")) return 1;
    hipEvent_t start, stop;
    if (!check(hipEventCreate(&start), "hipEventCreate start")) return 1;
    if (!check(hipEventCreate(&stop), "hipEventCreate stop")) return 1;
    unsigned int blocks = static_cast<unsigned int>((count + 255) / 256);
    for (int i = 0; i < 10; ++i) copy_kernel<<<blocks, 256>>>(src, dst, count);
    if (!check(hipDeviceSynchronize(), "warm-up synchronize")) return 1;
    std::vector<double> bandwidths;
    for (int trial = 0; trial < trials; ++trial) {
        if (!check(hipEventRecord(start), "hipEventRecord start")) return 1;
        for (int i = 0; i < repetitions; ++i) copy_kernel<<<blocks, 256>>>(src, dst, count);
        if (!check(hipEventRecord(stop), "hipEventRecord stop")) return 1;
        if (!check(hipEventSynchronize(stop), "hipEventSynchronize")) return 1;
        float elapsed_ms = 0;
        if (!check(hipEventElapsedTime(&elapsed_ms, start, stop), "hipEventElapsedTime")) return 1;
        double gb_s = (2.0 * static_cast<double>(bytes) * repetitions) / (elapsed_ms * 1.0e6);
        bandwidths.push_back(gb_s);
        std::printf("trial=%d elapsed_ms=%.3f effective_copy_GB_s=%.2f\n", trial + 1, elapsed_ms, gb_s);
    }
    float src_sample = 0, dst_sample = 0;
    if (!check(hipMemcpy(&src_sample, src, sizeof(float), hipMemcpyDeviceToHost), "copy source sample")) return 1;
    if (!check(hipMemcpy(&dst_sample, dst, sizeof(float), hipMemcpyDeviceToHost), "copy destination sample")) return 1;
    if (src_sample != dst_sample) return 3;
    std::printf("copy_validation=pass sample=%.6g\n", dst_sample);
    std::sort(bandwidths.begin(), bandwidths.end());
    std::printf("bytes_per_buffer=%zu repetitions_per_trial=%d trials=%d median_effective_copy_GB_s=%.2f\n", bytes, repetitions, trials, bandwidths[bandwidths.size() / 2]);
    static_cast<void>(hipEventDestroy(start));
    static_cast<void>(hipEventDestroy(stop));
    static_cast<void>(hipFree(src));
    static_cast<void>(hipFree(dst));
    return 0;
}
