#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void init_kernel(float* values, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) values[i] = static_cast<float>((i % 17) + 1) * 0.01f;
}

static bool hip_check(hipError_t status, const char* operation) {
    if (status == hipSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
    return false;
}

static bool blas_check(rocblas_status status, const char* operation) {
    if (status == rocblas_status_success) return true;
    std::fprintf(stderr, "%s: rocBLAS status %d\n", operation, static_cast<int>(status));
    return false;
}

int main() {
    constexpr rocblas_int n = 4096;
    constexpr int warmups = 3;
    constexpr int repetitions = 10;
    constexpr int trials = 5;
    size_t bytes = static_cast<size_t>(n) * n * sizeof(float);
    float *a = nullptr, *b = nullptr, *c = nullptr;
    if (!hip_check(hipMalloc(&a, bytes), "hipMalloc A")) return 1;
    if (!hip_check(hipMalloc(&b, bytes), "hipMalloc B")) return 1;
    if (!hip_check(hipMalloc(&c, bytes), "hipMalloc C")) return 1;
    unsigned int blocks = static_cast<unsigned int>((static_cast<size_t>(n) * n + 255) / 256);
    init_kernel<<<blocks, 256>>>(a, static_cast<size_t>(n) * n);
    init_kernel<<<blocks, 256>>>(b, static_cast<size_t>(n) * n);
    if (!hip_check(hipMemset(c, 0, bytes), "hipMemset C")) return 1;
    if (!hip_check(hipDeviceSynchronize(), "input initialization")) return 1;
    rocblas_handle handle;
    if (!blas_check(rocblas_create_handle(&handle), "rocblas_create_handle")) return 1;
    const float alpha = 1.0f, beta = 0.0f;
    auto gemm = [&]() {
        return rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
            n, n, n, &alpha, a, n, b, n, &beta, c, n);
    };
    for (int i = 0; i < warmups; ++i) {
        if (!blas_check(gemm(), "warm-up SGEMM")) return 1;
    }
    if (!hip_check(hipDeviceSynchronize(), "warm-up synchronize")) return 1;
    hipEvent_t start, stop;
    if (!hip_check(hipEventCreate(&start), "hipEventCreate start")) return 1;
    if (!hip_check(hipEventCreate(&stop), "hipEventCreate stop")) return 1;
    std::vector<double> rates;
    for (int trial = 0; trial < trials; ++trial) {
        if (!hip_check(hipEventRecord(start), "hipEventRecord start")) return 1;
        for (int i = 0; i < repetitions; ++i) {
            if (!blas_check(gemm(), "SGEMM")) return 1;
        }
        if (!hip_check(hipEventRecord(stop), "hipEventRecord stop")) return 1;
        if (!hip_check(hipEventSynchronize(stop), "hipEventSynchronize")) return 1;
        float elapsed_ms = 0;
        if (!hip_check(hipEventElapsedTime(&elapsed_ms, start, stop), "hipEventElapsedTime")) return 1;
        double tflops = (2.0 * n * n * n * repetitions) / (elapsed_ms * 1.0e9);
        rates.push_back(tflops);
        std::printf("trial=%d elapsed_ms=%.3f effective_sgemm_TFLOP_s=%.2f\n", trial + 1, elapsed_ms, tflops);
    }
    float sample = 0;
    if (!hip_check(hipMemcpy(&sample, c, sizeof(float), hipMemcpyDeviceToHost), "copy output sample")) return 1;
    if (!std::isfinite(sample) || sample <= 0.0f) return 3;
    std::printf("output_validation=pass c00=%.6g\n", sample);
    std::sort(rates.begin(), rates.end());
    std::printf("dtype=fp32 matrix=%dx%dx%d warmups=%d repetitions_per_trial=%d trials=%d median_TFLOP_s=%.2f\n", n, n, n, warmups, repetitions, trials, rates[rates.size() / 2]);
    static_cast<void>(hipEventDestroy(start));
    static_cast<void>(hipEventDestroy(stop));
    if (!blas_check(rocblas_destroy_handle(handle), "rocblas_destroy_handle")) return 1;
    static_cast<void>(hipFree(a));
    static_cast<void>(hipFree(b));
    static_cast<void>(hipFree(c));
    return 0;
}
