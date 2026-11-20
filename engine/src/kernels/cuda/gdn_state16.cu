// src/kernels/cuda/gdn_state16.cu - expand/compress between fp16 GDN state storage and fp32 scratch.
// Used at the prefill chunk boundary (the prefill recurrence variants keep their fp32 state math untouched)
// and for device-side checkpoint copies. Elementwise, one thread per value.
#include "strata/kernels/gdn_state16.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

__global__ void expand_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void compress_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "strata: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void gdn_state_expand(const void* src16, float* dst32, size_t n, void* stream) {
    if (n == 0) return;
    const size_t blocks = (n + 255) / 256;
    expand_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>((const __half*) src16, dst32, n);
    check("gdn_state_expand");
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "strata: gdn_state_expand sync: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void gdn_state_compress(const float* src32, void* dst16, size_t n, void* stream) {
    if (n == 0) return;
    const size_t blocks = (n + 255) / 256;
    compress_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(src32, (__half*) dst16, n);
    check("gdn_state_compress");
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "strata: gdn_state_compress sync: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

}  // namespace strata::kernels
