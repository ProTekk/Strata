// include/strata/kernels/gdn_state16.hpp - fp16 GDN recurrent-state storage (HyperQwen port, 2026-11-19).
//
// The GDN state (recurrence + conv history) is stored as IEEE half when the flag is on; every kernel keeps its
// arithmetic in FP32 (load -> fp32 registers -> compute -> round-to-nearest-even store), the same trade
// HyperQwen measured on Qwen3.8-27B (perplexity unchanged to three decimals, fp16 over bf16 for the 10-bit
// mantissa). Storage halves the per-step state traffic and the per-slot VRAM; the checkpoint image stays FP32
// on disk (converted at save/restore), so parked conversations remain format-compatible.
//
// The flag is process-wide and set once at boot (generate.cpp --gdn-state-fp16 / STRATA_GDN_STATE_FP16) BEFORE
// any session is carved: session_bytes/session_init and every kernel wrapper read the same element size.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

namespace strata::kernels {

inline std::atomic<bool> g_gdn_state16{false};
inline void gdn_state16_set_enabled(bool v) { g_gdn_state16.store(v, std::memory_order_relaxed); }
inline bool gdn_state16_enabled() { return g_gdn_state16.load(std::memory_order_relaxed); }
/// Bytes one state VALUE occupies (recurrence and conv history alike).
inline size_t gdn_state_elem() { return gdn_state16_enabled() ? 2 : 4; }

// Device-side expand/compress (prefill's fp32 scratch boundary, checkpoint device copies).
void gdn_state_expand(const void* src16, float* dst32, size_t n, void* stream);
void gdn_state_compress(const float* src32, void* dst16, size_t n, void* stream);

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ float gdn_ld(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float gdn_ld(const __half* p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ void gdn_st(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void gdn_st(__half* p, size_t i, float v) { p[i] = __float2half_rn(v); }
#endif

// Host-side half<->float (checkpoint conversion), round-to-nearest-even, matching __float2half_rn.
inline float gdn_h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else {
            exp = 113;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3ffu;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) f = sign | 0x7f800000u | (man << 13);
    else f = sign | ((exp + 112) << 23) | (man << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t gdn_f2h(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xffu);
    uint32_t man = x & 0x7fffffu;
    if (exp == 255) return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0u));
    const int32_t e = exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t half = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) e << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t) (sign | half);
}

}  // namespace strata::kernels
