// gdn_state16_parity: fp16 GDN state storage against fp32, same fp32 arithmetic (HyperQwen port gate).
//
// Runs the decode recurrence (plain gdn_step, fused step+norm, native step), the conv step and the verify
// commit over a synthetic horizon from identical initial state and identical per-step inputs, and bounds the
// accumulated fp16 storage rounding. Also checks the host half<->float converters (checkpoint path) bit-match
// the device's __float2half_rn / __half2float, including subnormals and round-to-even ties.
//
// SKIP 77 when no CUDA device is present.
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn_state16.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {

constexpr int S = 128, HK = 16, HV = 48;
constexpr int C = 2 * S * HK + S * HV;   // ssm_conv_channels = 10240
constexpr int REC = S * HV * S;          // recurrence values per layer
constexpr int NSTEP = 300;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "gdn_state16_parity: %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(1); } } while (0)

struct Dev {
    float *st32 = nullptr, *st16x = nullptr;   // fp32 state, and the fp16 state expanded back for comparison
    __half *st16 = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr, *beta = nullptr;
    float *z = nullptr, *gamma = nullptr, *y32 = nullptr, *y16 = nullptr, *o = nullptr;
    float *conv32 = nullptr, *conv16x = nullptr, *x = nullptr, *kw = nullptr, *cout = nullptr;
    __half *conv16 = nullptr;
    float *hbuf = nullptr, *vgate = nullptr, *vbeta = nullptr;
    int32_t *keep = nullptr;
    void alloc() {
        CK(cudaMalloc(&st32, REC * 4)); CK(cudaMalloc(&st16x, REC * 4)); CK(cudaMalloc(&st16, REC * 2));
        CK(cudaMalloc(&q, S * HK * 4)); CK(cudaMalloc(&k, S * HK * 4)); CK(cudaMalloc(&v, S * HV * 4));
        CK(cudaMalloc(&gate, HV * 4)); CK(cudaMalloc(&beta, HV * 4));
        CK(cudaMalloc(&z, S * HV * 4)); CK(cudaMalloc(&gamma, S * 4));
        CK(cudaMalloc(&y32, S * HV * 4)); CK(cudaMalloc(&y16, S * HV * 4)); CK(cudaMalloc(&o, S * HV * 4));
        CK(cudaMalloc(&conv32, C * 3 * 4)); CK(cudaMalloc(&conv16x, C * 3 * 4)); CK(cudaMalloc(&conv16, C * 3 * 2));
        CK(cudaMalloc(&x, C * 4)); CK(cudaMalloc(&kw, C * 4 * 4)); CK(cudaMalloc(&cout, C * 4));
        CK(cudaMalloc(&hbuf, 4 * C * 4)); CK(cudaMalloc(&vgate, 4 * HV * 4)); CK(cudaMalloc(&vbeta, 4 * HV * 4));
        CK(cudaMalloc(&keep, 4));
    }
};

// max |a-b| / max(1, |a|) over the vector, plus finiteness
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        const double d = std::fabs((double) a[i] - b[i]) / std::fmax(1.0, std::fabs((double) a[i]));
        if (d > worst) worst = d;
    }
    return worst;
}

std::vector<float> down(const float* d, size_t n) {
    std::vector<float> h(n);
    CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
    return h;
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        std::printf("gdn_state16_parity: no CUDA device, skip\n");
        return 77;
    }
    CK(cudaSetDevice(0));
    cudaStream_t nst = nullptr;
    CK(cudaStreamCreate(&nst));   // native_gdn_step requires a nonnull ordered stream
    Dev d;
    d.alloc();
    std::mt19937 rng(12345);
    std::normal_distribution<float> n01(0.0f, 0.1f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    // identical initial state in both storages
    std::vector<float> init(REC);
    for (auto& x : init) x = n01(rng) * 0.01f;
    CK(cudaMemcpy(d.st32, init.data(), REC * 4, cudaMemcpyHostToDevice));
    gdn_state_compress(d.st32, d.st16, REC, nullptr);
    std::vector<float> cinit(C * 3, 0.0f);
    CK(cudaMemcpy(d.conv32, cinit.data(), C * 3 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.conv16, cinit.data(), C * 3 * 2, cudaMemcpyHostToDevice));   // zeros: same bits either width
    std::vector<float> gamma(S, 1.0f);
    CK(cudaMemcpy(d.gamma, gamma.data(), S * 4, cudaMemcpyHostToDevice));
    std::vector<float> kw(C * 4);
    for (auto& x : kw) x = n01(rng);
    CK(cudaMemcpy(d.kw, kw.data(), C * 4 * 4, cudaMemcpyHostToDevice));

    GdnShapes shapes;
    shapes.S = S; shapes.h_k = HK; shapes.h_v = HV;

    double worst_step = 0, worst_fused = 0, worst_native = 0, worst_conv = 0, worst_y = 0;
    for (int t = 0; t < NSTEP; ++t) {
        std::vector<float> q(S * HK), k(S * HK), v(S * HV), g(HV), b(HV), z(S * HV), x(C);
        for (auto& a : q) a = n01(rng);
        for (auto& a : k) a = n01(rng);
        for (auto& a : v) a = n01(rng);
        for (auto& a : g) a = -0.02f - 0.4f * u01(rng);   // decay in (exp(-0.42), exp(-0.02))
        for (auto& a : b) a = 0.1f + 0.8f * u01(rng);
        for (auto& a : z) a = n01(rng);
        for (auto& a : x) a = n01(rng);
        CK(cudaMemcpy(d.q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.k, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.v, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.gate, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.beta, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.z, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));

        // plain decode step
        gdn_state16_set_enabled(false);
        gdn_step(d.st32, d.q, d.k, d.v, d.gate, d.beta, d.o, shapes, nullptr);
        gdn_state16_set_enabled(true);
        gdn_step(d.st16, d.q, d.k, d.v, d.gate, d.beta, d.o, shapes, nullptr);
        gdn_state16_set_enabled(false);

        // fused step + norm (outputs compared too)
        fused_gdn_step_norm(d.st32, d.q, d.k, d.v, d.gate, d.beta, d.z, d.gamma, 1e-6f, d.y32, HK, HV, nullptr);
        gdn_state16_set_enabled(true);
        fused_gdn_step_norm(d.st16, d.q, d.k, d.v, d.gate, d.beta, d.z, d.gamma, 1e-6f, d.y16, HK, HV, nullptr);
        gdn_state16_set_enabled(false);

        // conv step
        gdn_conv_step(d.conv32, d.x, d.kw, d.cout, C, 4, nullptr);
        gdn_state16_set_enabled(true);
        gdn_conv_step(d.conv16, d.x, d.kw, d.cout, C, 4, nullptr);
        gdn_state16_set_enabled(false);

        if (t == NSTEP - 1) {
            gdn_state_expand(d.st16, d.st16x, REC, nullptr);
            worst_step = rel_err(down(d.st32, REC), down(d.st16x, REC));
            worst_y = rel_err(down(d.y32, S * HV), down(d.y16, S * HV));
            gdn_state_expand(d.conv16, d.conv16x, C * 3, nullptr);
            worst_conv = rel_err(down(d.conv32, C * 3), down(d.conv16x, C * 3));
        }
    }
    std::printf("gdn_state16_parity: %d steps: state rel_err %.3e, fused-y %.3e, conv %.3e\n",
                NSTEP, worst_step, worst_y, worst_conv);
    if (worst_step > 2e-2 || worst_y > 2e-2 || worst_conv > 2e-3) {
        std::fprintf(stderr, "gdn_state16_parity: FAIL bound\n");
        return 1;
    }

    // native step parity (fresh identical state)
    CK(cudaMemcpy(d.st32, init.data(), REC * 4, cudaMemcpyHostToDevice));
    gdn_state_compress(d.st32, d.st16, REC, nullptr);
    for (int t = 0; t < 50; ++t) {
        native_gdn_step(d.st32, d.q, d.k, d.v, d.gate, d.beta, d.o, shapes, nst);
        gdn_state16_set_enabled(true);
        native_gdn_step(d.st16, d.q, d.k, d.v, d.gate, d.beta, d.o, shapes, nst);
        gdn_state16_set_enabled(false);
    }
    CK(cudaStreamSynchronize(nst));
    gdn_state_expand(d.st16, d.st16x, REC, nullptr);
    worst_native = rel_err(down(d.st32, REC), down(d.st16x, REC));
    std::printf("gdn_state16_parity: native 50 steps rel_err %.3e\n", worst_native);
    if (worst_native > 2e-2) return 1;

    // verify commit parity: 4-row window, n_keep = 4, from identical state
    CK(cudaMemcpy(d.st32, init.data(), REC * 4, cudaMemcpyHostToDevice));
    gdn_state_compress(d.st32, d.st16, REC, nullptr);
    std::vector<float> hb(4 * C), vg(4 * HV), vb(4 * HV);
    for (auto& a : hb) a = n01(rng);
    for (auto& a : vg) a = -0.02f - 0.4f * u01(rng);
    for (auto& a : vb) a = 0.1f + 0.8f * u01(rng);
    CK(cudaMemcpy(d.hbuf, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.vgate, vg.data(), vg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.vbeta, vb.data(), vb.size() * 4, cudaMemcpyHostToDevice));
    int32_t keep = 4;
    CK(cudaMemcpy(d.keep, &keep, 4, cudaMemcpyHostToDevice));
    gdn_step_norm_multi(d.st32, d.hbuf, C, d.vgate, d.vbeta, d.z, d.gamma, 1e-6f, d.y32, HK, HV, 4, d.keep, nullptr, 4);
    gdn_state16_set_enabled(true);
    gdn_step_norm_multi(d.st16, d.hbuf, C, d.vgate, d.vbeta, d.z, d.gamma, 1e-6f, d.y16, HK, HV, 4, d.keep, nullptr, 4);
    gdn_state16_set_enabled(false);
    gdn_state_expand(d.st16, d.st16x, REC, nullptr);
    const double worst_commit = rel_err(down(d.st32, REC), down(d.st16x, REC));
    std::printf("gdn_state16_parity: verify commit rel_err %.3e\n", worst_commit);
    if (worst_commit > 2e-2) return 1;

    // host converters bit-match the device, including subnormals and ties
    std::vector<float> vals;
    std::mt19937 r2(777);
    std::uniform_real_distribution<float> wide(-70000.0f, 70000.0f);
    for (int i = 0; i < 100000; ++i) vals.push_back(wide(r2));
    for (int e = -24; e <= 15; ++e)
        for (int m = 0; m < 64; ++m) {
            vals.push_back(std::ldexp(1.0f + m / 32.0f, e));          // mantissa patterns incl. ties
            vals.push_back(std::ldexp(1.0f + (m + 0.5f) / 32.0f, e)); // exact halfway cases
            vals.push_back(-std::ldexp(1.0f + m / 32.0f, e));
        }
    vals.push_back(0.0f); vals.push_back(-0.0f);
    float* dv = nullptr;
    __half* dh = nullptr;
    float* db = nullptr;
    CK(cudaMalloc(&dv, vals.size() * 4)); CK(cudaMalloc(&dh, vals.size() * 2)); CK(cudaMalloc(&db, vals.size() * 4));
    CK(cudaMemcpy(dv, vals.data(), vals.size() * 4, cudaMemcpyHostToDevice));
    gdn_state_compress(dv, dh, vals.size(), nullptr);
    gdn_state_expand(dh, db, vals.size(), nullptr);
    std::vector<uint16_t> devh(vals.size());
    CK(cudaMemcpy(devh.data(), dh, vals.size() * 2, cudaMemcpyDeviceToHost));
    const std::vector<float> devb = down(db, vals.size());
    size_t mism_h = 0, mism_f = 0;
    for (size_t i = 0; i < vals.size(); ++i) {
        if (gdn_f2h(vals[i]) != devh[i]) ++mism_h;
        if (gdn_h2f(devh[i]) != devb[i]) ++mism_f;
    }
    std::printf("gdn_state16_parity: host converters: f2h mismatches %zu, h2f mismatches %zu (of %zu)\n",
                mism_h, mism_f, vals.size());
    if (mism_h || mism_f) return 1;

    std::printf("gdn_state16_parity: PASS\n");
    return 0;
}
