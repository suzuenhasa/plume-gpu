// ============================================================================
// emit-v3-gpu — Complete NASA EMIT v3 Full-Spectrum (212-Band) GPU Engine +
//               Non-Linear HITRAN2020 Curve-of-Growth IMAP-DOAS +
//               DiffMF (D1/D2) + Per-Pixel Uncertainty & Sensitivity +
//               Coastal/Cloudy Column Pooling + Live Cloud/Water/Flare Masks +
//               Live 940nm PWV + Native North-Up GLT GeoTIFF Export
//               (plume-gpu/cuda/emit_v3_full212_gpu.cu)
//
// Zero FP64 hardware instructions (FP64_OPS = 0 via Dekker-Knuth df64!)
// Zero disk used for raw 1.77 GB NASA EMIT_L1B_RAD HDF5 streams!
// ============================================================================
#include <cuda_runtime.h>
#include <hdf5.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <vector>
#include "df64.cuh"
#include "s5p_s3_vfd.hpp"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t LUT212_MAGIC = 0x45323132u; // "E212"
static constexpr uint32_t PLUME_MAGIC  = 0x504C4D45u; // "PLME"
static constexpr int M_MAX    = 224;
static constexpr int N_G_MAX  = 32;
static constexpr int N_PWV_MAX = 8;
static constexpr int B_COL    = 64;   // Columns per GPU covariance+eigensolve batch (~23 MB df64)

struct EmitFull212LUT {
    int n_b, n_g;
    int idx_full[M_MAX];       // Exact EMIT band indices (0..284)
    float wl[M_MAX];           // Exact EMIT wavelengths [nm]
    float e0[M_MAX];           // TOA Solar irradiance [uW / cm^2 / nm]
    float noise_a[M_MAX];      // Exact NASA emit_noise.txt coeff a
    float noise_b[M_MAX];      // Exact NASA emit_noise.txt coeff b
    float noise_c[M_MAX];      // Exact NASA emit_noise.txt coeff c
    float c_ch4[N_G_MAX];      // Slant CH4 curve-of-growth grid [ppm*m]
    float k_ch4_lin[M_MAX];    // Scene-PWV-adapted NASA lstsq([0..64k]) CH4 target [(ppm*m)^-1]
    float k_co2_lin[M_MAX];    // Effective linear CO2 absorption [(ppm*m)^-1]
    float tau_ch4[N_G_MAX * M_MAX]; // Scene-PWV-adapted non-linear HITRAN2020 optical depth
};

struct MultiPwvLUT {
    int n_b, n_g, n_pwv;
    int idx_full[M_MAX];
    float wl[M_MAX], e0[M_MAX], noise_a[M_MAX], noise_b[M_MAX], noise_c[M_MAX];
    float c_ch4[N_G_MAX], pwv_grid[N_PWV_MAX], cibr940_grid[N_PWV_MAX];
    float k_co2_lin[M_MAX];
    std::vector<float> k_ch4_all;   // [n_pwv * n_b]
    std::vector<float> tau_ch4_all; // [n_pwv * n_g * n_b]
};

__constant__ EmitFull212LUT c_lut;

static bool load_lut212_v2(const std::string& path, MultiPwvLUT& m) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERR] Cannot open %s (run build_emit_full212_lut.py)\n", path.c_str()); return false; }
    uint32_t hdr[5] = {0};
    if (fread(hdr, 4, 5, f) != 5 || hdr[0] != LUT212_MAGIC || hdr[1] != 2u) {
        fprintf(stderr, "[ERR] Invalid LUT-212 v2 header in %s (re-run build_emit_full212_lut.py)\n", path.c_str());
        fclose(f); return false;
    }
    m.n_b = (int)hdr[2]; m.n_g = (int)hdr[3]; m.n_pwv = (int)hdr[4];
    if (m.n_b > M_MAX || m.n_g > N_G_MAX || m.n_pwv > N_PWV_MAX) { fclose(f); return false; }
    m.k_ch4_all.resize((size_t)m.n_pwv * m.n_b);
    m.tau_ch4_all.resize((size_t)m.n_pwv * m.n_g * m.n_b);
    bool ok =
        fread(m.idx_full,     4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.wl,           4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.e0,           4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.noise_a,      4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.noise_b,      4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.noise_c,      4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.c_ch4,        4, m.n_g, f) == (size_t)m.n_g &&
        fread(m.pwv_grid,     4, m.n_pwv, f) == (size_t)m.n_pwv &&
        fread(m.cibr940_grid, 4, m.n_pwv, f) == (size_t)m.n_pwv &&
        fread(m.k_co2_lin,    4, m.n_b, f) == (size_t)m.n_b &&
        fread(m.k_ch4_all.data(),   4, m.k_ch4_all.size(), f)   == m.k_ch4_all.size() &&
        fread(m.tau_ch4_all.data(), 4, m.tau_ch4_all.size(), f) == m.tau_ch4_all.size();
    fclose(f);
    if (!ok) { fprintf(stderr, "[ERR] Truncated LUT-212 v2 file %s\n", path.c_str()); return false; }
    printf("[LUT-212 v2] Loaded %s: M_FULL=%d bands (%.1f..%.1f nm), N_G=%d, N_PWV=%d\n",
           path.c_str(), m.n_b, m.wl[0], m.wl[m.n_b - 1], m.n_g, m.n_pwv);
    return true;
}

static void instantiate_lut_for_pwv(const MultiPwvLUT& m, float pwv_cm, EmitFull212LUT& out) {
    memset(&out, 0, sizeof(out));
    out.n_b = m.n_b; out.n_g = m.n_g;
    for (int b = 0; b < m.n_b; ++b) {
        out.idx_full[b] = m.idx_full[b];
        out.wl[b] = m.wl[b]; out.e0[b] = m.e0[b];
        out.noise_a[b] = m.noise_a[b]; out.noise_b[b] = m.noise_b[b]; out.noise_c[b] = m.noise_c[b];
        out.k_co2_lin[b] = m.k_co2_lin[b];
    }
    for (int ig = 0; ig < m.n_g; ++ig) out.c_ch4[ig] = m.c_ch4[ig];

    float p = std::max(m.pwv_grid[0], std::min(m.pwv_grid[m.n_pwv - 1], pwv_cm));
    int i0 = 0;
    while (i0 + 1 < m.n_pwv - 1 && m.pwv_grid[i0 + 1] < p) i0++;
    int i1 = std::min(i0 + 1, m.n_pwv - 1);
    float w1 = (i1 > i0) ? ((p - m.pwv_grid[i0]) / (m.pwv_grid[i1] - m.pwv_grid[i0])) : 0.0f;
    float w0 = 1.0f - w1;
    for (int b = 0; b < m.n_b; ++b) {
        out.k_ch4_lin[b] = w0 * m.k_ch4_all[(size_t)i0 * m.n_b + b]
                         + w1 * m.k_ch4_all[(size_t)i1 * m.n_b + b];
    }
    for (int ig = 0; ig < m.n_g; ++ig) {
        for (int b = 0; b < m.n_b; ++b) {
            float t0 = m.tau_ch4_all[((size_t)i0 * m.n_g + ig) * m.n_b + b];
            float t1 = m.tau_ch4_all[((size_t)i1 * m.n_g + ig) * m.n_b + b];
            out.tau_ch4[ig * M_MAX + b] = w0 * t0 + w1 * t1;
        }
    }
}

__device__ __forceinline__ df64 df64_neg(df64 a) {
    df64 r; r.hi = -a.hi; r.lo = -a.lo; return r;
}

// Scale-safe df64 hypot (FP64_OPS = 0!)
__device__ __forceinline__ df64 df64_hypot(df64 a, df64 b) {
    float aa = fabsf(a.hi), bb = fabsf(b.hi);
    float s = fmaxf(aa, bb);
    if (s <= 0.0f) return df64(0.0f);
    df64 invs = df64_div(df64(1.0f), df64(s));
    df64 as = df64_mul(a, invs);
    df64 bs = df64_mul(b, invs);
    return df64_mul(df64(s), df64_sqrt(df64_add(df64_mul(as, as), df64_mul(bs, bs))));
}

__device__ __forceinline__ int mirror_idx(int idx, int M) {
    if (idx < 0) return -idx;
    if (idx >= M) return 2 * (M - 1) - idx;
    return idx;
}

__device__ __forceinline__ void eval_tau_ch4(int b, float c_val, float& tau, float& dtau) {
    int ng = c_lut.n_g;
    if (c_val <= c_lut.c_ch4[0]) {
        float c0 = c_lut.c_ch4[0], c1 = c_lut.c_ch4[1];
        float t0 = c_lut.tau_ch4[0 * M_MAX + b], t1 = c_lut.tau_ch4[1 * M_MAX + b];
        dtau = (t1 - t0) / (c1 - c0);
        tau = t0 + (c_val - c0) * dtau;
        return;
    }
    if (c_val >= c_lut.c_ch4[ng - 1]) {
        float c0 = c_lut.c_ch4[ng - 2], c1 = c_lut.c_ch4[ng - 1];
        float t0 = c_lut.tau_ch4[(ng - 2) * M_MAX + b], t1 = c_lut.tau_ch4[(ng - 1) * M_MAX + b];
        dtau = (t1 - t0) / (c1 - c0);
        tau = t1 + (c_val - c1) * dtau;
        return;
    }
    int lo = 0, hi = ng - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (c_lut.c_ch4[mid] <= c_val) lo = mid; else hi = mid;
    }
    float c0 = c_lut.c_ch4[lo], c1 = c_lut.c_ch4[hi];
    float t0 = c_lut.tau_ch4[lo * M_MAX + b], t1 = c_lut.tau_ch4[hi * M_MAX + b];
    float f = (c_val - c0) / (c1 - c0);
    dtau = (t1 - t0) / (c1 - c0);
    tau = t0 + f * (t1 - t0);
}

// ============================================================================
// GPU KERNEL 1: Per-Column (or Coastal/Cloudy Pooled) Clean Mean mu[x, 0..M-1]
// ============================================================================
__global__ void k_col212_mean(
    const float*   __restrict__ rad_col,   // [W * H * M]
    const uint8_t* __restrict__ good_col,  // [W * H]
    const float*   __restrict__ ch4_prev,  // [W * H] optional Pass-1 slant CH4
    const int*     __restrict__ col_xlo,   // [W] inclusive start col (==x normally; pooled on coastal/cloudy cols)
    const int*     __restrict__ col_xhi,   // [W] inclusive end col
    float* __restrict__ col_mu_out,        // [W * M]
    int*   __restrict__ col_cnt_out,       // [W]
    int H, int W, int M
) {
    int x = blockIdx.x;
    int b = threadIdx.x;
    if (x >= W || b >= M) return;

    int xlo = col_xlo[x], xhi = col_xhi[x];
    df64 acc(0.0f);
    int cnt = 0;
    for (int xx = xlo; xx <= xhi; ++xx) {
        const float*   R = rad_col  + (size_t)xx * H * M;
        const uint8_t* G = good_col + (size_t)xx * H;
        const float*   P = ch4_prev ? (ch4_prev + (size_t)xx * H) : nullptr;
        for (int y = 0; y < H; ++y) {
            if (!G[y]) continue;
            if (P && P[y] > 950.0f) continue;
            acc = df64_add(acc, df64(R[(size_t)y * M + b]));
            cnt++;
        }
    }
    if (cnt < 24) {
        acc = df64(0.0f); cnt = 0;
        for (int xx = xlo; xx <= xhi; ++xx) {
            const float*   R = rad_col  + (size_t)xx * H * M;
            const uint8_t* G = good_col + (size_t)xx * H;
            for (int y = 0; y < H; ++y) {
                if (!G[y]) continue;
                acc = df64_add(acc, df64(R[(size_t)y * M + b]));
                cnt++;
            }
        }
    }
    col_mu_out[(size_t)x * M + b] = (cnt > 4) ? (df64_to_f32(acc) / (float)cnt) : 0.0f;
    if (b == 0) col_cnt_out[x] = cnt;
}

// ============================================================================
// GPU KERNEL 2: Shared-Memory Tiled 212x212 df64 Covariance (with Coastal/Cloudy Pooling!)
// ============================================================================
__global__ void k_col212_cov_tiled(
    const float*   __restrict__ rad_col,   // [W * H * M]
    const uint8_t* __restrict__ good_col,  // [W * H]
    const float*   __restrict__ col_mu,    // [W * M]
    const int*     __restrict__ col_cnt,   // [W]
    const int*     __restrict__ col_xlo,   // [W]
    const int*     __restrict__ col_xhi,   // [W]
    const float*   __restrict__ ch4_prev,  // [W * H] optional
    df64* __restrict__ cov_batch,          // [b_cnt * M * M]
    int x_start, int b_cnt, int H, int M, int n_tgrid, float alpha_shrink
) {
    int tid_tile = blockIdx.x;
    int bc = blockIdx.y;
    if (bc >= b_cnt) return;
    int x = x_start + bc;

    int ti = 0, rem = tid_tile;
    while (rem >= n_tgrid - ti) { rem -= (n_tgrid - ti); ++ti; }
    int tj = ti + rem;

    int r0 = ti * 32, c0 = tj * 32;
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;

    __shared__ float s_muA[32], s_muB[32];
    __shared__ float s_A[16][32], s_B[16][32];

    if (tid < 32) {
        s_muA[tid] = (r0 + tid < M) ? col_mu[(size_t)x * M + r0 + tid] : 0.0f;
        s_muB[tid] = (c0 + tid < M) ? col_mu[(size_t)x * M + c0 + tid] : 0.0f;
    }
    __syncthreads();

    df64 a00(0.0f), a01(0.0f), a10(0.0f), a11(0.0f);
    int cnt = col_cnt[x];
    int xlo = col_xlo[x], xhi = col_xhi[x];

    if (cnt >= 24) {
        for (int xx = xlo; xx <= xhi; ++xx) {
            const float*   R = rad_col  + (size_t)xx * H * M;
            const uint8_t* G = good_col + (size_t)xx * H;
            const float*   P = ch4_prev ? (ch4_prev + (size_t)xx * H) : nullptr;
            for (int y0 = 0; y0 < H; y0 += 16) {
                for (int half = 0; half < 2; ++half) {
                    int k = tid >> 4;
                    int j = (tid & 15) + half * 16;
                    int y = y0 + k;
                    bool ok = (y < H) && G[y] && !(P && P[y] > 950.0f);
                    if (ok && (r0 + j < M)) s_A[k][j] = R[(size_t)y * M + r0 + j] - s_muA[j];
                    else                    s_A[k][j] = 0.0f;
                    if (ok && (c0 + j < M)) s_B[k][j] = R[(size_t)y * M + c0 + j] - s_muB[j];
                    else                    s_B[k][j] = 0.0f;
                }
                __syncthreads();

                int ir0 = ty * 2, ir1 = ir0 + 1;
                int ic0 = tx * 2, ic1 = ic0 + 1;
                #pragma unroll 4
                for (int k = 0; k < 16; ++k) {
                    float va0 = s_A[k][ir0], va1 = s_A[k][ir1];
                    float vb0 = s_B[k][ic0], vb1 = s_B[k][ic1];
                    a00 = df64_add(a00, df64_two_prod(va0, vb0));
                    a01 = df64_add(a01, df64_two_prod(va0, vb1));
                    a10 = df64_add(a10, df64_two_prod(va1, vb0));
                    a11 = df64_add(a11, df64_two_prod(va1, vb1));
                }
                __syncthreads();
            }
        }
    }

    float inv_n = (cnt > 1) ? (1.0f / (float)(cnt - 1)) : 1.0f;
    // Adaptive shrinkage safety net if even pooled column still has < 260 px (e.g., tiny island)
    float eff_alpha = alpha_shrink;
    if (cnt < 260) eff_alpha = fmaxf(alpha_shrink, 1e-3f);
    float off_s = 1.0f - eff_alpha;
    df64* dst = cov_batch + (size_t)bc * M * M;

    auto write_elem = [&](int r, int c, df64 val) {
        if (r >= M || c >= M) return;
        df64 cov = df64_mul(val, df64(inv_n));
        if (r == c) {
            float floor_v = fmaxf(1e-12f, eff_alpha * cov.hi);
            cov = df64_add(cov, df64(floor_v));
            dst[(size_t)r * M + c] = cov;
        } else {
            cov = df64_mul(cov, df64(off_s));
            dst[(size_t)r * M + c] = cov;
            dst[(size_t)c * M + r] = cov;
        }
    };

    int gr0 = r0 + ty * 2, gc0 = c0 + tx * 2;
    write_elem(gr0,     gc0,     a00);
    write_elem(gr0,     gc0 + 1, a01);
    write_elem(gr0 + 1, gc0,     a10);
    write_elem(gr0 + 1, gc0 + 1, a11);
}

// ============================================================================
// GPU KERNEL 3A (Pass 1 Fast): Parallel df64 Cholesky for fast plume-mask Pass 1
// ============================================================================
__global__ void k_col212_chol_solve(
    df64*        __restrict__ cov_batch,
    const float* __restrict__ col_mu,
    const int*   __restrict__ col_cnt,
    float* __restrict__ w4_out,
    float* __restrict__ denom4_out,
    int x_start, int b_cnt, int M
) {
    int bc = blockIdx.x;
    if (bc >= b_cnt) return;
    int x = x_start + bc;
    int tid = threadIdx.x;

    __shared__ df64 s_col[M_MAX], s_vec[M_MAX], s_inv_diag;
    __shared__ int  s_ok;

    if (col_cnt[x] < 24) {
        if (tid < M) w4_out[(size_t)x * M + tid] = 0.0f;
        if (tid == 0) denom4_out[x] = 1.0f;
        return;
    }

    df64* C = cov_batch + (size_t)bc * M * M;
    if (tid == 0) s_ok = 1;
    __syncthreads();

    #pragma unroll 1
    for (int k = 0; k < M; ++k) {
        if (tid == 0) {
            df64 d = C[(size_t)k * M + k];
            if (d.hi <= 1e-18f || !isfinite(d.hi)) { s_ok = 0; s_inv_diag = df64(0.0f); }
            else {
                df64 lkk = df64_sqrt(d);
                C[(size_t)k * M + k] = lkk;
                s_inv_diag = df64_div(df64(1.0f), lkk);
            }
        }
        __syncthreads();
        if (!s_ok) break;
        if (tid > k && tid < M) {
            df64 lik = df64_mul(C[(size_t)tid * M + k], s_inv_diag);
            C[(size_t)tid * M + k] = lik;
            s_col[tid] = lik;
        }
        __syncthreads();
        if (tid > k && tid < M) {
            df64 lik = s_col[tid];
            df64* row = C + (size_t)tid * M;
            #pragma unroll 4
            for (int j = k + 1; j <= tid; ++j) row[j] = df64_sub(row[j], df64_mul(lik, s_col[j]));
        }
        __syncthreads();
    }

    if (!s_ok) {
        if (tid < M) w4_out[(size_t)x * M + tid] = 0.0f;
        if (tid == 0) denom4_out[x] = 1.0f;
        return;
    }
    if (tid < M) {
        s_vec[tid] = df64(-col_mu[(size_t)x * M + tid] * c_lut.k_ch4_lin[tid]);
        s_col[tid] = s_vec[tid];
    }
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < M; ++i) {
            df64 s = s_vec[i];
            const df64* row = C + (size_t)i * M;
            for (int j = 0; j < i; ++j) s = df64_sub(s, df64_mul(row[j], s_vec[j]));
            s_vec[i] = df64_div(s, row[i]);
        }
        for (int i = M - 1; i >= 0; --i) {
            df64 s = s_vec[i];
            for (int j = i + 1; j < M; ++j) s = df64_sub(s, df64_mul(C[(size_t)j * M + i], s_vec[j]));
            s_vec[i] = df64_div(s, C[(size_t)i * M + i]);
        }
        df64 den(0.0f);
        for (int i = 0; i < M; ++i) den = df64_add(den, df64_mul(s_col[i], s_vec[i]));
        denom4_out[x] = fmaxf(1e-18f, df64_to_f32(den));
    }
    __syncthreads();
    if (tid < M) w4_out[(size_t)x * M + tid] = df64_to_f32(s_vec[tid]);
}

// ============================================================================
// GPU KERNEL 3B (Pass 2 Exact): Parallel In-Place df64 Householder + Implicit QL
//   Computes exact C = V diag(lam) V^T (FP64_OPS = 0!) and derives:
//     - w4   = C^-1 t4                   (exact NASA EMIT v3 CH4ENH D0!)
//     - w_d1 = C^-1/2 S1^T S1 C^-1/2 t4  (exact NASA EMIT v3 DiffMF D1!)
//     - w_d2 = C^-1/2 S2^T S2 C^-1/2 t4  (exact NASA EMIT v3 DiffMF D2!)
//     - w2   = C^-1 t2                   (exact NASA EMIT v3 CO2ENH!)
// ============================================================================
__global__ void k_col212_eigh_diffmf(
    df64*        __restrict__ cov_batch,   // [b_cnt * M * M] overwritten in-place with V_col
    const float* __restrict__ col_mu,      // [W * M]
    const int*   __restrict__ col_cnt,     // [W]
    float* __restrict__ w4_out,            // [W * M]
    float* __restrict__ denom4_out,        // [W]
    float* __restrict__ wd1_out,           // [W * M]
    float* __restrict__ denomd1_out,       // [W]
    float* __restrict__ wd2_out,           // [W * M]
    float* __restrict__ denomd2_out,       // [W]
    float* __restrict__ w2_out,            // [W * M]
    float* __restrict__ denom2_out,        // [W]
    int x_start, int b_cnt, int M
) {
    int bc = blockIdx.x;
    if (bc >= b_cnt) return;
    int x = x_start + bc;
    int tid = threadIdx.x;

    __shared__ df64 s_d[M_MAX];
    __shared__ df64 s_e[M_MAX];
    __shared__ df64 s_v[M_MAX];
    __shared__ df64 s_q[M_MAX];
    __shared__ df64 s_red[256];
    __shared__ df64 s_sc0, s_sc1;
    __shared__ int  s_flag;

    if (col_cnt[x] < 24) {
        if (tid < M) {
            w4_out[(size_t)x * M + tid]  = 0.0f;
            wd1_out[(size_t)x * M + tid] = 0.0f;
            wd2_out[(size_t)x * M + tid] = 0.0f;
            w2_out[(size_t)x * M + tid]  = 0.0f;
        }
        if (tid == 0) {
            denom4_out[x] = 1.0f; denomd1_out[x] = 1.0f; denomd2_out[x] = 1.0f; denom2_out[x] = 1.0f;
        }
        return;
    }

    df64* A = cov_batch + (size_t)bc * M * M;

    auto block_reduce_sum = [&](df64 val) -> df64 {
        s_red[tid] = val;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] = df64_add(s_red[tid], s_red[tid + off]);
            __syncthreads();
        }
        df64 res = s_red[0];
        __syncthreads();
        return res;
    };

    // --- PHASE 1: Parallel Householder Tridiagonalization (EISPACK tred2 in df64!) ---
    #pragma unroll 1
    for (int i = M - 1; i >= 1; --i) {
        int l = i - 1;
        df64 abs_v = (tid <= l) ? df64(fabsf(A[(size_t)i * M + tid].hi)) : df64(0.0f);
        df64 scale = block_reduce_sum(abs_v);

        if (l == 0 || scale.hi <= 0.0f) {
            if (tid == 0) {
                s_e[i] = A[(size_t)i * M + l];
                s_d[i] = df64(0.0f);
            }
            __syncthreads();
            continue;
        }

        df64 inv_scale = df64_div(df64(1.0f), scale);
        df64 vk(0.0f);
        if (tid <= l) {
            vk = df64_mul(A[(size_t)i * M + tid], inv_scale);
            A[(size_t)i * M + tid] = vk;
            s_v[tid] = vk;
        }
        df64 h = block_reduce_sum((tid <= l) ? df64_mul(vk, vk) : df64(0.0f));

        if (tid == 0) {
            df64 f = s_v[l];
            df64 g = df64_sqrt(h);
            if (f.hi >= 0.0f) g = df64_neg(g);
            s_e[i] = df64_mul(scale, g);
            h = df64_sub(h, df64_mul(f, g));
            df64 flg = df64_sub(f, g);
            s_v[l] = flg;
            A[(size_t)i * M + l] = flg;
            s_d[i] = h;
            s_sc0 = (h.hi > 0.0f) ? df64_div(df64(1.0f), h) : df64(0.0f);
        }
        __syncthreads();

        df64 inv_h = s_sc0;
        if (inv_h.hi <= 0.0f) continue;

        // Store A[j, i] = v[j] / h and compute p[j] = (1/h) * sum_{k=0..l} A[j, k] * v[k]
        df64 pj(0.0f);
        if (tid <= l) {
            A[(size_t)tid * M + i] = df64_mul(s_v[tid], inv_h);
            const df64* row = A + (size_t)tid * M;
            df64 acc(0.0f);
            #pragma unroll 4
            for (int k = 0; k <= l; ++k) acc = df64_add(acc, df64_mul(row[k], s_v[k]));
            pj = df64_mul(acc, inv_h);
            s_q[tid] = pj;
        }
        df64 f_dot = block_reduce_sum((tid <= l) ? df64_mul(s_v[tid], pj) : df64(0.0f));
        df64 hh = df64_mul(f_dot, df64_mul(df64(0.5f), inv_h));
        if (tid <= l) s_q[tid] = df64_sub(s_q[tid], df64_mul(hh, s_v[tid]));
        __syncthreads();

        // Parallel symmetric rank-2 update on A[0..l, 0..l]
        if (tid <= l) {
            df64 vj = s_v[tid], qj = s_q[tid];
            df64* row = A + (size_t)tid * M;
            #pragma unroll 4
            for (int k = 0; k <= l; ++k) {
                df64 sub = df64_add(df64_mul(vj, s_q[k]), df64_mul(qj, s_v[k]));
                row[k] = df64_sub(row[k], sub);
            }
        }
        __syncthreads();
    }
    if (tid == 0) { s_d[0] = df64(0.0f); s_e[0] = df64(0.0f); }
    __syncthreads();

    // --- PHASE 2: Accumulate orthogonal eigenvectors Q in-place inside A ---
    #pragma unroll 1
    for (int i = 0; i < M; ++i) {
        int l = i - 1;
        if (s_d[i].hi > 0.0f && l >= 0) {
            if (tid <= l) {
                s_v[tid] = A[(size_t)i * M + tid];
                s_q[tid] = A[(size_t)tid * M + i]; // = v[tid] / h
            }
            __syncthreads();
            if (tid <= l) {
                df64 g(0.0f);
                #pragma unroll 4
                for (int k = 0; k <= l; ++k) g = df64_add(g, df64_mul(s_v[k], A[(size_t)k * M + tid]));
                #pragma unroll 4
                for (int k = 0; k <= l; ++k) A[(size_t)k * M + tid] = df64_sub(A[(size_t)k * M + tid], df64_mul(g, s_q[k]));
            }
            __syncthreads();
        }
        if (tid == 0) s_d[i] = A[(size_t)i * M + i];
        __syncthreads();
        if (tid == 0) A[(size_t)i * M + i] = df64(1.0f);
        if (tid <= l) {
            A[(size_t)i * M + tid] = df64(0.0f);
            A[(size_t)tid * M + i] = df64(0.0f);
        }
        __syncthreads();
    }

    // Transpose Q in-place into column-major V_col[col * M + row] for 100% coalesced tql2 Givens rotations!
    if (tid < M) {
        for (int j = tid + 1; j < M; ++j) {
            df64 tmp = A[(size_t)tid * M + j];
            A[(size_t)tid * M + j] = A[(size_t)j * M + tid];
            A[(size_t)j * M + tid] = tmp;
        }
    }
    if (tid < M - 1) s_v[tid] = s_e[tid + 1];
    __syncthreads();
    if (tid < M - 1) s_e[tid] = s_v[tid];
    if (tid == M - 1) s_e[M - 1] = df64(0.0f);
    __syncthreads();

    // --- PHASE 3: Implicit QL Eigensolver with Wilkinson Shift (Parallel Coalesced Givens in df64!) ---
    #pragma unroll 1
    for (int l = 0; l < M; ++l) {
        int iter = 0;
        while (iter < 45) {
            if (tid == 0) {
                int m = l;
                for (; m < M - 1; ++m) {
                    float dd = fabsf(s_d[m].hi) + fabsf(s_d[m + 1].hi);
                    if (fabsf(s_e[m].hi) <= 1e-13f * dd || fabsf(s_e[m].hi) <= 1e-34f) break;
                }
                s_flag = m;
            }
            __syncthreads();
            int m = s_flag;
            if (m == l) break;
            iter++;

            if (tid == 0) {
                df64 g = df64_div(df64_sub(s_d[l + 1], s_d[l]), df64_mul(df64(2.0f), s_e[l]));
                df64 r = df64_hypot(g, df64(1.0f));
                df64 sr = (g.hi >= 0.0f) ? r : df64_neg(r);
                g = df64_add(df64_sub(s_d[m], s_d[l]), df64_div(s_e[l], df64_add(g, sr)));
                s_sc0 = g; // g
            }
            __syncthreads();

            df64 g = s_sc0;
            df64 s(1.0f), c(1.0f), p(0.0f);
            bool broke = false;

            #pragma unroll 1
            for (int i = m - 1; i >= l; --i) {
                if (tid == 0) {
                    df64 f = df64_mul(s, s_e[i]);
                    df64 b = df64_mul(c, s_e[i]);
                    df64 r = df64_hypot(f, g);
                    s_e[i + 1] = r;
                    if (r.hi == 0.0f) {
                        s_d[i + 1] = df64_sub(s_d[i + 1], p);
                        s_e[m] = df64(0.0f);
                        s_flag = 1;
                    } else {
                        s_flag = 0;
                        s = df64_div(f, r);
                        c = df64_div(g, r);
                        g = df64_sub(s_d[i + 1], p);
                        df64 r2 = df64_add(df64_mul(df64_sub(s_d[i], g), s), df64_mul(df64(2.0f), df64_mul(c, b)));
                        p = df64_mul(s, r2);
                        s_d[i + 1] = df64_add(g, p);
                        g = df64_sub(df64_mul(c, r2), b);
                        s_sc0 = c;
                        s_sc1 = s;
                    }
                }
                __syncthreads();
                if (s_flag) { broke = true; break; }

                // ALL M=212 threads apply Givens rotation to V_col[i] and V_col[i+1] simultaneously (100% coalesced!)
                if (tid < M) {
                    df64 gc = s_sc0, gs = s_sc1;
                    df64 vi  = A[(size_t)i * M + tid];
                    df64 vi1 = A[(size_t)(i + 1) * M + tid];
                    A[(size_t)(i + 1) * M + tid] = df64_add(df64_mul(gs, vi), df64_mul(gc, vi1));
                    A[(size_t)i * M + tid]       = df64_sub(df64_mul(gc, vi), df64_mul(gs, vi1));
                }
                __syncthreads();
            }
            if (tid == 0 && !broke) {
                s_d[l] = df64_sub(s_d[l], p);
                s_e[l] = g;
                s_e[m] = df64(0.0f);
            }
            __syncthreads();
        }
    }

    // --- PHASE 4: Compute exact w4 (D0), w_d1 (DiffMF D1), w_d2 (DiffMF D2), w2 (CO2) from (V_col, s_d)! ---
    if (tid == 0) {
        float lmax = 0.0f;
        for (int j = 0; j < M; ++j) if (s_d[j].hi > lmax) lmax = s_d[j].hi;
        s_sc0 = df64(fmaxf(1e-18f, lmax * 1e-12f));
    }
    __syncthreads();
    float lam_floor = s_sc0.hi;

    // Precompute inv_lam[j] and inv_sqrt_lam[j] in s_e[j] and s_q[j]
    if (tid < M) {
        df64 lam = (s_d[tid].hi > lam_floor) ? s_d[tid] : df64(lam_floor);
        s_e[tid] = df64_div(df64(1.0f), lam);
        s_q[tid] = df64_div(df64(1.0f), df64_sqrt(lam));
    }
    __syncthreads();

    // Helper lambda: apply V * diag(scale_vec) * V^T * src -> dst (both in shared memory)
    auto apply_spectral_fn = [&](const df64* src, const df64* diag_s, df64* tmp_proj, df64* dst) {
        if (tid < M) {
            const df64* vj = A + (size_t)tid * M;
            df64 dot(0.0f);
            #pragma unroll 4
            for (int k = 0; k < M; ++k) dot = df64_add(dot, df64_mul(vj[k], src[k]));
            tmp_proj[tid] = df64_mul(dot, diag_s[tid]);
        }
        __syncthreads();
        if (tid < M) {
            df64 acc(0.0f);
            #pragma unroll 4
            for (int j = 0; j < M; ++j) acc = df64_add(acc, df64_mul(A[(size_t)j * M + tid], tmp_proj[j]));
            dst[tid] = acc;
        }
        __syncthreads();
    };

    // 4a. CH4 target t4 = -mu * k_ch4_lin -> w4 = C^-1 t4 AND u0 = C^-1/2 t4
    if (tid < M) s_v[tid] = df64(-col_mu[(size_t)x * M + tid] * c_lut.k_ch4_lin[tid]);
    __syncthreads();

    // w4 = V diag(1/lam) V^T t4 (store in s_red, copy to register BEFORE block_reduce_sum!)
    apply_spectral_fn(s_v, s_e, s_d, s_red);
    df64 w4_reg = (tid < M) ? s_red[tid] : df64(0.0f);
    df64 d4_tot = block_reduce_sum((tid < M) ? df64_mul(s_v[tid], w4_reg) : df64(0.0f));
    if (tid < M) w4_out[(size_t)x * M + tid] = df64_to_f32(w4_reg);
    if (tid == 0) denom4_out[x] = fmaxf(1e-18f, df64_to_f32(d4_tot));
    __syncthreads();

    // u0 = C^-1/2 t4 (stored in s_v -> overwrite s_v with u0!)
    apply_spectral_fn(s_v, s_q, s_d, s_red);
    if (tid < M) s_v[tid] = s_red[tid]; // s_v now holds u0 = C^-1/2 t4!
    __syncthreads();

    // 4b. Exact NASA Savitzky-Golay DiffMF D1 (wlen=5, pord=4, deriv=1, mode='mirror')!
    //     Forward stencil: [+1/12, -8/12, 0, +8/12, -1/12]
    {
        constexpr float c1[5] = { 1.0f/12.0f, -8.0f/12.0f, 0.0f, 8.0f/12.0f, -1.0f/12.0f };
        df64 u1i(0.0f);
        if (tid < M) {
            for (int k = -2; k <= 2; ++k) u1i = df64_add(u1i, df64_mul(df64(c1[k + 2]), s_v[mirror_idx(tid + k, M)]));
        }
        s_d[tid] = (tid < M) ? u1i : df64(0.0f); // s_d holds u1 = S1(u0)
        df64 den1 = block_reduce_sum((tid < M) ? df64_mul(u1i, u1i) : df64(0.0f));
        if (tid == 0) denomd1_out[x] = fmaxf(1e-18f, df64_to_f32(den1));
        __syncthreads();
        // Exact adjoint z1 = S1^T(u1) (matches mode='mirror' boundary reflection!)
        df64 z1j(0.0f);
        if (tid < M) {
            int i0 = max(0, tid - 4), i1 = min(M - 1, tid + 4);
            for (int i = i0; i <= i1; ++i) {
                for (int k = -2; k <= 2; ++k) {
                    if (mirror_idx(i + k, M) == tid) z1j = df64_add(z1j, df64_mul(df64(c1[k + 2]), s_d[i]));
                }
            }
        }
        s_red[tid] = (tid < M) ? z1j : df64(0.0f);
        __syncthreads();
        if (tid < M) {
            const df64* vj = A + (size_t)tid * M;
            df64 dot(0.0f);
            #pragma unroll 4
            for (int k = 0; k < M; ++k) dot = df64_add(dot, df64_mul(vj[k], s_red[k]));
            s_d[tid] = df64_mul(dot, s_q[tid]);
        }
        __syncthreads();
        if (tid < M) {
            df64 acc(0.0f);
            #pragma unroll 4
            for (int j = 0; j < M; ++j) acc = df64_add(acc, df64_mul(A[(size_t)j * M + tid], s_d[j]));
            wd1_out[(size_t)x * M + tid] = df64_to_f32(acc);
        }
        __syncthreads();
    }

    // 4c. Exact NASA Savitzky-Golay DiffMF D2 (wlen=5, pord=4, deriv=2, mode='mirror')!
    //     Forward stencil: [-1/12, +16/12, -30/12, +16/12, -1/12]
    {
        constexpr float c2[5] = { -1.0f/12.0f, 16.0f/12.0f, -30.0f/12.0f, 16.0f/12.0f, -1.0f/12.0f };
        df64 u2i(0.0f);
        if (tid < M) {
            for (int k = -2; k <= 2; ++k) u2i = df64_add(u2i, df64_mul(df64(c2[k + 2]), s_v[mirror_idx(tid + k, M)]));
        }
        s_d[tid] = (tid < M) ? u2i : df64(0.0f);
        df64 den2 = block_reduce_sum((tid < M) ? df64_mul(u2i, u2i) : df64(0.0f));
        if (tid == 0) denomd2_out[x] = fmaxf(1e-18f, df64_to_f32(den2));
        __syncthreads();
        df64 z2j(0.0f);
        if (tid < M) {
            int i0 = max(0, tid - 4), i1 = min(M - 1, tid + 4);
            for (int i = i0; i <= i1; ++i) {
                for (int k = -2; k <= 2; ++k) {
                    if (mirror_idx(i + k, M) == tid) z2j = df64_add(z2j, df64_mul(df64(c2[k + 2]), s_d[i]));
                }
            }
        }
        s_red[tid] = (tid < M) ? z2j : df64(0.0f);
        __syncthreads();
        // Project z2 into s_d (no aliasing: reads s_red, writes s_d, then writes global wd2_out!)
        if (tid < M) {
            const df64* vj = A + (size_t)tid * M;
            df64 dot(0.0f);
            #pragma unroll 4
            for (int k = 0; k < M; ++k) dot = df64_add(dot, df64_mul(vj[k], s_red[k]));
            s_d[tid] = df64_mul(dot, s_q[tid]);
        }
        __syncthreads();
        if (tid < M) {
            df64 acc(0.0f);
            #pragma unroll 4
            for (int j = 0; j < M; ++j) acc = df64_add(acc, df64_mul(A[(size_t)j * M + tid], s_d[j]));
            wd2_out[(size_t)x * M + tid] = df64_to_f32(acc);
        }
        __syncthreads();
    }

    // 4d. CO2 target t2 = -mu * k_co2_lin -> w2 = C^-1 t2
    if (tid < M) s_v[tid] = df64(-col_mu[(size_t)x * M + tid] * c_lut.k_co2_lin[tid]);
    __syncthreads();
    apply_spectral_fn(s_v, s_e, s_d, s_red);
    df64 w2_reg = (tid < M) ? s_red[tid] : df64(0.0f);
    df64 dc2 = block_reduce_sum((tid < M) ? df64_mul(s_v[tid], w2_reg) : df64(0.0f));
    if (tid < M) w2_out[(size_t)x * M + tid] = df64_to_f32(w2_reg);
    if (tid == 0) denom2_out[x] = fmaxf(1e-18f, df64_to_f32(dc2));
}

// ============================================================================
// GPU KERNEL 4: Apply 212-Band MF (D0/D1/D2) + Non-Linear IMAP-DOAS +
//               Exact NASA CH4UNCERT + CH4SENS + CO2 + 60m SWIR Flare!
// ============================================================================
__global__ void k_col212_apply_full(
    const float*   __restrict__ rad_col,
    const uint8_t* __restrict__ good_col,
    const float*   __restrict__ amf_col,
    const float*   __restrict__ col_mu,
    const int*     __restrict__ col_cnt,
    const float*   __restrict__ col_w4,
    const float*   __restrict__ col_d4,
    const float*   __restrict__ col_wd1,
    const float*   __restrict__ col_dd1,
    const float*   __restrict__ col_wd2,
    const float*   __restrict__ col_dd2,
    const float*   __restrict__ col_w2,
    const float*   __restrict__ col_d2,
    float* __restrict__ ch4_mf_out,
    float* __restrict__ ch4_nl_out,
    float* __restrict__ ch4_d1_out,
    float* __restrict__ ch4_d2_out,
    float* __restrict__ ch4_unc_out,
    float* __restrict__ ch4_sens_out,
    float* __restrict__ co2_mf_out,
    float* __restrict__ flare_out,
    int H, int W, int M, int do_full
) {
    int x = blockIdx.x;
    if (x >= W) return;
    int tid = threadIdx.x;

    __shared__ float s_mu[M_MAX], s_w4[M_MAX], s_wd1[M_MAX], s_wd2[M_MAX], s_w2[M_MAX];
    __shared__ int   s_ch4_b[80], s_n_ch4;
    __shared__ float s_d4, s_dd1, s_dd2, s_d2, s_mumu_swir;
    __shared__ int   s_b2389, s_b2137, s_b2448;

    if (tid < M) {
        s_mu[tid]  = col_mu[(size_t)x * M + tid];
        s_w4[tid]  = col_w4[(size_t)x * M + tid];
        s_wd1[tid] = col_wd1 ? col_wd1[(size_t)x * M + tid] : 0.0f;
        s_wd2[tid] = col_wd2 ? col_wd2[(size_t)x * M + tid] : 0.0f;
        s_w2[tid]  = col_w2  ? col_w2[(size_t)x * M + tid]  : 0.0f;
    }
    if (tid == 0) {
        s_d4  = fmaxf(1e-18f, col_d4[x]);
        s_dd1 = col_dd1 ? fmaxf(1e-18f, col_dd1[x]) : 1.0f;
        s_dd2 = col_dd2 ? fmaxf(1e-18f, col_dd2[x]) : 1.0f;
        s_d2  = col_d2  ? fmaxf(1e-18f, col_d2[x])  : 1.0f;
        int nc = 0; float mm = 0.0f;
        s_b2389 = M - 1; s_b2137 = M - 40; s_b2448 = M - 1;
        float best2389 = 1e9f, best2137 = 1e9f;
        for (int b = 0; b < M; ++b) {
            float w = c_lut.wl[b];
            if (fabsf(w - 2389.5f) < best2389) { best2389 = fabsf(w - 2389.5f); s_b2389 = b; }
            if (fabsf(w - 2137.0f) < best2137) { best2137 = fabsf(w - 2137.0f); s_b2137 = b; }
            if (c_lut.k_ch4_lin[b] > 1e-8f && nc < 80) s_ch4_b[nc++] = b;
            if (w >= 2120.0f && w <= 2450.0f) mm += s_mu[b] * s_mu[b];
        }
        s_n_ch4 = nc;
        s_mumu_swir = fmaxf(1e-12f, mm);
    }
    __syncthreads();

    if (col_cnt[x] < 24) {
        for (int y = tid; y < H; y += blockDim.x) {
            size_t idx = (size_t)x * H + y;
            ch4_mf_out[idx] = 0.0f;
            if (ch4_nl_out)   ch4_nl_out[idx]   = 0.0f;
            if (ch4_d1_out)   ch4_d1_out[idx]   = 0.0f;
            if (ch4_d2_out)   ch4_d2_out[idx]   = 0.0f;
            if (ch4_unc_out)  ch4_unc_out[idx]  = 0.0f;
            if (ch4_sens_out) ch4_sens_out[idx] = 0.0f;
            if (co2_mf_out)   co2_mf_out[idx]   = 0.0f;
            if (flare_out)    flare_out[idx]    = 0.0f;
        }
        return;
    }

    const float*   R   = rad_col  + (size_t)x * H * M;
    const uint8_t* G   = good_col + (size_t)x * H;
    const float*   AMF = amf_col  + (size_t)x * H;
    float inv_d4 = 1.0f / s_d4, inv_dd1 = 1.0f / s_dd1, inv_dd2 = 1.0f / s_dd2, inv_d2 = 1.0f / s_d2;
    int b2389 = s_b2389, b2137 = s_b2137, b2448 = s_b2448;
    float mu2137 = fmaxf(1e-5f, s_mu[b2137]), mu2448 = fmaxf(1e-5f, s_mu[b2448]);

    for (int y = tid; y < H; y += blockDim.x) {
        size_t idx = (size_t)x * H + y;
        const float* L = R + (size_t)y * M;
        float inv_amf = do_full ? (1.0f / fmaxf(0.8f, AMF[y])) : 1.0f;

        if (flare_out) {
            float fl = 0.0f;
            if (isfinite(L[b2389]) && L[b2389] > 1.5f) fl = L[b2389];
            else if (isfinite(L[b2448]) && isfinite(L[b2137]) && L[b2448] > 1.45f * mu2448) {
                fl = fmaxf(0.0f, (L[b2448] / mu2448) / fmaxf(L[b2137] / mu2137, 0.08f) - 1.0f);
            }
            flare_out[idx] = fl;
        }

        if (!G[y]) {
            ch4_mf_out[idx] = 0.0f;
            if (ch4_nl_out)   ch4_nl_out[idx]   = 0.0f;
            if (ch4_d1_out)   ch4_d1_out[idx]   = 0.0f;
            if (ch4_d2_out)   ch4_d2_out[idx]   = 0.0f;
            if (ch4_unc_out)  ch4_unc_out[idx]  = 0.0f;
            if (ch4_sens_out) ch4_sens_out[idx] = 0.0f;
            if (co2_mf_out)   co2_mf_out[idx]   = 0.0f;
            continue;
        }

        df64 num4(0.0f), numd1(0.0f), numd2(0.0f), num2(0.0f);
        float lmu = 0.0f, unc_num = 0.0f, sens_dot = 0.0f;
        #pragma unroll 4
        for (int b = 0; b < M; ++b) {
            float Lb = L[b];
            float dr = Lb - s_mu[b];
            float w4b = s_w4[b];
            num4 = df64_add(num4, df64_two_prod(dr, w4b));
            if (do_full) {
                numd1 = df64_add(numd1, df64_two_prod(dr, s_wd1[b]));
                numd2 = df64_add(numd2, df64_two_prod(dr, s_wd2[b]));
                num2  = df64_add(num2,  df64_two_prod(dr, s_w2[b]));
                if (c_lut.wl[b] >= 2120.0f) lmu = fmaf(Lb, s_mu[b], lmu);
                // Exact NASA diffmf.py per-pixel NEDL uncertainty & sensitivity!
                float npm = fmaxf(1e-5f, c_lut.noise_b[b] + Lb);
                float nedl = fabsf(c_lut.noise_a[b] * sqrtf(npm) + c_lut.noise_c[b]);
                float wn = w4b * nedl;
                unc_num = fmaf(wn, wn, unc_num);
                sens_dot = fmaf(w4b, -c_lut.k_ch4_lin[b] * Lb, sens_dot);
            }
        }
        float c_mf_slant = df64_to_f32(num4) * inv_d4;
        c_mf_slant = isfinite(c_mf_slant) ? fmaxf(-8000.0f, fminf(120000.0f, c_mf_slant)) : 0.0f;
        ch4_mf_out[idx] = c_mf_slant * inv_amf;

        if (!do_full) continue;

        float R_alb = fmaxf(0.70f, fminf(2.5f, lmu / s_mumu_swir));
        float d1_s = df64_to_f32(numd1) * inv_dd1;
        float d2_s = df64_to_f32(numd2) * inv_dd2;
        ch4_d1_out[idx] = isfinite(d1_s) ? fmaxf(-8000.0f, fminf(120000.0f, d1_s * inv_amf)) : 0.0f;
        ch4_d2_out[idx] = isfinite(d2_s) ? fmaxf(-8000.0f, fminf(120000.0f, d2_s * inv_amf)) : 0.0f;

        float abs_sens = fmaxf(1e-12f, fabsf(sens_dot));
        float unc_v = (sqrtf(fmaxf(0.0f, unc_num)) / abs_sens) * inv_amf;
        ch4_unc_out[idx]  = isfinite(unc_v) ? fminf(10000.0f, unc_v) : 0.0f;
        ch4_sens_out[idx] = fminf(5.0f, abs_sens * inv_d4);

        float c2_s = df64_to_f32(num2) * inv_d2 / R_alb;
        co2_mf_out[idx] = isfinite(c2_s) ? fmaxf(-150000.0f, fminf(600000.0f, c2_s * inv_amf)) : 0.0f;

        // Exact Non-Linear HITRAN2020 Curve-of-Growth Inversion through 212-band mineral-cancelling filter
        float m_obs = c_mf_slant / R_alb;
        float c_est = fmaxf(-3500.0f, fminf(200000.0f, m_obs));
        if (fabsf(m_obs) > 150.0f) {
            int nc = s_n_ch4;
            #pragma unroll 1
            for (int it = 0; it < 5; ++it) {
                float f_val = 0.0f, df_val = 0.0f;
                #pragma unroll 1
                for (int k = 0; k < nc; ++k) {
                    int b = s_ch4_b[k];
                    float tau, dtau;
                    eval_tau_ch4(b, c_est, tau, dtau);
                    float tr = expf(-fmaxf(-1.5f, fminf(8.0f, tau)));
                    float wm = s_w4[b] * s_mu[b];
                    f_val  = fmaf(wm, tr - 1.0f, f_val);
                    df_val = fmaf(wm, -tr * dtau, df_val);
                }
                f_val  *= inv_d4;
                df_val *= inv_d4;
                if (df_val < 0.05f || !isfinite(df_val)) break;
                float step = (m_obs - f_val) / df_val;
                step = fmaxf(-15000.0f, fminf(25000.0f, step));
                c_est = fmaxf(-3500.0f, fminf(220000.0f, c_est + step));
                if (fabsf(step) < 1.0f) break;
            }
        }
        ch4_nl_out[idx] = c_est * inv_amf;
    }
}

// ============================================================================
// Minimal Native Zero-Dependency EPSG:4326 Float32 GeoTIFF Writer (Matches NASA!)
// ============================================================================
static bool write_geotiff_f32(const std::string& path, const float* img, int H, int W, const double gt[6]) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[ERR] Cannot write GeoTIFF %s\n", path.c_str()); return false; }

    // GeoTIFF metadata payloads placed immediately after IFD
    double pixel_scale[3] = { fabs(gt[1]), fabs(gt[5]), 0.0 };
    double tiepoint[6]    = { 0.0, 0.0, 0.0, gt[0], gt[3], 0.0 };
    uint16_t geokeys[16]  = {
        1, 1, 0, 3,          // KeyDirectoryVersion=1, Revision=1.0, NumberOfKeys=3
        1024, 0, 1, 2,       // GTModelTypeGeoKey = ModelTypeGeographic (2)
        1025, 0, 1, 1,       // GTRasterTypeGeoKey = RasterPixelIsArea (1)
        2048, 0, 1, 4326     // GeographicTypeGeoKey = WGS 84 (4326)
    };
    const char nodata_str[8] = "-9999\0\0"; // 6 bytes incl NUL, padded

    const uint16_t n_tags = 14;
    uint32_t ifd_off   = 8u;
    uint32_t extra_off = ifd_off + 2u + n_tags * 12u + 4u;
    uint32_t scale_off = extra_off;
    uint32_t tie_off   = scale_off + 24u;
    uint32_t gkey_off  = tie_off + 48u;
    uint32_t nd_off    = gkey_off + 32u;
    uint32_t data_off  = (nd_off + 16u + 15u) & ~15u;
    uint32_t n_bytes   = (uint32_t)((size_t)H * W * 4);

    // TIFF Header (Little-Endian, classic 32-bit TIFF; 2300x1900x4 = ~17 MB << 4 GB)
    uint8_t hdr[8] = { 'I', 'I', 42, 0, 8, 0, 0, 0 };
    fwrite(hdr, 1, 8, f);
    fwrite(&n_tags, 2, 1, f);

    auto put_tag = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t val_or_off) {
        fwrite(&tag, 2, 1, f);
        fwrite(&type, 2, 1, f);
        fwrite(&count, 4, 1, f);
        fwrite(&val_or_off, 4, 1, f);
    };
    // TIFF IFD tags MUST be in strictly ascending tag ID order!
    put_tag(256,   4, 1, (uint32_t)W);      // ImageWidth (LONG)
    put_tag(257,   4, 1, (uint32_t)H);      // ImageLength (LONG)
    put_tag(258,   3, 1, 32u);              // BitsPerSample = 32 (SHORT)
    put_tag(259,   3, 1, 1u);               // Compression = None (SHORT)
    put_tag(262,   3, 1, 1u);               // Photometric = MinIsBlack (SHORT)
    put_tag(273,   4, 1, data_off);         // StripOffsets (LONG)
    put_tag(277,   3, 1, 1u);               // SamplesPerPixel = 1 (SHORT)
    put_tag(278,   4, 1, (uint32_t)H);      // RowsPerStrip = H (LONG)
    put_tag(279,   4, 1, n_bytes);          // StripByteCounts (LONG)
    put_tag(339,   3, 1, 3u);               // SampleFormat = 3 (IEEE Floating Point)
    put_tag(33550, 12, 3, scale_off);       // ModelPixelScaleTag (DOUBLE x3)
    put_tag(33922, 12, 6, tie_off);         // ModelTiepointTag (DOUBLE x6)
    put_tag(34735, 3, 16, gkey_off);        // GeoKeyDirectoryTag (SHORT x16)
    put_tag(42113, 2, 6, nd_off);           // GDAL_NODATA ASCII "-9999\0"

    uint32_t next_ifd = 0;
    fwrite(&next_ifd, 4, 1, f);
    fwrite(pixel_scale, 8, 3, f);
    fwrite(tiepoint, 8, 6, f);
    fwrite(geokeys, 2, 16, f);
    fwrite(nodata_str, 1, 8, f);
    while ((uint32_t)ftell(f) < data_off) fputc(0, f);
    fwrite(img, 4, (size_t)H * W, f);
    fclose(f);
    return true;
}

static float compute_sza_deg(int year, int month, int day, int hour, int minute, int second, double lat_deg, double lon_deg) {
    static const int mdays[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
    int doy = mdays[std::max(0, std::min(11, month - 1))] + day;
    double utc_h = hour + minute / 60.0 + second / 3600.0;
    double gam = 2.0 * M_PI / 365.0 * (doy - 1 + (utc_h - 12.0) / 24.0);
    double eqtime = 229.18 * (0.000075 + 0.001868*cos(gam) - 0.032077*sin(gam) - 0.014615*cos(2*gam) - 0.040849*sin(2*gam));
    double decl = 0.006918 - 0.399912*cos(gam) + 0.070257*sin(gam) - 0.006758*cos(2*gam) + 0.000907*sin(2*gam) - 0.002697*cos(3*gam) + 0.00148*sin(3*gam);
    double tst = fmod(utc_h * 60.0 + eqtime + 4.0 * lon_deg + 1440.0, 1440.0);
    double ha = (tst / 4.0 - 180.0) * M_PI / 180.0;
    double lr = lat_deg * M_PI / 180.0;
    double csz = std::max(-1.0, std::min(1.0, sin(lr)*sin(decl) + cos(lr)*cos(decl)*cos(ha)));
    return (float)(acos(csz) * 180.0 / M_PI);
}

static bool parse_emit_timestamp(const std::string& path, int& Y, int& M, int& D, int& h, int& m, int& s) {
    size_t pos = path.find("_20");
    while (pos != std::string::npos && pos + 16 < path.size()) {
        if (path[pos + 9] == 'T' && std::isdigit(path[pos + 1])) {
            if (sscanf(path.c_str() + pos + 1, "%4d%2d%2dT%2d%2d%2d", &Y, &M, &D, &h, &m, &s) == 6) return true;
        }
        pos = path.find("_20", pos + 1);
    }
    return false;
}

struct SurfaceCtxGrid {
    int H = 0, W = 0;
    double lat_min = 0, lat_max = 0, lon_min = 0, lon_max = 0;
    std::vector<uint8_t> wc;
    std::vector<float> slope;
    bool load(const std::string& path) {
        if (path.empty()) return false;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t hdr[4]; float bb[4];
        if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x58434653u || fread(bb, 4, 4, f) != 4) { fclose(f); return false; }
        H = (int)hdr[2]; W = (int)hdr[3];
        lat_min = bb[0]; lat_max = bb[1]; lon_min = bb[2]; lon_max = bb[3];
        wc.resize((size_t)H * W); slope.resize((size_t)H * W);
        if (fread(wc.data(), 1, (size_t)H * W, f) != (size_t)H * W ||
            fread(slope.data(), 4, (size_t)H * W, f) != (size_t)H * W) { fclose(f); return false; }
        fclose(f);
        printf("[SURF-CTX] Loaded ESA WorldCover 10m + Copernicus 30m DEM slope grid: %dx%d\n", H, W);
        return true;
    }
    void sample(double lat, double lon, uint8_t& out_wc, float& out_sl) const {
        if (H <= 0 || W <= 0 || lat < lat_min || lat > lat_max || lon < lon_min || lon > lon_max) { out_wc = 0; out_sl = 0.0f; return; }
        int r = std::max(0, std::min(H - 1, (int)((lat_max - lat) / (lat_max - lat_min) * (H - 1))));
        int c = std::max(0, std::min(W - 1, (int)((lon - lon_min) / (lon_max - lon_min) * (W - 1))));
        out_wc = wc[(size_t)r * W + c];
        out_sl = slope[(size_t)r * W + c];
    }
};

static std::string resolve_emit_rad_input(const std::string& in) {
    if (in.empty()) return in;
    if (in.rfind("http://", 0) == 0 || in.rfind("https://", 0) == 0 || in.rfind("s3://", 0) == 0) return in;
    if (FILE* f = fopen(in.c_str(), "rb")) { fclose(f); return in; }
    for (size_t pos = 0; pos + 15 <= in.size(); ++pos) {
        if (in[pos] == '2' && in[pos + 1] == '0' && in[pos + 8] == 'T' &&
            std::isdigit((unsigned char)in[pos + 2]) && std::isdigit((unsigned char)in[pos + 9])) {
            int Y, M, D, h, m, s;
            if (sscanf(in.c_str() + pos, "%4d%2d%2dT%2d%2d%2d", &Y, &M, &D, &h, &m, &s) == 6) {
                char ts[32];
                snprintf(ts, sizeof(ts), "%04d%02d%02dT%02d%02d%02d", Y, M, D, h, m, s);
                std::string url = std::string("https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_") + ts + "/EMIT_L1B_RAD_002_" + ts + ".nc";
                printf("[RESOLVE] Granule '%s' -> %s\n", in.c_str(), url.c_str());
                return url;
            }
        }
    }
    return in;
}

int main(int argc, char** argv) {
    std::string rad_url, lut_path = "cache/emit_full212_lut.bin", surf_path, spectf_mask_path;
    std::string out_path = "out/emit_v3.plumeout", plumes_json_path, plumes_geojson_path, geotiff_prefix;
    float wind_u10 = 4.0f, wind_to_deg = -1.0f, ps_hpa = 1013.25f, temp_k = 296.0f, alpha_shrink = 1e-10f, pwv_override = -1.0f;
    double lat_min = -90, lat_max = 90, lon_min = -180, lon_max = 180;
    bool has_bbox = false, spectf_strict = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--rad" || a == "--granule") rad_url = next();
        else if (a == "--lut") lut_path = next();
        else if (a == "--surface-ctx") surf_path = next();
        else if (a == "--spectf-mask") spectf_mask_path = next();
        else if (a == "--spectf-strict") spectf_strict = true;
        else if (a == "--out") out_path = next();
        else if (a == "--plumes-json") plumes_json_path = next();
        else if (a == "--plumes-geojson") plumes_geojson_path = next();
        else if (a == "--geotiff-prefix") geotiff_prefix = next();
        else if (a == "--wind-u10") wind_u10 = (float)atof(next().c_str());
        else if (a == "--wind-to-deg") wind_to_deg = (float)atof(next().c_str());
        else if (a == "--ps-hpa") ps_hpa = (float)atof(next().c_str());
        else if (a == "--temp-k") temp_k = (float)atof(next().c_str());
        else if (a == "--pwv") pwv_override = (float)atof(next().c_str());
        else if (a == "--alpha") alpha_shrink = (float)atof(next().c_str());
        else if (a == "--bbox") { sscanf(next().c_str(), "%lf,%lf,%lf,%lf", &lat_min, &lat_max, &lon_min, &lon_max); has_bbox = true; }
    }
    if (rad_url.empty()) {
        fprintf(stderr, "Usage: emit-v3-gpu --granule <EMIT_L1B_RAD_002_YYYYMMDDTHHMMSS | YYYYMMDDTHHMMSS | local.nc | https://...> [--spectf-mask mask.maskbin] [--spectf-strict] [--geotiff-prefix out/scene] [--plumes-geojson out/plumes.geojson] [--out out.plumeout]\n");
        return 1;
    }
    rad_url = resolve_emit_rad_input(rad_url);

    auto t_wall0 = std::chrono::steady_clock::now();
    MultiPwvLUT mLUT;
    if (!load_lut212_v2(lut_path, mLUT)) return 1;
    int M = mLUT.n_b;

    SurfaceCtxGrid sctx;
    bool has_surf = sctx.load(surf_path);

    auto t_io0 = std::chrono::steady_clock::now();
    hid_t fid = s5p_s3::open_h5_readonly(rad_url);
    if (fid < 0) {
        fprintf(stderr, "[ERR] Cannot open %s\n", rad_url.c_str());
        if (rad_url.find("earthdatacloud.nasa.gov") != std::string::npos)
            fprintf(stderr, "[HINT] Set EARTHDATA_TOKEN=<NASA_Earthdata_Bearer_Token> or save it to ~/.earthdata_token\n");
        return 1;
    }

    auto rd2d_f64 = [&](const char* p, std::vector<double>& v, int& Hr, int& Wr) {
        hid_t d = H5Dopen2(fid, p, H5P_DEFAULT);
        if (d < 0) return false;
        hid_t s = H5Dget_space(d);
        hsize_t dims[2] = {0, 0};
        H5Sget_simple_extent_dims(s, dims, nullptr);
        Hr = (int)dims[0]; Wr = (int)dims[1];
        v.resize((size_t)Hr * Wr);
        herr_t e = H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(s); H5Dclose(d);
        return e >= 0;
    };
    auto rd2d_i32 = [&](const char* p, std::vector<int32_t>& v, int& Hr, int& Wr) {
        hid_t d = H5Dopen2(fid, p, H5P_DEFAULT);
        if (d < 0) return false;
        hid_t s = H5Dget_space(d);
        hsize_t dims[2] = {0, 0};
        H5Sget_simple_extent_dims(s, dims, nullptr);
        Hr = (int)dims[0]; Wr = (int)dims[1];
        v.resize((size_t)Hr * Wr);
        herr_t e = H5Dread(d, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(s); H5Dclose(d);
        return e >= 0;
    };

    std::vector<double> lat_f, lon_f, elev_f;
    int H_full = 0, W_full = 0, He = 0, We = 0;
    if (!rd2d_f64("location/lat", lat_f, H_full, W_full) || !rd2d_f64("location/lon", lon_f, H_full, W_full)) {
        fprintf(stderr, "[ERR] Failed reading location/lat,lon\n"); H5Fclose(fid); return 1;
    }
    bool has_elev = rd2d_f64("location/elev", elev_f, He, We) && He == H_full && We == W_full;

    // Optional GLT + geotransform read for native North-Up GeoTIFF export (Upgrade #6!)
    std::vector<int32_t> glt_x, glt_y;
    int glt_H = 0, glt_W = 0;
    double gt[6] = {0};
    bool has_glt = false;
    if (!geotiff_prefix.empty() && !has_bbox) {
        int gxH = 0, gxW = 0, gyH = 0, gyW = 0;
        if (rd2d_i32("location/glt_x", glt_x, gxH, gxW) && rd2d_i32("location/glt_y", glt_y, gyH, gyW) && gxH == gyH && gxW == gyW) {
            hid_t attr = H5Aopen(fid, "geotransform", H5P_DEFAULT);
            if (attr >= 0) {
                if (H5Aread(attr, H5T_NATIVE_DOUBLE, gt) >= 0) { glt_H = gxH; glt_W = gxW; has_glt = true; }
                H5Aclose(attr);
            }
        }
        if (has_glt) printf("[GLT] Loaded exact NASA GLT (%dx%d, lon0=%.5f, lat0=%.5f, d=%.6f)\n", glt_H, glt_W, gt[0], gt[3], gt[1]);
    }

    int y0 = 0, y1 = H_full, x0 = 0, x1 = W_full;
    if (has_bbox) {
        y0 = H_full; y1 = 0; x0 = W_full; x1 = 0;
        for (int y = 0; y < H_full; ++y)
            for (int x = 0; x < W_full; ++x) {
                double la = lat_f[(size_t)y * W_full + x], lo = lon_f[(size_t)y * W_full + x];
                if (la >= lat_min && la <= lat_max && lo >= lon_min && lo <= lon_max) {
                    y0 = std::min(y0, y); y1 = std::max(y1, y + 1);
                    x0 = std::min(x0, x); x1 = std::max(x1, x + 1);
                }
            }
        y0 = std::max(0, y0 - 128); y1 = std::min(H_full, y1 + 128);
    }
    int H = y1 - y0, W = x1 - x0;
    size_t n_px = (size_t)H * W;
    printf("[EMIT-V3-IO] Scene %dx%d -> ROI [%d..%d, %d..%d] (%dx%d = %zu px, M_FULL=%d bands)\n",
           H_full, W_full, y0, y1, x0, x1, H, W, n_px, M);

    int Y = 2023, Mo = 6, Da = 8, hr = 16, mn = 23, sc = 22;
    parse_emit_timestamp(rad_url, Y, Mo, Da, hr, mn, sc);
    std::vector<float> h_lat(n_px), h_lon(n_px), h_amf_col(n_px), h_mus(n_px);
    std::vector<uint8_t> h_wc(n_px, 0), h_good_col(n_px, 0), h_slope_ok(n_px, 1);
    double sza_sum = 0.0, elev_sum = 0.0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t pf = (size_t)(y0 + y) * W_full + (x0 + x);
            size_t p  = (size_t)y * W + x;
            size_t pc = (size_t)x * H + y;
            h_lat[p] = (float)lat_f[pf];
            h_lon[p] = (float)lon_f[pf];
            float sza = compute_sza_deg(Y, Mo, Da, hr, mn, sc, lat_f[pf], lon_f[pf]);
            sza_sum += sza;
            float mus = std::max(0.20f, cosf(sza * 0.0174532925f));
            h_mus[p] = mus;
            float elev_m = (has_elev && std::isfinite(elev_f[pf])) ? (float)elev_f[pf] : 0.0f;
            elev_m = std::max(-500.0f, std::min(6000.0f, elev_m));
            elev_sum += elev_m;
            float rho_rel = expf(-elev_m / 8500.0f) * (296.0f / std::max(240.0f, temp_k));
            h_amf_col[pc] = (1.0f / mus + 1.003f) * rho_rel;
            float sl = 0.0f;
            if (has_surf) sctx.sample(lat_f[pf], lon_f[pf], h_wc[p], sl);
            h_slope_ok[p] = (h_wc[p] != 70 && sl <= 28.0f) ? 1u : 0u;
        }
    }
    printf("[EMIT-V3-GEO] Mean SZA=%.1f deg | Mean Elev=%.0f m | Temp=%.0f K\n",
           sza_sum / std::max((size_t)1, n_px), elev_sum / std::max((size_t)1, n_px), temp_k);

    // Find diagnostic band indices inside the 212 active bands for live cloud/water/PWV/flare masks!
    auto find_band = [&](float target_nm) {
        int best_b = 0; float bd = 1e9f;
        for (int b = 0; b < M; ++b) { float d = fabsf(mLUT.wl[b] - target_nm); if (d < bd) { bd = d; best_b = b; } }
        return best_b;
    };
    int b507 = find_band(507.0f), b560 = find_band(560.0f), b865 = find_band(865.0f);
    int b940 = find_band(940.0f), b1035 = find_band(1035.0f), b1650 = find_band(1650.0f);
    int b2200 = find_band(2200.0f), b2389 = find_band(2389.5f);
    float w_hi_940 = (mLUT.wl[b940] - mLUT.wl[b865]) / std::max(1.0f, mLUT.wl[b1035] - mLUT.wl[b865]);
    float w_lo_940 = 1.0f - w_hi_940;

    // Stream 64-row slabs zero-disk & transpose into column-major rad_col[W][H][M]
    std::vector<float> rad_col(n_px * M);
    std::vector<uint8_t> raw_bad(n_px, 0), raw_flare(n_px, 0), raw_sat(n_px, 0);
    {
        hid_t d = H5Dopen2(fid, "radiance", H5P_DEFAULT);
        hid_t fsp = H5Dget_space(d);
        hsize_t fdims[3] = {0, 0, 0};
        H5Sget_simple_extent_dims(fsp, fdims, nullptr);
        int NB_FULL = (int)fdims[2];
        int slab_rows = 64;
        std::vector<float> slab((size_t)slab_rows * W * NB_FULL);
        for (int ry = 0; ry < H; ry += slab_rows) {
            int rh = std::min(slab_rows, H - ry);
            hsize_t start[3] = { (hsize_t)(y0 + ry), (hsize_t)x0, 0 };
            hsize_t count[3] = { (hsize_t)rh,        (hsize_t)W,  (hsize_t)NB_FULL };
            H5Sselect_hyperslab(fsp, H5S_SELECT_SET, start, nullptr, count, nullptr);
            hid_t msp = H5Screate_simple(3, count, nullptr);
            herr_t e = H5Dread(d, H5T_NATIVE_FLOAT, msp, fsp, H5P_DEFAULT, slab.data());
            H5Sclose(msp);
            if (e < 0) { fprintf(stderr, "[ERR] Slab read failed at %d\n", ry); H5Sclose(fsp); H5Dclose(d); H5Fclose(fid); return 1; }
            for (int r = 0; r < rh; ++r) {
                int y = ry + r;
                for (int x = 0; x < W; ++x) {
                    const float* src = slab.data() + ((size_t)r * W + x) * NB_FULL;
                    size_t p  = (size_t)y * W + x;
                    size_t pc = (size_t)x * H + y;
                    float* dst = rad_col.data() + pc * M;
                    bool bad = false, sat = false;
                    for (int b = 0; b < M; ++b) {
                        float v = src[mLUT.idx_full[b]];
                        if (!std::isfinite(v) || v <= -0.05f) { bad = true; if (v < -1.0f) sat = true; v = 0.0f; }
                        else if (v > 65.0f) { sat = true; }
                        dst[b] = v;
                    }
                    raw_bad[p] = bad ? 1u : 0u;
                    raw_sat[p] = sat ? 1u : 0u;
                    if (!bad && dst[b2389] > 1.5f) raw_flare[p] = 1u;
                }
            }
        }
        H5Sclose(fsp); H5Dclose(d);
    }
    H5Fclose(fid);
    double io_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();
    printf("[EMIT-V3-IO] Streamed & transposed %dx%dx%d full-spectrum cube (%.1f MB) in %.2f s\n",
           H, W, M, rad_col.size() * 4.0 / 1e6, io_s);

    // ========================================================================
    // UPGRADES #2, #3, #4: Pre-Sigma 5x5 Flare/Sat Dilation + Live Cloud/Water
    //                      Masking + Live 940 nm Scene Water Vapor (PWV)!
    // ========================================================================
    std::vector<uint8_t> dil_flare_sat(n_px, 0);
    int n_raw_fl = 0, n_raw_sat = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t p = (size_t)y * W + x;
            if (raw_flare[p]) {
                n_raw_fl++;
                for (int dy = -2; dy <= 2; ++dy) {
                    int ny = y + dy; if (ny < 0 || ny >= H) continue;
                    for (int dx = -2; dx <= 2; ++dx) {
                        int nx = x + dx; if (nx < 0 || nx >= W) continue;
                        dil_flare_sat[(size_t)ny * W + nx] = 1u;
                    }
                }
            }
            if (raw_sat[p]) {
                n_raw_sat++;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = y + dy; if (ny < 0 || ny >= H) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = x + dx; if (nx < 0 || nx >= W) continue;
                        dil_flare_sat[(size_t)ny * W + nx] = 1u;
                    }
                }
            }
        }
    }

    // Optional external spectf-gpu 7-band cloud/cirrus/water mask (.maskbin, exact NASA L2A_MASK parity!)
    // Default (NASA L2B_CH4ENH-aligned): hard-masks opaque clouds (b0) + 1.38um cirrus (b1) + 1.0um water (b2)
    // so 2.3um SWIR keeps real methane plumes shining through thin clouds, while tagging each plume with SpecTf prob (b4)!
    // Pass --spectf-strict to also hard-mask all SpecTf > 0.51 thin-cloud pixels (lowest noise MAD, 0 cloud-edge spikes).
    std::vector<uint8_t> stf_opaque, stf_cloud, stf_cirrus, stf_water;
    std::vector<float>   stf_prob;
    bool has_stf_mask = false;
    if (!spectf_mask_path.empty()) {
        FILE* fm = fopen(spectf_mask_path.c_str(), "rb");
        if (fm) {
            uint32_t mh[8] = {0}; float mm[4] = {0};
            if (fread(mh, 4, 8, fm) == 8 && fread(mm, 4, 4, fm) == 4 && mh[0] == 0x4D534B37u && (int)mh[2] == H_full && (int)mh[3] == W_full) {
                size_t nf = (size_t)H_full * W_full;
                std::vector<uint8_t> b0(nf), b1(nf), b2(nf), b3(nf), b5(nf);
                std::vector<float> b4(nf);
                if (fread(b0.data(), 1, nf, fm) == nf && fread(b1.data(), 1, nf, fm) == nf &&
                    fread(b2.data(), 1, nf, fm) == nf && fread(b3.data(), 1, nf, fm) == nf &&
                    fread(b4.data(), 4, nf, fm) == nf && fread(b5.data(), 1, nf, fm) == nf) {
                    stf_opaque.resize(n_px); stf_cloud.resize(n_px); stf_cirrus.resize(n_px); stf_water.resize(n_px); stf_prob.resize(n_px);
                    for (int y = 0; y < H; ++y)
                        for (int x = 0; x < W; ++x) {
                            size_t pf = (size_t)(y0 + y) * W_full + (x0 + x);
                            size_t p  = (size_t)y * W + x;
                            stf_opaque[p] = b0[pf]; // Opaque Cloud Flag (Band 0)
                            stf_cirrus[p] = b1[pf]; // 1.38um Cirrus Flag (Band 1)
                            stf_water[p]  = b2[pf]; // 1.00um Water Flag (Band 2)
                            stf_prob[p]   = b4[pf]; // SpecTf Cloud Probability (Band 4)
                            stf_cloud[p]  = b5[pf]; // SpecTf Cloud Flag >0.51 (Band 5)
                        }
                    has_stf_mask = true;
                    printf("[SPECTF-MASK] Loaded %s (%dx%d | mode=%s: opaque+cirrus+water%s)\n",
                           spectf_mask_path.c_str(), H_full, W_full,
                           spectf_strict ? "STRICT" : "SWIR-CH4",
                           spectf_strict ? "+SpecTf-hard" : "+SpecTf-QC-tag");
                }
            }
            fclose(fm);
        }
    }

    int n_cloud = 0, n_water = 0, n_good_tot = 0;
    std::vector<float> cibr_samples;
    cibr_samples.reserve(n_px / 8);
    std::vector<int> col_good_raw(W, 0);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t p  = (size_t)y * W + x;
            size_t pc = (size_t)x * H + y;
            if (raw_bad[p] || dil_flare_sat[p] || !h_slope_ok[p]) { h_good_col[pc] = 0u; continue; }
            const float* L = rad_col.data() + pc * M;
            float k_rho = 3.14159265f / h_mus[p];
            float r507  = L[b507]  * k_rho / mLUT.e0[b507];
            float r560  = L[b560]  * k_rho / mLUT.e0[b560];
            float r865  = L[b865]  * k_rho / mLUT.e0[b865];
            float r1650 = L[b1650] * k_rho / mLUT.e0[b1650];
            float r2200 = L[b2200] * k_rho / mLUT.e0[b2200];

            bool is_cloud = has_stf_mask
                ? (spectf_strict ? (stf_cloud[p] != 0 || stf_cirrus[p] != 0) : (stf_opaque[p] != 0 || stf_cirrus[p] != 0))
                : (r507 > 0.48f && r560 > 0.48f && r865 > 0.45f && (r507 / std::max(r2200, 0.05f)) > 0.90f);
            float ndwi = (r560 - r865) / std::max(r560 + r865, 1e-4f);
            bool is_water = has_stf_mask
                ? (stf_water[p] != 0 || (r1650 < 0.045f && r2200 < 0.035f))
                : ((r1650 < 0.045f && r2200 < 0.035f) || (ndwi > 0.12f && r1650 < 0.09f) || (h_wc[p] == 80 && r1650 < 0.11f));
            if (is_cloud) { n_cloud++; h_good_col[pc] = 0u; continue; }
            if (is_water) { n_water++; h_good_col[pc] = 0u; continue; }

            h_good_col[pc] = 1u;
            col_good_raw[x]++;
            n_good_tot++;

            // Sample 940 nm H2O Continuum-Interpolated Band Ratio (CIBR) on bright clean land pixels
            if ((p & 7) == 0 && L[b865] > 1.5f && L[b1035] > 0.8f) {
                float r_lo  = L[b865]  / mLUT.e0[b865];
                float r_abs = L[b940]  / mLUT.e0[b940];
                float r_hi  = L[b1035] / mLUT.e0[b1035];
                float cibr = r_abs / std::max(1e-5f, w_lo_940 * r_lo + w_hi_940 * r_hi);
                if (cibr > 0.05f && cibr < 0.95f) cibr_samples.push_back(cibr);
            }
        }
    }

    // Estimate live scene column water vapor (PWV in cm) from median 940 nm CIBR!
    float pwv_scene = 1.8f;
    if (pwv_override > 0.0f) {
        pwv_scene = pwv_override;
    } else if (cibr_samples.size() > 100) {
        std::nth_element(cibr_samples.begin(), cibr_samples.begin() + cibr_samples.size() / 2, cibr_samples.end());
        float med_cibr = cibr_samples[cibr_samples.size() / 2];
        // Note: cibr940_grid is monotonically DECREASING with PWV (0.559 -> 0.342 -> 0.211 -> 0.131)
        // Adjust for actual scene mean AMF vs amf_ref=2.1:
        float mean_amf = 1.0f / std::max(0.25f, cosf((float)(sza_sum / std::max((size_t)1, n_px)) * 0.0174532925f)) + 1.003f;
        float pwv_slant_equiv = mLUT.pwv_grid[0];
        if (med_cibr >= mLUT.cibr940_grid[0]) pwv_slant_equiv = mLUT.pwv_grid[0];
        else if (med_cibr <= mLUT.cibr940_grid[mLUT.n_pwv - 1]) pwv_slant_equiv = mLUT.pwv_grid[mLUT.n_pwv - 1];
        else {
            for (int ip = 0; ip + 1 < mLUT.n_pwv; ++ip) {
                float c0 = mLUT.cibr940_grid[ip], c1 = mLUT.cibr940_grid[ip + 1];
                if (med_cibr <= c0 && med_cibr >= c1) {
                    float f = (c0 - med_cibr) / std::max(1e-5f, c0 - c1);
                    pwv_slant_equiv = mLUT.pwv_grid[ip] + f * (mLUT.pwv_grid[ip + 1] - mLUT.pwv_grid[ip]);
                    break;
                }
            }
        }
        pwv_scene = std::max(0.4f, std::min(5.0f, pwv_slant_equiv * (2.1f / mean_amf)));
        printf("[LIVE-MASKS] Good=%d | LiveWater=%d | LiveCloud=%d | 5x5-Flares=%d (raw=%d) | Sat=%d | Live940nm CIBR=%.3f -> PWV=%.2f cm\n",
               n_good_tot, n_water, n_cloud, (int)std::count(dil_flare_sat.begin(), dil_flare_sat.end(), 1u),
               n_raw_fl, n_raw_sat, med_cibr, pwv_scene);
    }

    EmitFull212LUT LUT{};
    instantiate_lut_for_pwv(mLUT, pwv_scene, LUT);
    CUDA_CHECK(cudaMemcpyToSymbol(c_lut, &LUT, sizeof(EmitFull212LUT)));

    // ========================================================================
    // UPGRADE #1: Coastal / Cloudy Column Pooling (Eliminates N < 212 Singularity!)
    //   Normal columns (>= 350 good land px): strict per-column [x, x] (exact NASA!)
    //   Narrow coastal/cloudy columns (1..349 px): expand [xlo..xhi] until >= 450 px!
    // ========================================================================
    std::vector<int> h_xlo(W), h_xhi(W);
    int n_pooled = 0;
    for (int x = 0; x < W; ++x) {
        if (col_good_raw[x] == 0) { h_xlo[x] = x; h_xhi[x] = x; continue; }
        if (col_good_raw[x] >= 350) { h_xlo[x] = x; h_xhi[x] = x; continue; }
        int xl = x, xh = x, tot = col_good_raw[x];
        for (int rad = 1; rad <= 64 && tot < 450; ++rad) {
            if (x - rad >= 0) { xl = x - rad; tot += col_good_raw[xl]; }
            if (x + rad < W)  { xh = x + rad; tot += col_good_raw[xh]; }
        }
        h_xlo[x] = xl; h_xhi[x] = xh;
        n_pooled++;
    }
    printf("[COL-POOL] Full-rank 212x212 coastal/cloudy pooling active on %d / %d narrow columns (threshold=350 -> target=450 px)\n",
           n_pooled, W);

    // 2. Upload to GPU & run 2-Pass Exact 212x212 Covariance + Householder/QL Eigensolver + DiffMF + Uncertainty + IMAP-DOAS!
    float *d_rad = nullptr, *d_amf = nullptr, *d_mu = nullptr;
    float *d_w4 = nullptr, *d_d4 = nullptr, *d_wd1 = nullptr, *d_dd1 = nullptr, *d_wd2 = nullptr, *d_dd2 = nullptr, *d_w2 = nullptr, *d_d2 = nullptr;
    float *d_c4m0 = nullptr, *d_c4m = nullptr, *d_c4nl = nullptr, *d_c4d1 = nullptr, *d_c4d2 = nullptr, *d_c4unc = nullptr, *d_c4sens = nullptr, *d_c2m = nullptr, *d_flare = nullptr;
    uint8_t *d_good = nullptr;
    int *d_cnt = nullptr, *d_xlo = nullptr, *d_xhi = nullptr;
    df64 *d_cov_batch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_rad,       rad_col.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_amf,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_good,      n_px * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_mu,        (size_t)W * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt,       (size_t)W * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_xlo,       (size_t)W * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_xhi,       (size_t)W * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_w4,        (size_t)W * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d4,        (size_t)W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wd1,       (size_t)W * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dd1,       (size_t)W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wd2,       (size_t)W * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dd2,       (size_t)W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w2,        (size_t)W * M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d2,        (size_t)W * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cov_batch, (size_t)B_COL * M * M * sizeof(df64)));
    CUDA_CHECK(cudaMalloc(&d_c4m0,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4m,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4nl,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4d1,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4d2,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4unc,     n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4sens,    n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c2m,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flare,     n_px * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_rad,  rad_col.data(),    rad_col.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_amf,  h_amf_col.data(),  n_px * sizeof(float),           cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_good, h_good_col.data(), n_px * sizeof(uint8_t),         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xlo,  h_xlo.data(),      (size_t)W * sizeof(int),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xhi,  h_xhi.data(),      (size_t)W * sizeof(int),        cudaMemcpyHostToDevice));

    int n_tgrid = (M + 31) / 32;
    int n_utiles = n_tgrid * (n_tgrid + 1) / 2;

    cudaEvent_t e0, e1, e2;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));

    CUDA_CHECK(cudaEventRecord(e0));
    // Pass 1 (Fast df64 Cholesky): flag strong plumes (>950 slant) so giant plumes never self-subtract!
    k_col212_mean<<<W, 256>>>(d_rad, d_good, nullptr, d_xlo, d_xhi, d_mu, d_cnt, H, W, M);
    for (int xs = 0; xs < W; xs += B_COL) {
        int bc = std::min(B_COL, W - xs);
        k_col212_cov_tiled<<<dim3(n_utiles, bc), dim3(16, 16)>>>(d_rad, d_good, d_mu, d_cnt, d_xlo, d_xhi, nullptr, d_cov_batch, xs, bc, H, M, n_tgrid, alpha_shrink);
        k_col212_chol_solve<<<bc, 256>>>(d_cov_batch, d_mu, d_cnt, d_w4, d_d4, xs, bc, M);
    }
    k_col212_apply_full<<<W, 256>>>(d_rad, d_good, d_amf, d_mu, d_cnt, d_w4, d_d4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    d_c4m0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, H, W, M, 0);

    // Pass 2 (Exact df64 Householder + Implicit QL Eigensolver -> D0 + DiffMF D1 + DiffMF D2 + CO2!)
    k_col212_mean<<<W, 256>>>(d_rad, d_good, d_c4m0, d_xlo, d_xhi, d_mu, d_cnt, H, W, M);
    for (int xs = 0; xs < W; xs += B_COL) {
        int bc = std::min(B_COL, W - xs);
        k_col212_cov_tiled<<<dim3(n_utiles, bc), dim3(16, 16)>>>(d_rad, d_good, d_mu, d_cnt, d_xlo, d_xhi, d_c4m0, d_cov_batch, xs, bc, H, M, n_tgrid, alpha_shrink);
        k_col212_eigh_diffmf<<<bc, 256>>>(d_cov_batch, d_mu, d_cnt, d_w4, d_d4, d_wd1, d_dd1, d_wd2, d_dd2, d_w2, d_d2, xs, bc, M);
    }
    CUDA_CHECK(cudaEventRecord(e1));

    // Stage 2: Apply 212-band MF + DiffMF (D1/D2) + Uncertainty + Sensitivity + Non-Linear IMAP-DOAS!
    k_col212_apply_full<<<W, 256>>>(d_rad, d_good, d_amf, d_mu, d_cnt, d_w4, d_d4, d_wd1, d_dd1, d_wd2, d_dd2, d_w2, d_d2,
                                    d_c4m, d_c4nl, d_c4d1, d_c4d2, d_c4unc, d_c4sens, d_c2m, d_flare, H, W, M, 1);
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaEventSynchronize(e2));

    float ms_s1 = 0.0f, ms_s2 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_s1, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_s2, e1, e2));
    float ms_tot = ms_s1 + ms_s2;

    std::vector<float> h_c4m_col(n_px), h_c4nl_col(n_px), h_c4d1_col(n_px), h_c4d2_col(n_px);
    std::vector<float> h_c4unc_col(n_px), h_c4sens_col(n_px), h_c2m_col(n_px), h_flare_col(n_px);
    CUDA_CHECK(cudaMemcpy(h_c4m_col.data(),    d_c4m,    n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4nl_col.data(),   d_c4nl,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4d1_col.data(),   d_c4d1,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4d2_col.data(),   d_c4d2,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4unc_col.data(),  d_c4unc,  n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4sens_col.data(), d_c4sens, n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c2m_col.data(),    d_c2m,    n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_flare_col.data(),  d_flare,  n_px * sizeof(float), cudaMemcpyDeviceToHost));

    // Transpose back to standard row-major [y * W + x]
    std::vector<float> h_c4m(n_px), h_c4i(n_px), h_c4d1(n_px), h_c4d2(n_px), h_c4unc(n_px), h_c4sens(n_px);
    std::vector<float> h_c2i(n_px), h_clut(n_px, 0.0f), h_rms(n_px, 1.5f), h_flare(n_px);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t p  = (size_t)y * W + x;
            size_t pc = (size_t)x * H + y;
            h_c4m[p]    = h_c4m_col[pc];
            h_c4i[p]    = h_c4nl_col[pc];
            h_c4d1[p]   = h_c4d1_col[pc];
            h_c4d2[p]   = h_c4d2_col[pc];
            h_c4unc[p]  = h_c4unc_col[pc];
            h_c4sens[p] = h_c4sens_col[pc];
            h_c2i[p]    = h_c2m_col[pc];
            h_flare[p]  = h_flare_col[pc];
            h_clut[p]   = h_flare_col[pc];
            h_rms[p]    = h_good_col[pc] ? 1.5f : 99.9f;
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    printf("[GPU-DONE] %zu px (212x212 Cov+Eigh+DiffMF+Uncert+IMAP, alpha=%.1e) | Stage-1 = %.1f ms | Stage-2 = %.1f ms | Total GPU = %.3f s (%.0f px/s!) | Wall = %.2f s\n",
           n_px, alpha_shrink, ms_s1, ms_s2, ms_tot * 1e-3, (double)n_px / std::max(ms_tot * 1e-3, 1e-6), wall_s);

    // Background statistics
    std::vector<float> bg_vals, unc_vals;
    bg_vals.reserve(n_px / 4); unc_vals.reserve(n_px / 4);
    int n_valid = 0;
    for (size_t p = 0; p < n_px; ++p) {
        if (h_rms[p] < 10.0f) {
            n_valid++;
            if ((p & 3) == 0) { bg_vals.push_back(h_c4i[p]); unc_vals.push_back(h_c4unc[p]); }
        }
    }
    float bg_med = 0.0f, bg_mad = 200.0f, med_unc = 0.0f;
    if (bg_vals.size() > 100) {
        std::nth_element(bg_vals.begin(), bg_vals.begin() + bg_vals.size() / 2, bg_vals.end());
        bg_med = bg_vals[bg_vals.size() / 2];
        for (float& v : bg_vals) v = fabsf(v - bg_med);
        std::nth_element(bg_vals.begin(), bg_vals.begin() + bg_vals.size() / 2, bg_vals.end());
        bg_mad = std::max(40.0f, 1.4826f * bg_vals[bg_vals.size() / 2]);
        std::nth_element(unc_vals.begin(), unc_vals.begin() + unc_vals.size() / 2, unc_vals.end());
        med_unc = unc_vals[unc_vals.size() / 2];
    }
    float thr_ppm = std::max(300.0f, 3.5f * bg_mad);
    printf("[V3-STATS] Valid=%d | bg_med=%+.1f ppm*m, sigma_MAD=%.1f ppm*m, med_UNCERT=%.1f ppm*m | plume_thr=%.0f ppm*m\n",
           n_valid, bg_med, bg_mad, med_unc, thr_ppm);

    // Native 60m SWIR flares
    struct SwirFlare { double lat, lon; float idx; };
    std::vector<SwirFlare> swir_flares;
    for (size_t p = 0; p < n_px; ++p) if (h_flare[p] > 0.65f && h_wc[p] != 80) swir_flares.push_back({ h_lat[p], h_lon[p], h_flare[p] });
    std::sort(swir_flares.begin(), swir_flares.end(), [](const SwirFlare& a, const SwirFlare& b) { return a.idx > b.idx; });
    printf("[SWIR-FLARES] Detected %zu native 60m SWIR hot flare pixels\n", swir_flares.size());

    // Connected-component plume detection
    std::vector<uint8_t> vis(n_px, 0);
    struct PlumeInfo { int n_px; double lat_c, lon_c, lat_orig, lon_orig, ime_kg, q_kghr, q_sig_kghr, pk_imap, pk_mf, mean_co2, wind_align; bool flare_near; float stf_prob; };
    std::vector<PlumeInfo> plumes;
    double pt_scale = ((double)ps_hpa / 1013.25) * (296.0 / std::max(220.0, (double)temp_k));
    double kg_per_ppmm_px = 2.4793e15 * pt_scale * (16.043e-3 / 6.02214076e23) * 1e4 * 3600.0;
    double u_eff = 0.33 * wind_u10 + 0.45;
    double wx_e = (wind_to_deg >= 0.0f) ? sin(wind_to_deg * M_PI / 180.0) : 0.0;
    double wy_n = (wind_to_deg >= 0.0f) ? cos(wind_to_deg * M_PI / 180.0) : 0.0;

    for (int y = 1; y < H - 1; ++y) {
        for (int x = 1; x < W - 1; ++x) {
            size_t p0 = (size_t)y * W + x;
            if (vis[p0] || h_rms[p0] > 10.0f || h_wc[p0] == 50 || h_c4i[p0] < thr_ppm) continue;
            std::queue<int> q; std::vector<int> members;
            q.push((int)p0); vis[p0] = 1;
            int cnt = 0; double sla = 0, slo = 0, sw = 0, ime = 0, pk_i = 0, pk_m = 0, sco2 = 0;
            while (!q.empty()) {
                int cur = q.front(); q.pop(); members.push_back(cur);
                int cy = cur / W, cx = cur % W;
                float val = h_c4i[cur]; cnt++;
                sla += h_lat[cur] * val; slo += h_lon[cur] * val; sw += val;
                ime += val * kg_per_ppmm_px;
                if (val > pk_i) pk_i = val;
                if (h_c4m[cur] > pk_m) pk_m = h_c4m[cur];
                sco2 += h_c2i[cur];
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        int ny = cy + dy, nx = cx + dx;
                        if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
                        size_t np = (size_t)ny * W + nx;
                        if (!vis[np] && h_rms[np] < 10.0f && h_wc[np] != 50 && h_c4i[np] >= 0.7f * thr_ppm) { vis[np] = 1; q.push((int)np); }
                    }
            }
            if (cnt >= 12 && pk_i >= 550.0) {
                double lc = sla / sw, loc = slo / sw, l_orig = lc, lo_orig = loc, align = 1.0;
                double cosl = cos(lc * M_PI / 180.0);
                if (wind_to_deg >= 0.0f) {
                    double sxx = 0, syy = 0, sxy = 0;
                    std::vector<std::pair<double, int>> proj; proj.reserve(members.size());
                    for (int m_id : members) {
                        double dx_m = (h_lon[m_id] - loc) * cosl * 111320.0;
                        double dy_m = (h_lat[m_id] - lc) * 111320.0;
                        double wt = h_c4i[m_id];
                        sxx += wt * dx_m * dx_m; syy += wt * dy_m * dy_m; sxy += wt * dx_m * dy_m;
                        proj.push_back({ dx_m * wx_e + dy_m * wy_n, m_id });
                    }
                    std::sort(proj.begin(), proj.end());
                    int n_head = std::max(3, std::min(12, (int)(proj.size() / 12)));
                    double hla = 0, hlo = 0, hw = 0;
                    for (int k = 0; k < n_head; ++k) { int m_id = proj[k].second; double wt = std::max(1.0, (double)h_c4i[m_id]); hla += h_lat[m_id] * wt; hlo += h_lon[m_id] * wt; hw += wt; }
                    if (hw > 0) { l_orig = hla / hw; lo_orig = hlo / hw; }
                    double tr = sxx + syy, diff = sxx - syy, rad = sqrt(diff * diff + 4.0 * sxy * sxy);
                    if (0.5 * (tr + rad) / std::max(1.0, 0.5 * (tr - rad)) > 1.8) {
                        double ang = 0.5 * atan2(2.0 * sxy, diff);
                        align = fabs(cos(ang) * wx_e + sin(ang) * wy_n);
                    }
                }
                double L_m = sqrt((double)cnt * 3600.0);
                double q_kghr = (u_eff * ime / std::max(L_m, 60.0)) * 3600.0;
                double rel_w = (wind_u10 < 2.0f) ? 0.45 : 0.30;
                double rel_r = (bg_mad * sqrt((double)cnt)) / std::max(sw, 1.0);
                double q_sig = q_kghr * sqrt(rel_w * rel_w + rel_r * rel_r);
                bool fn = false;
                for (const auto& sf : swir_flares) if (hypot((sf.lat - l_orig) * 111320.0, (sf.lon - lo_orig) * cosl * 111320.0) < 600.0) { fn = true; break; }
                float p_stf = -1.0f;
                if (has_stf_mask) {
                    double sp = 0.0;
                    for (int m_id : members) { float v = stf_prob[m_id]; if (v >= 0.0f) sp += v; }
                    p_stf = (float)(sp / std::max(1, cnt));
                }
                plumes.push_back({cnt, lc, loc, l_orig, lo_orig, ime, q_kghr, q_sig, pk_i, pk_m, sco2 / cnt, align, fn, p_stf});
            }
        }
    }
    std::sort(plumes.begin(), plumes.end(), [](const PlumeInfo& a, const PlumeInfo& b) { return a.ime_kg > b.ime_kg; });
    printf("[PLUMES] Detected %zu surface-screened CH4 plumes (212-band exact full-spectrum!):\n", plumes.size());
    for (size_t i = 0; i < std::min<size_t>(plumes.size(), 10); ++i) {
        const auto& pl = plumes[i];
        char qc_buf[48] = "";
        if (pl.stf_prob >= 0.0f) {
            if (pl.stf_prob > 0.51f) snprintf(qc_buf, sizeof(qc_buf), " [THIN-CLOUD p=%.2f]", pl.stf_prob);
            else                     snprintf(qc_buf, sizeof(qc_buf), " [CLEAR p=%.2f]", pl.stf_prob);
        }
        printf("  #%zu: orig=(%.4fN, %.4fE) | %4d px (%.2f km^2) | peak NL=%.0f vs MF=%.0f | align=%.2f | Q=%.0f +/- %.0f kg/hr (%.2f t/hr)%s%s\n",
               i + 1, pl.lat_orig, pl.lon_orig, pl.n_px, pl.n_px * 3600.0 / 1e6,
               pl.pk_imap, pl.pk_mf, pl.wind_align, pl.q_kghr, pl.q_sig_kghr, pl.q_kghr / 1000.0,
               pl.flare_near ? " [60m-SWIR-FLARE!]" : "", qc_buf);
    }

    if (!plumes_json_path.empty()) {
        FILE* fj = fopen(plumes_json_path.c_str(), "w");
        if (fj) {
            fprintf(fj, "{\n  \"sensor\": \"EMIT_60m_V3_212band\",\n  \"utc\": \"%04d-%02d-%02dT%02d:%02d:%02dZ\",\n", Y, Mo, Da, hr, mn, sc);
            fprintf(fj, "  \"pwv_cm\": %.2f,\n", pwv_scene);
            fprintf(fj, "  \"era5\": {\"wind_u10_ms\": %.3f, \"u_eff_ms\": %.3f, \"wind_to_deg\": %.1f, \"ps_hpa\": %.2f, \"temp_k\": %.2f, \"low_wind\": %s},\n",
                    wind_u10, u_eff, wind_to_deg, ps_hpa, temp_k, (wind_u10 < 2.0f ? "true" : "false"));
            fprintf(fj, "  \"plumes\": [\n");
            size_t ne = std::min<size_t>(plumes.size(), 15);
            for (size_t i = 0; i < ne; ++i) {
                const auto& pl = plumes[i];
                fprintf(fj, "    {\"rank\": %zu, \"lat_orig\": %.5f, \"lon_orig\": %.5f, \"n_px\": %d, \"peak_imap_ppmm\": %.1f, \"peak_mf_ppmm\": %.1f, \"wind_align\": %.3f, \"q_kghr\": %.1f, \"q_sigma_kghr\": %.1f, \"swir_flare_60m\": %s, \"spectf_cloud_prob\": %.3f}%s\n",
                        i + 1, pl.lat_orig, pl.lon_orig, pl.n_px, pl.pk_imap, pl.pk_mf, pl.wind_align, pl.q_kghr, pl.q_sig_kghr, pl.flare_near ? "true" : "false", pl.stf_prob, (i + 1 < ne ? "," : ""));
            }
            fprintf(fj, "  ]\n}\n");
            fclose(fj);
        }
    }

    // Optional RFC-7946 Standard GeoJSON Export (drag-and-drop into QGIS / geopandas!)
    if (!plumes_geojson_path.empty()) {
        FILE* fg = fopen(plumes_geojson_path.c_str(), "w");
        if (fg) {
            fprintf(fg, "{\n  \"type\": \"FeatureCollection\",\n  \"name\": \"emit_v3_gpu_ch4_plumes\",\n  \"features\": [\n");
            size_t ne = std::min<size_t>(plumes.size(), 50);
            for (size_t i = 0; i < ne; ++i) {
                const auto& pl = plumes[i];
                const char* qc = (pl.stf_prob < 0.0f) ? "UNSCREENED" : (pl.stf_prob > 0.51f ? "THIN_CLOUD_SWIR" : "CLEAR");
                fprintf(fg, "    {\"type\": \"Feature\", \"geometry\": {\"type\": \"Point\", \"coordinates\": [%.6f, %.6f]}, \"properties\": {\"rank\": %zu, \"utc\": \"%04d-%02d-%02dT%02d:%02d:%02dZ\", \"pwv_cm\": %.2f, \"n_px\": %d, \"area_km2\": %.4f, \"peak_imap_ppmm\": %.1f, \"peak_mf_ppmm\": %.1f, \"wind_align\": %.3f, \"q_kghr\": %.1f, \"q_sigma_kghr\": %.1f, \"swir_flare_60m\": %s, \"spectf_cloud_prob\": %.3f, \"qc_status\": \"%s\"}}%s\n",
                        pl.lon_orig, pl.lat_orig, i + 1, Y, Mo, Da, hr, mn, sc, pwv_scene,
                        pl.n_px, pl.n_px * 3600.0 / 1e6, pl.pk_imap, pl.pk_mf, pl.wind_align,
                        pl.q_kghr, pl.q_sig_kghr, pl.flare_near ? "true" : "false", pl.stf_prob, qc,
                        (i + 1 < ne ? "," : ""));
            }
            fprintf(fg, "  ]\n}\n");
            fclose(fg);
            printf("[GEOJSON] Wrote RFC-7946 QGIS-ready GeoJSON (%zu plumes): %s\n", ne, plumes_geojson_path.c_str());
        }
    }

    // Write .plumeout v3 (backwards-compatible + D1, D2, UNCERT, SENS!)
    FILE* fo = fopen(out_path.c_str(), "wb");
    if (fo) {
        uint32_t hdr[8] = { PLUME_MAGIC, 3u, (uint32_t)H, (uint32_t)W, 0u, 0u, 0u, 0u };
        float meta[4] = { ms_s1, ms_s2, (float)wall_s, bg_mad };
        fwrite(hdr, 4, 8, fo); fwrite(meta, 4, 4, fo);
        fwrite(h_lat.data(),    4, n_px, fo); fwrite(h_lon.data(),    4, n_px, fo);
        fwrite(h_c4m.data(),    4, n_px, fo); fwrite(h_c4i.data(),    4, n_px, fo);
        fwrite(h_c2i.data(),    4, n_px, fo); fwrite(h_clut.data(),   4, n_px, fo);
        fwrite(h_rms.data(),    4, n_px, fo); fwrite(h_wc.data(),     1, n_px, fo);
        fwrite(h_c4d1.data(),   4, n_px, fo); fwrite(h_c4d2.data(),   4, n_px, fo);
        fwrite(h_c4unc.data(),  4, n_px, fo); fwrite(h_c4sens.data(), 4, n_px, fo);
        fclose(fo);
        printf("[OUT] Wrote %s (v3, %dx%d, %.2f MB)\n", out_path.c_str(), H, W, (48 + n_px * 45.0) / 1e6);
    }

    // Upgrade #6: Native North-Up GLT Orthorectified GeoTIFF Export (exact NASA apply_glt.py grid!)
    if (has_glt) {
        size_t ng = (size_t)glt_H * glt_W;
        std::vector<float> ortho(ng);
        auto export_layer = [&](const std::string& suffix, const std::vector<float>& src) {
            std::fill(ortho.begin(), ortho.end(), -9999.0f);
            for (size_t k = 0; k < ng; ++k) {
                int gx = glt_x[k], gy = glt_y[k];
                if (gx > 0 && gy > 0 && gx <= W && gy <= H) {
                    size_t p = (size_t)(gy - 1) * W + (gx - 1);
                    if (h_rms[p] < 10.0f) ortho[k] = src[p];
                }
            }
            std::string fn = geotiff_prefix + suffix;
            write_geotiff_f32(fn, ortho.data(), glt_H, glt_W, gt);
        };
        export_layer("_ch4enh.tif",    h_c4m);
        export_layer("_ch4imap.tif",   h_c4i);
        export_layer("_ch4d1.tif",     h_c4d1);
        export_layer("_ch4d2.tif",     h_c4d2);
        export_layer("_ch4uncert.tif", h_c4unc);
        export_layer("_ch4sens.tif",   h_c4sens);
        printf("[GEOTIFF] Exported 6 exact North-Up EPSG:4326 GeoTIFFs (%dx%d): %s_{ch4enh,ch4imap,ch4d1,ch4d2,ch4uncert,ch4sens}.tif\n",
               glt_H, glt_W, geotiff_prefix.c_str());
    }

    cudaFree(d_rad); cudaFree(d_amf); cudaFree(d_good); cudaFree(d_mu); cudaFree(d_cnt); cudaFree(d_xlo); cudaFree(d_xhi);
    cudaFree(d_w4); cudaFree(d_d4); cudaFree(d_wd1); cudaFree(d_dd1); cudaFree(d_wd2); cudaFree(d_dd2); cudaFree(d_w2); cudaFree(d_d2);
    cudaFree(d_cov_batch); cudaFree(d_c4m0); cudaFree(d_c4m); cudaFree(d_c4nl); cudaFree(d_c4d1); cudaFree(d_c4d2);
    cudaFree(d_c4unc); cudaFree(d_c4sens); cudaFree(d_c2m); cudaFree(d_flare);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    return 0;
}
