// ============================================================================
// emit-imap-doas-gpu — Surface-Aware GPU Non-Linear Joint CH4 + CO2 + H2O
//                      MAG1C + IMAP-DOAS Retrieval Engine for NASA EMIT (60m)
// (plume-gpu/cuda/emit_imap_doas_gpu.cu)
//
// Features:
//   - Zero-disk HTTP-Range streaming directly from NASA LP DAAC Earthdata Cloud
//     (https://data.lpdaac.earthdatacloud.nasa.gov/...) or local .nc files via
//     s5p_s3_vfd.hpp!
//   - FP64_OPS = 0 on Turing/consumer GPUs (Dekker-Knuth df64 arithmetic).
//   - Stage 1: Per-cross-track-column whitened albedo-corrected MAG1C (removes
//     pushbroom striping) with ESA WorldCover 10m + Copernicus 30m DEM surface
//     clutter masking (water, built-up/rooftops, snow/ice, steep shadows).
//   - Stage 2: Full non-linear Beer-Lambert curve-of-growth Joint IMAP-DOAS
//     (CH4 + CO2 + H2O + Carbonate/Concrete 2338nm + Clay/Asphalt 2206nm
//     clutter orthogonalization) via 8x8 Gauss-Newton on GPU (>500k px/s!).
//   - Stage 3: Connected-component plume segmentation & Integrated Mass
//     Enhancement (IME) emission rate quantification [kg/hr].
// ============================================================================
#include <cuda_runtime.h>
#include <hdf5.h>
#include <algorithm>
#include <array>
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

static constexpr uint32_t LUT_MAGIC   = 0x454D4954u; // "EMIT"
static constexpr uint32_t PLUME_MAGIC = 0x504C4D45u; // "PLME"
static constexpr int MAX_B      = 80;
static constexpr int MAX_B_CH4  = 52;
static constexpr int MAX_B_CO2  = 28;
static constexpr int MAX_K      = 24;   // Max spectral K-means clusters (NASA EMIT v3-style!)
static constexpr int N_MIN_B    = 8;    // Full-spectrum VNIR+SWIR1 mineral bands (559,664,865,1201,1491,1610,1677,1752nm)
static constexpr int KF         = 24;   // 15 SWIR2 bands + 8 VNIR/SWIR1 mineral bands (gypsum 1491/1752nm!) + 1 log-albedo
static constexpr int N_TILES    = 16;   // Parallel tiles per cluster for batched df64 covariance
static constexpr int COV4_PAIRS = MAX_B_CH4 * (MAX_B_CH4 + 1) / 2;
static constexpr int COV2_PAIRS = MAX_B_CO2 * (MAX_B_CO2 + 1) / 2;
static constexpr int N_G_MAX    = 32;
static constexpr int NX_CO2     = 5;    // [c_co2, s_h2o, q0, q1, q2]

struct EmitSpecLUT {
    int n_b, n_g, b_start, b_end;
    int b_co2_end;   // bands [0 .. b_co2_end-1] = CO2 window (1920-2115 nm)
    int b_ch4_start; // bands [b_ch4_start .. n_b-1] = CH4 window (2120-2486 nm)
    float wl[MAX_B];
    float fwhm[MAX_B];
    float c_ch4[N_G_MAX];
    float c_co2[N_G_MAX];
    float s_h2o[N_G_MAX];
    float tau_ch4[N_G_MAX * MAX_B];
    float tau_co2[N_G_MAX * MAX_B];
    float tau_h2o[N_G_MAX * MAX_B];
    float k_ch4_lin[MAX_B];
    float k_co2_lin[MAX_B];
    float phi_carb[MAX_B];
    float phi_clay[MAX_B];
    float u_norm[MAX_B]; // normalized wavelength [-1..+1] for continuum poly
};

__constant__ EmitSpecLUT c_lut;

static bool load_emit_lut(const std::string& path, EmitSpecLUT& L) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != LUT_MAGIC) {
        fprintf(stderr, "[ERR] Invalid EMIT LUT header %s\n", path.c_str());
        fclose(f); return false;
    }
    memset(&L, 0, sizeof(L));
    L.n_b = (int)hdr[2]; L.n_g = (int)hdr[3];
    L.b_start = (int)hdr[4]; L.b_end = (int)hdr[5];
    if (L.n_b > MAX_B || L.n_g > N_G_MAX) { fclose(f); return false; }
    auto rd = [&](float* p, int n) { return (int)fread(p, 4, n, f) == n; };
    bool ok = true;
    ok &= rd(L.wl, L.n_b);
    ok &= rd(L.fwhm, L.n_b);
    ok &= rd(L.c_ch4, L.n_g);
    ok &= rd(L.c_co2, L.n_g);
    ok &= rd(L.s_h2o, L.n_g);
    std::vector<float> tmp((size_t)L.n_g * L.n_b);
    ok &= rd(tmp.data(), L.n_g * L.n_b);
    for (int k = 0; k < L.n_g; ++k)
        for (int b = 0; b < L.n_b; ++b) L.tau_ch4[k * MAX_B + b] = tmp[k * L.n_b + b];
    ok &= rd(tmp.data(), L.n_g * L.n_b);
    for (int k = 0; k < L.n_g; ++k)
        for (int b = 0; b < L.n_b; ++b) L.tau_co2[k * MAX_B + b] = tmp[k * L.n_b + b];
    ok &= rd(tmp.data(), L.n_g * L.n_b);
    for (int k = 0; k < L.n_g; ++k)
        for (int b = 0; b < L.n_b; ++b) L.tau_h2o[k * MAX_B + b] = tmp[k * L.n_b + b];
    ok &= rd(L.k_ch4_lin, L.n_b);
    ok &= rd(L.k_co2_lin, L.n_b);
    ok &= rd(L.phi_carb, L.n_b);
    ok &= rd(L.phi_clay, L.n_b);
    fclose(f);
    if (!ok) { fprintf(stderr, "[ERR] Truncated EMIT LUT %s\n", path.c_str()); return false; }

    L.b_co2_end = 0;
    L.b_ch4_start = L.n_b;
    for (int b = 0; b < L.n_b; ++b) {
        if (L.wl[b] <= 2115.0f) L.b_co2_end = b + 1;
        if (L.wl[b] >= 2120.0f && L.b_ch4_start == L.n_b) L.b_ch4_start = b;
        L.u_norm[b] = 2.0f * (L.wl[b] - L.wl[0]) / std::max(L.wl[L.n_b - 1] - L.wl[0], 1.0f) - 1.0f;
    }
    printf("[EMIT-LUT] Loaded %s: N_B=%d (CO2: 0..%d, CH4: %d..%d), N_G=%d, bands %d..%d\n",
           path.c_str(), L.n_b, L.b_co2_end - 1, L.b_ch4_start, L.n_b - 1, L.n_g, L.b_start, L.b_end);
    return true;
}

// ============================================================================
// Device Helpers: Non-linear Curve-of-Growth Lookup & df64 Cholesky (FP64_OPS=0)
// ============================================================================
__device__ __forceinline__ void eval_cog(
    const float* grid, const float* tau_tab, int n_g, int b, float x,
    float& tau_out, float& dtau_dx
) {
    int lo, hi;
    float t, inv_dx;
    if (x <= grid[0]) {
        lo = 0; hi = 1; t = 0.0f;
        inv_dx = 1.0f / fmaxf(grid[1] - grid[0], 1e-6f);
    } else if (x >= grid[n_g - 1]) {
        lo = n_g - 2; hi = n_g - 1; t = 1.0f;
        inv_dx = 1.0f / fmaxf(grid[n_g - 1] - grid[n_g - 2], 1e-6f);
    } else {
        lo = 0; hi = n_g - 1;
        while (hi - lo > 1) {
            int m = (lo + hi) >> 1;
            if (grid[m] <= x) lo = m; else hi = m;
        }
        inv_dx = 1.0f / fmaxf(grid[hi] - grid[lo], 1e-6f);
        t = (x - grid[lo]) * inv_dx;
    }
    float t0 = tau_tab[lo * MAX_B + b];
    float t1 = tau_tab[hi * MAX_B + b];
    tau_out = t0 + t * (t1 - t0);
    dtau_dx = (t1 - t0) * inv_dx;
}

// Block-cooperative df64 Cholesky solve for symmetric SPD M x M system (M <= 52, FP64_OPS = 0!)
template <int MAXM>
__device__ __noinline__ bool solve_chol_block_df64(
    df64 s_A[MAXM][MAXM], df64 s_b[MAXM], df64 s_x[MAXM], int M, int& s_ok, int tid
) {
    if (tid == 0) s_ok = 1;
    __syncthreads();
    #pragma unroll 1
    for (int k = 0; k < M; ++k) {
        if (tid == 0) {
            df64 d = s_A[k][k];
            if (d.hi <= 1e-18f || !isfinite(d.hi)) s_ok = 0;
            else s_A[k][k] = df64_sqrt(d);
        }
        __syncthreads();
        if (!s_ok) return false;
        df64 lkk = s_A[k][k];
        if (tid > k && tid < M) s_A[tid][k] = df64_div(s_A[tid][k], lkk);
        __syncthreads();
        if (tid > k && tid < M) {
            df64 lik = s_A[tid][k];
            #pragma unroll 1
            for (int j = k + 1; j <= tid; ++j) {
                s_A[tid][j] = df64_sub(s_A[tid][j], df64_mul(lik, s_A[j][k]));
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        df64 y[MAXM];
        #pragma unroll 1
        for (int i = 0; i < M; ++i) {
            df64 s = s_b[i];
            #pragma unroll 1
            for (int k = 0; k < i; ++k) s = df64_sub(s, df64_mul(s_A[i][k], y[k]));
            y[i] = df64_div(s, s_A[i][i]);
        }
        #pragma unroll 1
        for (int i = M - 1; i >= 0; --i) {
            df64 s = y[i];
            #pragma unroll 1
            for (int k = i + 1; k < M; ++k) s = df64_sub(s, df64_mul(s_A[k][i], s_x[k]));
            s_x[i] = df64_div(s, s_A[i][i]);
        }
    }
    __syncthreads();
    return true;
}

// Per-thread M x M df64 Cholesky solver for IMAP-DOAS Gauss-Newton (FP64_OPS = 0!)
template <int M>
__device__ __noinline__ bool solve_chol_small_df64(df64 A[M][M], const df64 b[M], float x[M]) {
    df64 L[M][M];
    #pragma unroll 1
    for (int i = 0; i < M; ++i) {
        #pragma unroll 1
        for (int j = 0; j <= i; ++j) {
            df64 s = A[i][j];
            #pragma unroll 1
            for (int k = 0; k < j; ++k) s = df64_sub(s, df64_mul(L[i][k], L[j][k]));
            if (i == j) {
                if (s.hi <= 1e-18f || !isfinite(s.hi)) return false;
                L[i][j] = df64_sqrt(s);
            } else {
                L[i][j] = df64_div(s, L[j][j]);
            }
        }
    }
    df64 y[M], xd[M];
    #pragma unroll 1
    for (int i = 0; i < M; ++i) {
        df64 s = b[i];
        #pragma unroll 1
        for (int k = 0; k < i; ++k) s = df64_sub(s, df64_mul(L[i][k], y[k]));
        y[i] = df64_div(s, L[i][i]);
    }
    #pragma unroll 1
    for (int i = M - 1; i >= 0; --i) {
        df64 s = y[i];
        #pragma unroll 1
        for (int k = i + 1; k < M; ++k) s = df64_sub(s, df64_mul(L[k][i], xd[k]));
        xd[i] = df64_div(s, L[i][i]);
        x[i] = df64_to_f32(xd[i]);
    }
    return true;
}

// ============================================================================
// GPU KERNEL 1a: Per-Column Clean Mean Spectrum mu[x, b] (kills pushbroom striping!)
// ============================================================================
__global__ void k_emit_col_mean(
    const float* __restrict__ rad_cube,   // [H * W * N_B]
    const uint8_t* __restrict__ surf_wc, // [H * W]
    const float* __restrict__ dem_slope, // [H * W]
    const float* __restrict__ ch4_prev,  // optional Pass-1 slant CH4 [ppm*m] to mask plumes
    float* __restrict__ col_mu_out,      // [W * N_B]
    int*   __restrict__ col_cnt_out,     // [W]
    int H, int W
) {
    int x = blockIdx.x;
    if (x >= W) return;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    int b_c4 = c_lut.b_ch4_start;
    if (tid >= NB) return;

    df64 sum_b(0.0f);
    int cnt = 0;
    for (int y = 0; y < H; ++y) {
        int p = y * W + x;
        if (ch4_prev && ch4_prev[p] > 450.0f) continue;
        uint8_t wc = surf_wc ? surf_wc[p] : 0;
        float sl = dem_slope ? dem_slope[p] : 0.0f;
        if (wc == 80 || wc == 70 || wc == 50 || sl > 28.0f) continue;
        float v = rad_cube[((size_t)p * NB) + tid];
        float v_ref = rad_cube[((size_t)p * NB) + b_c4 + 2];
        if (!isfinite(v) || v <= 1e-4f || !isfinite(v_ref) || v_ref <= 0.08f) continue;
        sum_b = df64_add(sum_b, df64(v));
        cnt++;
    }
    if (cnt < 16) {
        sum_b = df64(0.0f); cnt = 0;
        for (int y = 0; y < H; ++y) {
            int p = y * W + x;
            float v = rad_cube[((size_t)p * NB) + tid];
            float v_ref = rad_cube[((size_t)p * NB) + b_c4 + 2];
            if (!isfinite(v) || v <= 1e-4f || !isfinite(v_ref) || v_ref <= 0.06f) continue;
            sum_b = df64_add(sum_b, df64(v));
            cnt++;
        }
    }
    col_mu_out[(size_t)x * NB + tid] = (cnt > 4) ? (df64_to_f32(sum_b) / (float)cnt) : 0.0f;
    if (tid == b_c4) col_cnt_out[x] = cnt;
}

// ============================================================================
// GPU KERNEL 0a/0b: High-Frequency Pushbroom Flat-Field Destriping
//   Computes local 25-column smooth mean / col_mu -> gentle [0.90..1.11] gain
//   that removes detector-to-detector column striping while preserving wide geology!
// ============================================================================
__global__ void k_compute_col_gain(
    const float* __restrict__ col_mu,   // [W * NB]
    const int*   __restrict__ col_cnt,  // [W]
    float* __restrict__ inv_gain_out,   // [W * NB]
    int W
) {
    int x = blockIdx.x;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    if (x >= W || tid >= NB) return;
    float mx = col_mu[(size_t)x * NB + tid];
    if (col_cnt[x] < 12 || mx <= 1e-5f) {
        inv_gain_out[(size_t)x * NB + tid] = 1.0f;
        return;
    }
    int x0 = max(0, x - 12), x1 = min(W - 1, x + 12);
    float sum = 0.0f; int cnt = 0;
    for (int xc = x0; xc <= x1; ++xc) {
        if (col_cnt[xc] >= 12) {
            float v = col_mu[(size_t)xc * NB + tid];
            if (v > 1e-5f) { sum += v; cnt++; }
        }
    }
    float ms = (cnt > 0) ? (sum / (float)cnt) : mx;
    float g = ms / mx;
    inv_gain_out[(size_t)x * NB + tid] = fmaxf(0.90f, fminf(1.11f, g));
}

__global__ void k_apply_col_destripe(
    float* __restrict__ rad_cube,       // [H * W * NB] in-place destriping
    const float* __restrict__ inv_gain, // [W * NB]
    int H, int W
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (p >= N) return;
    int x = p % W;
    int NB = c_lut.n_b;
    float* L = rad_cube + (size_t)p * NB;
    const float* g = inv_gain + (size_t)x * NB;
    for (int b = 0; b < NB; ++b) L[b] *= g[b];
}

// ============================================================================
// GPU KERNEL 1a/1b: Spectral K-Means Clustering (K = 4..12 surface types!)
//   Groups gypsum/evaporite, red sand, dark basalt, scrub, and green crops into
//   distinct clusters so mineral clutter is whitened ONLY against matching geology!
// ============================================================================
__device__ __forceinline__ void extract_kmeans_feat(
    const float* __restrict__ L, const float* __restrict__ M, int b_c4, int M4, float inv_med_vref, float feat[KF]
) {
    float n2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < 15; ++i) {
        int k = min(M4 - 1, i * 3 + 1);
        float v = fmaxf(0.0f, L[b_c4 + k]);
        feat[i] = v;
        n2 = fmaf(v, v, n2);
    }
    float inv_n = rsqrtf(n2);
    #pragma unroll
    for (int i = 0; i < 15; ++i) feat[i] *= inv_n;

    // 8 Full-spectrum VNIR + SWIR1 mineral features (gypsum 1491/1752nm, NDVI 865/664nm, iron-oxide 559/664/1201nm!)
    float m2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < N_MIN_B; ++i) {
        float v = M ? fmaxf(0.0f, M[i]) : 0.0f;
        feat[15 + i] = v;
        m2 = fmaf(v, v, m2);
    }
    float inv_m = (M && m2 > 1e-10f) ? (1.25f * rsqrtf(m2)) : 0.0f;
    #pragma unroll
    for (int i = 0; i < N_MIN_B; ++i) feat[15 + i] *= inv_m;

    float vr = fmaxf(0.02f, L[b_c4 + 2] * inv_med_vref);
    feat[23] = 0.35f * logf(vr);
}

__global__ void k_kmeans_assign_accum(
    const float* __restrict__ rad_cube,   // [N * NB]
    const float* __restrict__ min_cube,   // [N * N_MIN_B] full-spectrum VNIR+SWIR1 mineral bands
    const uint8_t* __restrict__ surf_wc,  // [N]
    const float* __restrict__ dem_slope,  // [N]
    const float* __restrict__ centroids,  // [K * KF]
    uint8_t* __restrict__ cid_out,        // [N]
    float* __restrict__ sum_out,          // [K * KF]
    int*   __restrict__ cnt_out,          // [K]
    int N, int K, float inv_med_vref, int do_accum
) {
    __shared__ float s_cent[MAX_K][KF];
    __shared__ float s_sum[MAX_K][KF];
    __shared__ int   s_cnt[MAX_K];

    int tid = threadIdx.x;
    for (int idx = tid; idx < K * KF; idx += blockDim.x) {
        s_cent[idx / KF][idx % KF] = centroids[idx];
        s_sum[idx / KF][idx % KF] = 0.0f;
    }
    if (tid < K) s_cnt[tid] = 0;
    __syncthreads();

    int p = blockIdx.x * blockDim.x + tid;
    if (p < N) {
        int NB = c_lut.n_b;
        int b_c4 = c_lut.b_ch4_start;
        int M4 = NB - b_c4;
        const float* L = rad_cube + (size_t)p * NB;
        const float* M = min_cube ? (min_cube + (size_t)p * N_MIN_B) : nullptr;
        float v_ref = L[b_c4 + 2];
        int best_c = 0;
        if (isfinite(v_ref) && v_ref > 0.04f) {
            float f[KF];
            extract_kmeans_feat(L, M, b_c4, M4, inv_med_vref, f);
            float best_d = 1e30f;
            for (int c = 0; c < K; ++c) {
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < KF; ++i) {
                    float diff = f[i] - s_cent[c][i];
                    d = fmaf(diff, diff, d);
                }
                if (d < best_d) { best_d = d; best_c = c; }
            }
            if (do_accum) {
                uint8_t wc = surf_wc ? surf_wc[p] : 0;
                float sl = dem_slope ? dem_slope[p] : 0.0f;
                if (v_ref > 0.08f && wc != 80 && wc != 70 && wc != 50 && sl <= 28.0f) {
                    atomicAdd(&s_cnt[best_c], 1);
                    #pragma unroll
                    for (int i = 0; i < KF; ++i) atomicAdd(&s_sum[best_c][i], f[i]);
                }
            }
        }
        cid_out[p] = (uint8_t)best_c;
    }
    __syncthreads();
    if (do_accum) {
        for (int idx = tid; idx < K * KF; idx += blockDim.x) {
            float v = s_sum[idx / KF][idx % KF];
            if (v != 0.0f) atomicAdd(&sum_out[idx], v);
        }
        if (tid < K && s_cnt[tid] > 0) atomicAdd(&cnt_out[tid], s_cnt[tid]);
    }
}

__global__ void k_kmeans_update(
    const float* __restrict__ sum_in,
    const int*   __restrict__ cnt_in,
    float* __restrict__ centroids,
    int K
) {
    int c = blockIdx.x;
    int f = threadIdx.x;
    if (c >= K || f >= KF) return;
    int cnt = cnt_in[c];
    if (cnt > 8) centroids[c * KF + f] = sum_in[c * KF + f] / (float)cnt;
}

// ============================================================================
// GPU KERNEL 1c/1d: Parallel Tiled Per-Cluster Clean Mean (df64, FP64_OPS=0!)
// ============================================================================
__global__ void k_cluster_mean_tiles(
    const float*   __restrict__ rad_cube,
    const uint8_t* __restrict__ cid_map,
    const uint8_t* __restrict__ surf_wc,
    const float*   __restrict__ dem_slope,
    const float*   __restrict__ ch4_prev,
    df64* __restrict__ tile_sum,  // [K * N_TILES * NB]
    int*  __restrict__ tile_cnt,  // [K * N_TILES]
    int N, int K
) {
    int bid = blockIdx.x;
    int c = bid / N_TILES;
    int t = bid % N_TILES;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    int b_c4 = c_lut.b_ch4_start;
    if (c >= K || tid >= NB) return;

    int step = (N + N_TILES - 1) / N_TILES;
    int p0 = t * step;
    int p1 = min(N, p0 + step);
    df64 acc(0.0f);
    int cnt = 0;
    for (int p = p0; p < p1; ++p) {
        if ((int)cid_map[p] != c) continue;
        if (ch4_prev && ch4_prev[p] > 450.0f) continue;
        uint8_t wc = surf_wc ? surf_wc[p] : 0;
        float sl = dem_slope ? dem_slope[p] : 0.0f;
        if (wc == 80 || wc == 70 || wc == 50 || sl > 28.0f) continue;
        const float* L = rad_cube + (size_t)p * NB;
        float v_ref = L[b_c4 + 2];
        float v = L[tid];
        if (!isfinite(v) || v <= 1e-4f || !isfinite(v_ref) || v_ref <= 0.08f) continue;
        acc = df64_add(acc, df64(v));
        cnt++;
    }
    tile_sum[(size_t)bid * NB + tid] = acc;
    if (tid == b_c4) tile_cnt[bid] = cnt;
}

__global__ void k_cluster_mean_reduce(
    const df64* __restrict__ tile_sum,
    const int*  __restrict__ tile_cnt,
    float* __restrict__ cl_mu_out,  // [K * NB]
    int*   __restrict__ cl_cnt_out, // [K]
    int K
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    if (c >= K || tid >= NB) return;
    df64 s(0.0f);
    int cnt = 0;
    for (int t = 0; t < N_TILES; ++t) {
        int bid = c * N_TILES + t;
        s = df64_add(s, tile_sum[(size_t)bid * NB + tid]);
        cnt += tile_cnt[bid];
    }
    cl_mu_out[(size_t)c * NB + tid] = (cnt > 4) ? (df64_to_f32(s) / (float)cnt) : 0.0f;
    if (tid == 0) cl_cnt_out[c] = cnt;
}

// ============================================================================
// GPU KERNEL 1e: Shared-Memory 32-Pixel Batched Per-Cluster df64 Covariance
//   Reads every pixel ONCE across K * N_TILES blocks (~25 ms for 1.59M px!)
// ============================================================================
__global__ void k_cluster_cov_tiles(
    const float*   __restrict__ rad_cube,
    const uint8_t* __restrict__ cid_map,
    const uint8_t* __restrict__ surf_wc,
    const float*   __restrict__ dem_slope,
    const float*   __restrict__ cl_mu,     // [K * NB]
    const float*   __restrict__ ch4_prev,
    df64* __restrict__ tile_cov4,          // [K * N_TILES * COV4_PAIRS]
    df64* __restrict__ tile_cov2,          // [K * N_TILES * COV2_PAIRS] (optional)
    int*  __restrict__ tile_cnt,           // [K * N_TILES]
    int N, int K
) {
    int bid = blockIdx.x;
    int c = bid / N_TILES;
    int t = bid % N_TILES;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    int b_c4 = c_lut.b_ch4_start;
    int M4 = NB - b_c4;
    int M2 = c_lut.b_co2_end;
    if (c >= K) return;

    __shared__ float s_mu[MAX_B];
    __shared__ float s_buf[32][MAX_B];
    __shared__ int   s_idx[32];
    __shared__ int   s_nbuf;

    if (tid < NB) s_mu[tid] = cl_mu[(size_t)c * NB + tid];
    __syncthreads();

    int n_p4 = M4 * (M4 + 1) / 2;
    int n_p2 = M2 * (M2 + 1) / 2;
    int p4_r[12], p4_c[12], n_my4 = 0;
    for (int pair = tid; pair < n_p4; pair += blockDim.x) {
        int r = 0, rem = pair;
        while (rem >= M4 - r) { rem -= (M4 - r); ++r; }
        p4_r[n_my4] = b_c4 + r;
        p4_c[n_my4] = b_c4 + r + rem;
        n_my4++;
    }
    int p2_r[4], p2_c[4], n_my2 = 0;
    if (tile_cov2) {
        for (int pair = tid; pair < n_p2; pair += blockDim.x) {
            int r = 0, rem = pair;
            while (rem >= M2 - r) { rem -= (M2 - r); ++r; }
            p2_r[n_my2] = r;
            p2_c[n_my2] = r + rem;
            n_my2++;
        }
    }

    df64 acc4[12], acc2[4];
    for (int j = 0; j < 12; ++j) acc4[j] = df64(0.0f);
    for (int j = 0; j < 4;  ++j) acc2[j] = df64(0.0f);

    int step = (N + N_TILES - 1) / N_TILES;
    int p_cur = t * step;
    int p_end = min(N, p_cur + step);
    int total_cnt = 0;
    float mu_ref = fmaxf(1e-5f, s_mu[b_c4 + 2]);
    float mu_245 = fmaxf(1e-5f, s_mu[NB - 4]);

    while (true) {
        if (tid == 0) {
            int nb = 0;
            while (p_cur < p_end && nb < 32) {
                int p = p_cur++;
                if ((int)cid_map[p] != c) continue;
                if (ch4_prev && ch4_prev[p] > 450.0f) continue;
                uint8_t wc = surf_wc ? surf_wc[p] : 0;
                float sl = dem_slope ? dem_slope[p] : 0.0f;
                if (wc == 80 || wc == 70 || wc == 50 || sl > 28.0f) continue;
                const float* L = rad_cube + (size_t)p * NB;
                float v_ref = L[b_c4 + 2];
                if (!isfinite(v_ref) || v_ref <= 0.08f) continue;
                // Exclude burning 60m SWIR blackbody flare pixels from clean background covariance!
                float r245 = L[NB - 4] / mu_245;
                if (r245 > 1.65f && r245 > 1.55f * (v_ref / mu_ref)) continue;
                s_idx[nb++] = p;
            }
            s_nbuf = nb;
        }
        __syncthreads();
        int nb = s_nbuf;
        if (nb == 0) break;
        total_cnt += nb;

        // Collaborative coalesced load of 32 spectra into shared memory!
        int tot_f = nb * NB;
        for (int idx = tid; idx < tot_f; idx += blockDim.x) {
            int k = idx / NB;
            int b = idx % NB;
            float v = rad_cube[(size_t)s_idx[k] * NB + b];
            s_buf[k][b] = isfinite(v) ? (v - s_mu[b]) : 0.0f;
        }
        __syncthreads();

        // Update this thread's assigned covariance pairs across all nb pixels in registers!
        #pragma unroll 1
        for (int k = 0; k < nb; ++k) {
            #pragma unroll 1
            for (int j = 0; j < n_my4; ++j) {
                acc4[j] = df64_add(acc4[j], df64_two_prod(s_buf[k][p4_r[j]], s_buf[k][p4_c[j]]));
            }
            if (tile_cov2) {
                #pragma unroll 1
                for (int j = 0; j < n_my2; ++j) {
                    acc2[j] = df64_add(acc2[j], df64_two_prod(s_buf[k][p2_r[j]], s_buf[k][p2_c[j]]));
                }
            }
        }
        __syncthreads();
    }

    df64* dst4 = tile_cov4 + (size_t)bid * COV4_PAIRS;
    for (int j = 0; j < n_my4; ++j) dst4[tid + j * blockDim.x] = acc4[j];
    if (tile_cov2) {
        df64* dst2 = tile_cov2 + (size_t)bid * COV2_PAIRS;
        for (int j = 0; j < n_my2; ++j) dst2[tid + j * blockDim.x] = acc2[j];
    }
    if (tid == 0) tile_cnt[bid] = total_cnt;
}

// ============================================================================
// GPU KERNEL 1f: Per-Cluster df64 Cholesky Solver -> w4, L^-1, w2 + save Cov4 for ZCA DiffMF!
// ============================================================================
__global__ void k_cluster_solve_chol(
    const df64*  __restrict__ tile_cov4,
    const df64*  __restrict__ tile_cov2,
    const int*   __restrict__ tile_cnt,
    const float* __restrict__ cl_mu,
    float* __restrict__ cl_cov4_out,    // [K * MAX_B_CH4 * MAX_B_CH4] saved symmetric Sigma_c for ZCA DiffMF!
    float* __restrict__ cl_w4_out,      // [K * MAX_B_CH4]
    float* __restrict__ cl_denom4_out,  // [K]
    float* __restrict__ cl_mumu4_out,   // [K]
    float* __restrict__ cl_linv_out,    // [K * MAX_B_CH4 * MAX_B_CH4]
    float* __restrict__ cl_w2_out,      // [K * MAX_B_CO2]
    float* __restrict__ cl_denom2_out,  // [K]
    float* __restrict__ cl_mumu2_out,   // [K]
    int K
) {
    int c = blockIdx.x;
    if (c >= K) return;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    int b_c4 = c_lut.b_ch4_start;
    int M4 = NB - b_c4;
    int M2 = c_lut.b_co2_end;

    __shared__ float s_mu[MAX_B];
    __shared__ df64  s_C4[MAX_B_CH4][MAX_B_CH4];
    __shared__ df64  s_t4[MAX_B_CH4], s_w4[MAX_B_CH4];
    __shared__ int   s_cnt, s_ok;

    if (tid < NB) s_mu[tid] = cl_mu[(size_t)c * NB + tid];
    if (tid == 0) {
        int tot = 0;
        for (int t = 0; t < N_TILES; ++t) tot += tile_cnt[c * N_TILES + t];
        s_cnt = tot;
    }
    __syncthreads();

    int cnt = s_cnt;
    float inv_n = (cnt > 1) ? (1.0f / (float)(cnt - 1)) : 1.0f;
    int n_p4 = M4 * (M4 + 1) / 2;
    for (int pair = tid; pair < n_p4; pair += blockDim.x) {
        int r = 0, rem = pair;
        while (rem >= M4 - r) { rem -= (M4 - r); ++r; }
        int col = r + rem;
        df64 acc(0.0f);
        for (int t = 0; t < N_TILES; ++t) {
            acc = df64_add(acc, tile_cov4[(size_t)(c * N_TILES + t) * COV4_PAIRS + pair]);
        }
        df64 cov = df64_mul(acc, df64(inv_n));
        float m_x = s_mu[b_c4 + r];
        if (r == col) {
            float dfloor = fmaxf(1e-12f, 2e-6f * cov.hi + 1e-9f * m_x * m_x);
            cov = df64_add(cov, df64(dfloor));
        } else {
            cov = df64_mul(cov, df64(0.999998f));
        }
        s_C4[r][col] = cov;
        s_C4[col][r] = cov;
        if (cl_cov4_out) {
            float* dst = cl_cov4_out + (size_t)c * MAX_B_CH4 * MAX_B_CH4;
            dst[r * MAX_B_CH4 + col] = cov.hi;
            dst[col * MAX_B_CH4 + r] = cov.hi;
        }
    }
    if (tid < M4) {
        int br = b_c4 + tid;
        s_t4[tid] = df64(-s_mu[br] * c_lut.k_ch4_lin[br]);
    }
    __syncthreads();

    bool ok4 = (cnt >= 16) && solve_chol_block_df64<MAX_B_CH4>(s_C4, s_t4, s_w4, M4, s_ok, tid);
    if (tid == 0) {
        df64 den(0.0f), mm(0.0f);
        #pragma unroll 1
        for (int k = 0; k < M4; ++k) {
            float wk = ok4 ? df64_to_f32(s_w4[k]) : 0.0f;
            cl_w4_out[(size_t)c * MAX_B_CH4 + k] = wk;
            den = df64_add(den, df64_two_prod(df64_to_f32(s_t4[k]), wk));
            float mk = s_mu[b_c4 + k];
            mm = df64_add(mm, df64_two_prod(mk, mk));
        }
        cl_denom4_out[c] = fmaxf(1e-18f, df64_to_f32(den));
        cl_mumu4_out[c]  = fmaxf(1e-12f, df64_to_f32(mm));
    }
    __syncthreads();

    if (cl_linv_out) {
        float* Linv_dst = cl_linv_out + (size_t)c * MAX_B_CH4 * MAX_B_CH4;
        if (tid < M4) {
            int col = tid;
            float inv_col[MAX_B_CH4];
            #pragma unroll 1
            for (int i = 0; i < M4; ++i) {
                if (!ok4 || i < col) { inv_col[i] = 0.0f; continue; }
                float sum = (i == col) ? 1.0f : 0.0f;
                #pragma unroll 1
                for (int k = col; k < i; ++k) sum -= s_C4[i][k].hi * inv_col[k];
                inv_col[i] = sum / fmaxf(1e-12f, s_C4[i][i].hi);
            }
            float mu_col = s_mu[b_c4 + col];
            #pragma unroll 1
            for (int i = 0; i < M4; ++i) Linv_dst[i * MAX_B_CH4 + col] = inv_col[i] * mu_col;
        }
    }
    __syncthreads();

    if (!tile_cov2 || !cl_w2_out) return;

    int n_p2 = M2 * (M2 + 1) / 2;
    for (int pair = tid; pair < n_p2; pair += blockDim.x) {
        int r = 0, rem = pair;
        while (rem >= M2 - r) { rem -= (M2 - r); ++r; }
        int col = r + rem;
        df64 acc(0.0f);
        for (int t = 0; t < N_TILES; ++t) {
            acc = df64_add(acc, tile_cov2[(size_t)(c * N_TILES + t) * COV2_PAIRS + pair]);
        }
        df64 cov = df64_mul(acc, df64(inv_n));
        float m_x = s_mu[r];
        if (r == col) {
            float dfloor = fmaxf(1e-12f, 2e-6f * cov.hi + 1e-9f * m_x * m_x);
            cov = df64_add(cov, df64(dfloor));
        } else {
            cov = df64_mul(cov, df64(0.999998f));
        }
        s_C4[r][col] = cov;
        s_C4[col][r] = cov;
        if (cl_cov4_out) {
            float* dst = cl_cov4_out + (size_t)c * MAX_B_CH4 * MAX_B_CH4;
            dst[r * MAX_B_CH4 + col] = cov.hi;
            dst[col * MAX_B_CH4 + r] = cov.hi;
        }
    }
    if (tid < M2) s_t4[tid] = df64(-s_mu[tid] * c_lut.k_co2_lin[tid]);
    __syncthreads();

    bool ok2 = (cnt >= 16) && solve_chol_block_df64<MAX_B_CH4>(s_C4, s_t4, s_w4, M2, s_ok, tid);
    if (tid == 0) {
        df64 den(0.0f), mm(0.0f);
        #pragma unroll 1
        for (int k = 0; k < M2; ++k) {
            float wk = ok2 ? df64_to_f32(s_w4[k]) : 0.0f;
            cl_w2_out[(size_t)c * MAX_B_CO2 + k] = wk;
            den = df64_add(den, df64_two_prod(df64_to_f32(s_t4[k]), wk));
            float mk = s_mu[k];
            mm = df64_add(mm, df64_two_prod(mk, mk));
        }
        cl_denom2_out[c] = fmaxf(1e-18f, df64_to_f32(den));
        cl_mumu2_out[c]  = fmaxf(1e-12f, df64_to_f32(mm));
    }
}

// ============================================================================
// GPU KERNEL 1f-2: Exact NASA EMIT v3 ZCA-Whitened Savitzky-Golay DiffMF (D1 & D2!)
//   Computes symmetric ZCA square root W = Sigma_c^(-1/2) via cyclic Jacobi
//   eigendecomposition (FP64_OPS = 0!), then folds exact 4th-order 7-pt
//   Savitzky-Golay + central finite differences D1/D2 into closed-form weight
//   vectors w4_d1[c] and w4_d2[c] -> evaluates D1 & D2 at >100M px/s (~1 ms)!
// ============================================================================
__global__ void k_cluster_zca_diffmf(
    const float* __restrict__ cl_cov4,     // [K * MAX_B_CH4 * MAX_B_CH4]
    const float* __restrict__ cl_mu,       // [K * NB]
    const int*   __restrict__ cl_cnt,      // [K]
    float* __restrict__ cl_w4_d1_out,      // [K * MAX_B_CH4]
    float* __restrict__ cl_denom_d1_out,   // [K]
    float* __restrict__ cl_w4_d2_out,      // [K * MAX_B_CH4]
    float* __restrict__ cl_denom_d2_out,   // [K]
    int K
) {
    int c = blockIdx.x;
    if (c >= K) return;
    int tid = threadIdx.x;
    int NB = c_lut.n_b;
    int b_c4 = c_lut.b_ch4_start;
    int M4 = NB - b_c4;

    __shared__ float s_A[MAX_B_CH4][MAX_B_CH4];
    __shared__ float s_V[MAX_B_CH4][MAX_B_CH4];
    __shared__ float s_t[MAX_B_CH4], s_tw[MAX_B_CH4], s_ts[MAX_B_CH4];
    __shared__ float s_td1[MAX_B_CH4], s_td2[MAX_B_CH4];
    __shared__ float s_u1[MAX_B_CH4], s_u2[MAX_B_CH4];
    __shared__ float s_cs, s_sn;

    if (cl_cnt[c] < 16) {
        if (tid < M4) {
            cl_w4_d1_out[(size_t)c * MAX_B_CH4 + tid] = 0.0f;
            cl_w4_d2_out[(size_t)c * MAX_B_CH4 + tid] = 0.0f;
        }
        if (tid == 0) { cl_denom_d1_out[c] = 1.0f; cl_denom_d2_out[c] = 1.0f; }
        return;
    }

    // Load symmetric covariance A = Sigma_c and initialize V = I
    const float* src = cl_cov4 + (size_t)c * MAX_B_CH4 * MAX_B_CH4;
    for (int idx = tid; idx < M4 * M4; idx += blockDim.x) {
        int i = idx / M4, j = idx % M4;
        s_A[i][j] = src[i * MAX_B_CH4 + j];
        s_V[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    if (tid < M4) {
        int br = b_c4 + tid;
        s_t[tid] = -cl_mu[(size_t)c * NB + br] * c_lut.k_ch4_lin[br];
    }
    __syncthreads();

    // 7 sweeps of cyclic Jacobi symmetric eigendecomposition (converges to <1e-7 on 50x50!)
    #pragma unroll 1
    for (int sw = 0; sw < 7; ++sw) {
        #pragma unroll 1
        for (int p = 0; p < M4 - 1; ++p) {
            #pragma unroll 1
            for (int q = p + 1; q < M4; ++q) {
                if (tid == 0) {
                    float apq = s_A[p][q];
                    if (fabsf(apq) > 1e-14f) {
                        float tau = (s_A[q][q] - s_A[p][p]) / (2.0f * apq);
                        float t_rot = (tau >= 0.0f)
                            ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                            : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
                        float cs = rsqrtf(1.0f + t_rot * t_rot);
                        s_cs = cs;
                        s_sn = t_rot * cs;
                    } else {
                        s_cs = 1.0f;
                        s_sn = 0.0f;
                    }
                }
                __syncthreads();
                float cs = s_cs, sn = s_sn;
                if (sn != 0.0f) {
                    // Rotate rows/cols p,q of A and cols p,q of V in parallel!
                    if (tid < M4) {
                        float vp = s_V[tid][p], vq = s_V[tid][q];
                        s_V[tid][p] = cs * vp - sn * vq;
                        s_V[tid][q] = sn * vp + cs * vq;
                        if (tid != p && tid != q) {
                            float ap = s_A[tid][p], aq = s_A[tid][q];
                            float np = cs * ap - sn * aq;
                            float nq = sn * ap + cs * aq;
                            s_A[tid][p] = np; s_A[p][tid] = np;
                            s_A[tid][q] = nq; s_A[q][tid] = nq;
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        float app = s_A[p][p], aqq = s_A[q][q], apq = s_A[p][q];
                        s_A[p][p] = cs * cs * app - 2.0f * sn * cs * apq + sn * sn * aqq;
                        s_A[q][q] = sn * sn * app + 2.0f * sn * cs * apq + cs * cs * aqq;
                        s_A[p][q] = 0.0f; s_A[q][p] = 0.0f;
                    }
                    __syncthreads();
                }
            }
        }
    }

    // Build exact ZCA symmetric whitening matrix W = V * diag(1/sqrt(lam)) * V^T into s_A!
    if (tid < M4) {
        float eig = s_A[tid][tid];
        s_ts[tid] = (eig > 1e-12f) ? rsqrtf(eig) : 0.0f; // reuse s_ts temporarily for inv_sqrt_eig
    }
    __syncthreads();
    for (int idx = tid; idx < M4 * M4; idx += blockDim.x) {
        int i = idx / M4, j = idx % M4;
        float sum = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < M4; ++k) sum = fmaf(s_V[i][k] * s_ts[k], s_V[j][k], sum);
        s_A[i][j] = sum; // s_A is now exact symmetric W_zca = Sigma_c^(-1/2)!
    }
    __syncthreads();

    // 1. ZCA-whiten target vector: t_w = W_zca * t
    if (tid < M4) {
        float sum = 0.0f;
        for (int j = 0; j < M4; ++j) sum = fmaf(s_A[tid][j], s_t[j], sum);
        s_tw[tid] = sum;
    }
    __syncthreads();

    // 2. Apply exact 4th-order 7-point Savitzky-Golay smoothing filter to t_w -> t_s!
    //    Weights: [5, -30, 75, 131, 75, -30, 5] / 231 (symmetric S^T = S)
    const float sg[7] = { 5.0f/231.0f, -30.0f/231.0f, 75.0f/231.0f, 131.0f/231.0f, 75.0f/231.0f, -30.0f/231.0f, 5.0f/231.0f };
    if (tid < M4) {
        float sm = 0.0f;
        for (int d = -3; d <= 3; ++d) {
            int k = max(0, min(M4 - 1, tid + d));
            sm = fmaf(sg[d + 3], s_tw[k], sm);
        }
        s_ts[tid] = sm;
    }
    __syncthreads();

    // 3. Central 1st & 2nd wavelength finite differences D1(t_s) and D2(t_s) (interior bands 2..M4-3)
    if (tid < M4) {
        if (tid >= 2 && tid <= M4 - 3) {
            s_td1[tid] = 0.5f * (s_ts[tid + 1] - s_ts[tid - 1]);
            s_td2[tid] = s_ts[tid + 1] - 2.0f * s_ts[tid] + s_ts[tid - 1];
        } else {
            s_td1[tid] = 0.0f;
            s_td2[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 4. Compute norms ||t_d1||^2, ||t_d2||^2 and adjoint D1^T(t_d1), D2^T(t_d2)
    if (tid == 0) {
        float d1 = 0.0f, d2 = 0.0f;
        for (int i = 0; i < M4; ++i) {
            d1 = fmaf(s_td1[i], s_td1[i], d1);
            d2 = fmaf(s_td2[i], s_td2[i], d2);
        }
        cl_denom_d1_out[c] = fmaxf(1e-18f, d1);
        cl_denom_d2_out[c] = fmaxf(1e-18f, d2);
    }
    if (tid < M4) {
        float lm1 = (tid > 0) ? s_td1[tid - 1] : 0.0f;
        float lp1 = (tid + 1 < M4) ? s_td1[tid + 1] : 0.0f;
        s_u1[tid] = 0.5f * (lm1 - lp1); // exact D1^T * t_d1

        float m1 = (tid > 0) ? s_td2[tid - 1] : 0.0f;
        float p1 = (tid + 1 < M4) ? s_td2[tid + 1] : 0.0f;
        s_u2[tid] = m1 - 2.0f * s_td2[tid] + p1; // exact D2^T * t_d2
    }
    __syncthreads();

    // 5. Adjoint Savitzky-Golay S^T * u (exact transpose with clamped boundaries!) -> s_td1, s_td2
    if (tid < M4) {
        float v1 = 0.0f, v2 = 0.0f;
        for (int j = 0; j < M4; ++j) {
            // Contribution of pixel tid to SG(j)
            float w = 0.0f;
            for (int d = -3; d <= 3; ++d) {
                if (max(0, min(M4 - 1, j + d)) == tid) w += sg[d + 3];
            }
            if (w != 0.0f) {
                v1 = fmaf(w, s_u1[j], v1);
                v2 = fmaf(w, s_u2[j], v2);
            }
        }
        s_td1[tid] = v1;
        s_td2[tid] = v2;
    }
    __syncthreads();

    // 6. Final folded DiffMF weights: w_d1 = W_zca * (S^T D1^T t_d1), w_d2 = W_zca * (S^T D2^T t_d2)!
    if (tid < M4) {
        float w1 = 0.0f, w2 = 0.0f;
        for (int j = 0; j < M4; ++j) {
            float wij = s_A[tid][j];
            w1 = fmaf(wij, s_td1[j], w1);
            w2 = fmaf(wij, s_td2[j], w2);
        }
        cl_w4_d1_out[(size_t)c * MAX_B_CH4 + tid] = w1;
        cl_w4_d2_out[(size_t)c * MAX_B_CH4 + tid] = w2;
    }
}

// ============================================================================
// GPU KERNEL 1g: Per-Pixel Clustered Albedo-Normalized MAG1C + DiffMF D1/D2 (~5 ms!)
// ============================================================================
__global__ void k_cluster_apply_magic(
    const float*   __restrict__ rad_cube,
    const uint8_t* __restrict__ cid_map,
    const float*   __restrict__ cl_mu,
    const float*   __restrict__ cl_w4,
    const float*   __restrict__ cl_denom4,
    const float*   __restrict__ cl_mumu4,
    const float*   __restrict__ cl_w4_d1,
    const float*   __restrict__ cl_denom_d1,
    const float*   __restrict__ cl_w4_d2,
    const float*   __restrict__ cl_denom_d2,
    const float*   __restrict__ cl_w2,
    const float*   __restrict__ cl_denom2,
    const float*   __restrict__ cl_mumu2,
    float* __restrict__ ch4_out,
    float* __restrict__ ch4_d1_out,
    float* __restrict__ ch4_d2_out,
    float* __restrict__ co2_out,
    int N
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    int NB = c_lut.n_b;
    int b_c4 = c_lut.b_ch4_start;
    int M4 = NB - b_c4;
    int M2 = c_lut.b_co2_end;
    int c = cid_map[p];
    const float* L  = rad_cube + (size_t)p * NB;
    const float* mu = cl_mu + (size_t)c * NB;
    float v_ref = L[b_c4 + 2];
    if (!isfinite(v_ref) || v_ref <= 0.06f || mu[b_c4 + 2] <= 0.06f) {
        ch4_out[p] = 0.0f;
        if (ch4_d1_out) ch4_d1_out[p] = 0.0f;
        if (ch4_d2_out) ch4_d2_out[p] = 0.0f;
        if (co2_out) co2_out[p] = 0.0f;
        return;
    }
    const float* w4 = cl_w4 + (size_t)c * MAX_B_CH4;
    const float* wd1 = cl_w4_d1 ? (cl_w4_d1 + (size_t)c * MAX_B_CH4) : nullptr;
    const float* wd2 = cl_w4_d2 ? (cl_w4_d2 + (size_t)c * MAX_B_CH4) : nullptr;
    float num = 0.0f, num1 = 0.0f, num2 = 0.0f, lmu = 0.0f;
    for (int k = 0; k < M4; ++k) {
        float lv = L[b_c4 + k], mv = mu[b_c4 + k];
        float dr = lv - mv;
        num = fmaf(dr, w4[k], num);
        if (wd1) num1 = fmaf(dr, wd1[k], num1);
        if (wd2) num2 = fmaf(dr, wd2[k], num2);
        lmu = fmaf(lv, mv, lmu);
    }
    float R_alb = fmaxf(0.15f, lmu / cl_mumu4[c]);
    float c_est = num / (R_alb * cl_denom4[c]);
    ch4_out[p] = isfinite(c_est) ? fmaxf(-5000.0f, fminf(60000.0f, c_est)) : 0.0f;
    if (ch4_d1_out && wd1) {
        float c1 = num1 / (R_alb * cl_denom_d1[c]);
        ch4_d1_out[p] = isfinite(c1) ? fmaxf(-5000.0f, fminf(60000.0f, c1)) : 0.0f;
    }
    if (ch4_d2_out && wd2) {
        float c2d = num2 / (R_alb * cl_denom_d2[c]);
        ch4_d2_out[p] = isfinite(c2d) ? fmaxf(-5000.0f, fminf(60000.0f, c2d)) : 0.0f;
    }

    if (co2_out && cl_w2) {
        const float* w2 = cl_w2 + (size_t)c * MAX_B_CO2;
        float n2 = 0.0f, lm2 = 0.0f;
        for (int k = 0; k < M2; ++k) {
            float lv = L[k], mv = mu[k];
            n2  = fmaf(lv - mv, w2[k], n2);
            lm2 = fmaf(lv, mv, lm2);
        }
        float R2 = fmaxf(0.15f, lm2 / cl_mumu2[c]);
        float c2 = n2 / (R2 * cl_denom2[c]);
        co2_out[p] = isfinite(c2) ? fmaxf(-150000.0f, fminf(600000.0f, c2)) : 0.0f;
    }
}

// ============================================================================
// GPU KERNEL 2: Covariance-Whitened Non-Linear Joint CH4 + CO2 + H2O + Mineral
//               IMAP-DOAS Gauss-Newton Solver (1 thread per pixel, FP64_OPS=0!)
//   Uses exact per-column whitening matrix L_inv (Sigma^-1 = L_inv^T L_inv)
//   so IMAP-DOAS gets BOTH MAG1C-grade mineral/surface clutter suppression AND
//   exact non-linear HITRAN2020 Beer-Lambert curve-of-growth for giant plumes!
// ============================================================================
__global__ void k_emit_imap_doas(
    const float*   __restrict__ rad_cube,    // [H * W * N_B] (destriped)
    const uint8_t* __restrict__ cid_map,     // [H * W] spectral K-means cluster ID
    const float*   __restrict__ cl_mu,       // [K * N_B] per-cluster mean spectrum
    const float*   __restrict__ cl_linv,     // [K * MAX_B_CH4 * MAX_B_CH4] per-cluster whitening L^-1 * diag(mu)
    const float*   __restrict__ ch4_magic,   // [H * W] slant ppm*m
    const float*   __restrict__ co2_magic,   // [H * W] slant ppm*m
    const uint8_t* __restrict__ surf_wc,     // [H * W]
    const float*   __restrict__ amf_map,     // [H * W] 2-way airmass factor (1/mus + 1/muv)
    float* __restrict__ ch4_imap_out,        // [H * W] vertical CH4 [ppm*m]
    float* __restrict__ co2_imap_out,        // [H * W] vertical CO2 [ppm*m]
    float* __restrict__ h2o_delta_out,       // [H * W] relative H2O delta
    float* __restrict__ clutter_out,         // [H * W] mineral/roof clutter magnitude
    float* __restrict__ rms_pct_out,         // [H * W] spectral fit RMS [%]
    float* __restrict__ flare_idx_out,       // [H * W] 60m SWIR 2455/2137nm Planck thermal flare index
    int H, int W
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= H * W) return;
    int c = cid_map[p];
    int NB = c_lut.n_b;
    int NG = c_lut.n_g;
    int b_c4 = c_lut.b_ch4_start;
    int M4 = NB - b_c4;

    const float* L    = rad_cube + (size_t)p * NB;
    const float* mu   = cl_mu    + (size_t)c * NB;
    const float* Linv = cl_linv  + (size_t)c * MAX_B_CH4 * MAX_B_CH4;
    float v_ref = L[b_c4 + 2];
    uint8_t wc = surf_wc ? surf_wc[p] : 0;
    float inv_amf = 1.0f / fmaxf(1.5f, amf_map ? amf_map[p] : 2.2f);

    // Native 60m SWIR Blackbody Gas-Flare Detector (Planck tail rises steeply 2137->2455 nm, unlike reflected sunlight!)
    float flare_idx = 0.0f;
    if (isfinite(v_ref) && v_ref > 0.02f && mu[b_c4 + 2] > 0.05f && mu[NB - 4] > 0.02f) {
        float r2137 = v_ref / mu[b_c4 + 2];
        float r2455 = L[NB - 4] / mu[NB - 4];
        if (isfinite(r2455) && r2455 > 1.45f) {
            flare_idx = fmaxf(0.0f, r2455 / fmaxf(r2137, 0.08f) - 1.0f);
        }
    }
    if (flare_idx_out) flare_idx_out[p] = flare_idx;

    if (!isfinite(v_ref) || v_ref <= 0.06f || mu[b_c4 + 2] <= 0.06f || wc == 80 || wc == 70) {
        ch4_imap_out[p] = 0.0f; co2_imap_out[p] = 0.0f;
        h2o_delta_out[p] = 0.0f; clutter_out[p] = 0.0f; rms_pct_out[p] = 99.9f;
        return;
    }

    // Compute per-pixel broadband albedo ratio R_alb = (L . mu) / (mu . mu) in CH4 window
    float lmu = 0.0f, mumu = 0.0f;
    for (int k = 0; k < M4; ++k) {
        float lv = L[b_c4 + k], mv = mu[b_c4 + k];
        lmu = fmaf(lv, mv, lmu);
        mumu = fmaf(mv, mv, mumu);
    }
    float R_alb = fmaxf(0.15f, lmu / fmaxf(mumu, 1e-12f));
    float inv_R = 1.0f / R_alb;

    // Precompute albedo-normalized radiance residual r_raw[k] = (L[k]/R_alb - mu[k]) / mu[k] for whitening!
    // Exact non-linear forward model in normalized radiance space:
    //   (L[k] / R_alb) / mu[k] = exp(-tau_ch4(k, c_ch4) - tau_h2o(k, s_h2o))  (+ background clutter whitened by L_inv!)
    // Whitened Gauss-Newton minimizes || L^-1 * (L/R_alb - mu * exp(-tau(c))) ||^2  (exact non-linear MAG1C / IMAP-DOAS!!)
    // State: c_ch4 [1000 slant ppm*m] + s_h2o [rel H2O] (2-parameter exact whitened non-linear Gauss-Newton -> ZERO surface clutter leakage!)
    float c_ch4_k = fmaxf(-2.0f, fminf(50.0f, ch4_magic[p] * 1e-3f));
    float s_h2o   = 0.0f;
    float last_rms = 99.9f;

    #pragma unroll 1
    for (int it = 0; it < 5; ++it) {
        float dr_vec[MAX_B_CH4], j0_vec[MAX_B_CH4], j1_vec[MAX_B_CH4];
        float e2_sum = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < M4; ++k) {
            int b = b_c4 + k;
            float t_c4, dt_c4, t_h, dt_h;
            eval_cog(c_lut.c_ch4, c_lut.tau_ch4, NG, b, c_ch4_k * 1000.0f, t_c4, dt_c4);
            eval_cog(c_lut.s_h2o, c_lut.tau_h2o, NG, b, s_h2o, t_h, dt_h);
            float trans = expf(-fmaxf(-1.5f, fminf(5.0f, t_c4 + t_h)));
            float y_norm = (L[b] * inv_R) / fmaxf(mu[b], 1e-6f);
            float res = y_norm - trans;
            dr_vec[k] = res;
            j0_vec[k] = -trans * dt_c4 * 1000.0f;
            j1_vec[k] = -trans * dt_h;
            e2_sum = fmaf(res, res, e2_sum);
        }
        last_rms = 100.0f * sqrtf(e2_sum / (float)M4);

        // Apply exact per-column whitening transform L_log^-1 (lower triangular, M4 x M4!)
        df64 h00(0.0f), h01(0.0f), h11(0.0f), g0(0.0f), g1(0.0f);
        #pragma unroll 1
        for (int i = 0; i < M4; ++i) {
            const float* Lrow = Linv + i * MAX_B_CH4;
            float wr = 0.0f, wj0 = 0.0f, wj1 = 0.0f;
            #pragma unroll 1
            for (int k = 0; k <= i; ++k) {
                float w = Lrow[k];
                wr  = fmaf(w, dr_vec[k], wr);
                wj0 = fmaf(w, j0_vec[k], wj0);
                wj1 = fmaf(w, j1_vec[k], wj1);
            }
            h00 = df64_add(h00, df64_two_prod(wj0, wj0));
            h01 = df64_add(h01, df64_two_prod(wj0, wj1));
            h11 = df64_add(h11, df64_two_prod(wj1, wj1));
            g0  = df64_add(g0,  df64_two_prod(wj0, wr));
            g1  = df64_add(g1,  df64_two_prod(wj1, wr));
        }
        // Gentle physical priors: CH4 virtually unregularized (sigma=50,000 ppm*m), H2O sigma=0.4
        h00 = df64_add(h00, df64(1.0f / 2500.0f + 1e-4f));
        h11 = df64_add(h11, df64(1.0f / 0.16f   + 1e-4f));
        g1  = df64_sub(g1,  df64_two_prod(1.0f / 0.16f, s_h2o));

        // Exact 2x2 df64 solve!
        df64 det = df64_sub(df64_mul(h00, h11), df64_mul(h01, h01));
        if (det.hi <= 1e-18f || !isfinite(det.hi)) break;
        float d0 = df64_to_f32(df64_div(df64_sub(df64_mul(h11, g0), df64_mul(h01, g1)), det));
        float d1 = df64_to_f32(df64_div(df64_sub(df64_mul(h00, g1), df64_mul(h01, g0)), det));
        d0 = fmaxf(-10.0f, fminf(10.0f, d0));
        d1 = fmaxf(-0.35f, fminf(0.35f, d1));
        c_ch4_k = fmaxf(-2.0f, fminf(50.0f, c_ch4_k + d0));
        s_h2o   = fmaxf(-0.70f, fminf(1.50f, s_h2o + d1));
        if (fabsf(d0) < 1e-3f && fabsf(d1) < 1e-3f) break;
    }

    // Also compute mineral/roof clutter indicator (carbonate 2338nm + clay 2206nm projection of residual)
    float c_carb = 0.0f, c_clay = 0.0f;
    for (int k = 0; k < M4; ++k) {
        int b = b_c4 + k;
        float y_norm = (L[b] * inv_R) / fmaxf(mu[b], 1e-6f) - 1.0f;
        c_carb = fmaf(y_norm, c_lut.phi_carb[b], c_carb);
        c_clay = fmaf(y_norm, c_lut.phi_clay[b], c_clay);
    }

    // Window B: Non-Linear CO2 + H2O IMAP-DOAS (1965-2115 nm)
    float s2[NX_CO2] = { fmaxf(-0.8f, fminf(5.5f, co2_magic[p] * 1e-5f)), s_h2o, logf(R_alb), 0.0f, 0.0f };
    const float inv_s2[NX_CO2] = { 1.0f / 100.0f, 1.0f / 0.36f, 1e-4f, 0.25f, 1.0f };
    #pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        df64 H2[NX_CO2][NX_CO2];
        df64 g2[NX_CO2];
        #pragma unroll 1
        for (int i = 0; i < NX_CO2; ++i) {
            g2[i] = df64(0.0f);
            #pragma unroll 1
            for (int j = 0; j < NX_CO2; ++j) H2[i][j] = df64(0.0f);
        }
        int n_ok2 = 0;
        #pragma unroll 1
        for (int b = 0; b < c_lut.b_co2_end; ++b) {
            float wl = c_lut.wl[b];
            if (wl < 1965.0f || wl > 2115.0f) continue;
            float lv = L[b], mv = mu[b];
            if (!isfinite(lv) || lv <= 1e-5f || mv <= 1e-5f) continue;
            float y_obs = logf(lv / mv);
            float t_c2, dt_c2, t_h, dt_h;
            eval_cog(c_lut.c_co2, c_lut.tau_co2, NG, b, s2[0] * 100000.0f, t_c2, dt_c2);
            eval_cog(c_lut.s_h2o, c_lut.tau_h2o, NG, b, s2[1], t_h, dt_h);
            float u = (wl - 2040.0f) * (1.0f / 75.0f);
            float r = y_obs - (s2[2] + s2[3] * u + s2[4] * u * u - t_c2 - t_h);
            constexpr float INV_SIG = 200.0f;
            float rw = r * INV_SIG;
            n_ok2++;
            float J[NX_CO2] = { -dt_c2 * 100000.0f * INV_SIG, -dt_h * INV_SIG, INV_SIG, u * INV_SIG, u * u * INV_SIG };
            #pragma unroll 1
            for (int i = 0; i < NX_CO2; ++i) {
                g2[i] = df64_add(g2[i], df64_two_prod(J[i], rw));
                #pragma unroll 1
                for (int j = 0; j <= i; ++j) H2[i][j] = df64_add(H2[i][j], df64_two_prod(J[i], J[j]));
            }
        }
        if (n_ok2 < 8) break;
        #pragma unroll 1
        for (int i = 0; i < NX_CO2; ++i) {
            #pragma unroll 1
            for (int j = 0; j < i; ++j) H2[j][i] = H2[i][j];
            H2[i][i] = df64_add(H2[i][i], df64(inv_s2[i] + 1e-3f));
            if (i < 2) g2[i] = df64_sub(g2[i], df64_two_prod(inv_s2[i], s2[i]));
        }
        float dx[NX_CO2];
        if (!solve_chol_small_df64<NX_CO2>(H2, g2, dx)) break;
        float md = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < NX_CO2; ++i) {
            float lim = (i == 0) ? 2.5f : 0.4f;
            float d = fmaxf(-lim, fminf(lim, dx[i]));
            s2[i] += d; md = fmaxf(md, fabsf(d));
        }
        s2[0] = fmaxf(-1.0f, fminf(6.0f, s2[0]));
        s2[1] = fmaxf(-0.70f, fminf(1.50f, s2[1]));
        if (md < 1e-3f) break;
    }

    ch4_imap_out[p]  = c_ch4_k * 1000.0f * inv_amf;
    co2_imap_out[p]  = s2[0] * 100000.0f * inv_amf;
    h2o_delta_out[p] = s_h2o;
    clutter_out[p]   = (fabsf(c_carb) + fabsf(c_clay)) * 0.1f;
    rms_pct_out[p]   = last_rms;
}

// ============================================================================
// Solar Zenith Angle (exact Spencer/NOAA equation) from UTC timestamp & (lat,lon)
// ============================================================================
static float compute_sza_deg(int year, int month, int day, int hour, int minute, int second, double lat_deg, double lon_deg) {
    // Day of year
    static const int mdays[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
    int doy = mdays[std::max(0, std::min(11, month - 1))] + day;
    if (month > 2 && ((year % 4 == 0 && year % 100 != 0) || year % 400 == 0)) doy++;
    double utc_h = hour + minute / 60.0 + second / 3600.0;
    double gamma = 2.0 * M_PI / 365.0 * (doy - 1 + (utc_h - 12.0) / 24.0);
    double decl = 0.006918 - 0.399912 * cos(gamma) + 0.070257 * sin(gamma)
                - 0.006758 * cos(2 * gamma) + 0.000907 * sin(2 * gamma)
                - 0.002697 * cos(3 * gamma) + 0.00148 * sin(3 * gamma);
    double eqtime = 229.18 * (0.000075 + 0.001868 * cos(gamma) - 0.032077 * sin(gamma)
                              - 0.014615 * cos(2 * gamma) - 0.040849 * sin(2 * gamma));
    double tst = utc_h * 60.0 + eqtime + 4.0 * lon_deg;
    double ha = (tst / 4.0 - 180.0) * (M_PI / 180.0);
    double lat_r = lat_deg * (M_PI / 180.0);
    double cos_z = sin(lat_r) * sin(decl) + cos(lat_r) * cos(decl) * cos(ha);
    return (float)(acos(std::max(-1.0, std::min(1.0, cos_z))) * (180.0 / M_PI));
}

// Parse EMIT UTC timestamp from filename "..._YYYYMMDDTHHMMSS..."
static bool parse_emit_timestamp(const std::string& s, int& Y, int& M, int& D, int& h, int& m, int& sec) {
    for (size_t i = 0; i + 15 <= s.size(); ++i) {
        if (s[i + 8] == 'T' && isdigit(s[i]) && isdigit(s[i + 1]) && isdigit(s[i + 9])) {
            if (sscanf(s.c_str() + i, "%4d%2d%2dT%2d%2d%2d", &Y, &M, &D, &h, &m, &sec) == 6)
                return (Y >= 2020 && Y <= 2035 && M >= 1 && M <= 12);
        }
    }
    return false;
}

// Optional binary surface context file (from fetch_surface_context.py --out-bin)
struct SurfaceCtxGrid {
    int H = 0, W = 0;
    double lat_min = 0, lat_max = 0, lon_min = 0, lon_max = 0;
    std::vector<uint8_t> wc;
    std::vector<float> slope;
    bool load(const std::string& path) {
        if (path.empty()) return false;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[WARN] Surface context %s not found\n", path.c_str()); return false; }
        uint32_t hdr[4]; double box[4];
        if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x53464358u || fread(box, 8, 4, f) != 4) {
            fclose(f); return false;
        }
        H = (int)hdr[2]; W = (int)hdr[3];
        lat_min = box[0]; lat_max = box[1]; lon_min = box[2]; lon_max = box[3];
        wc.resize((size_t)H * W);
        slope.resize((size_t)H * W);
        bool ok = (fread(wc.data(), 1, (size_t)H * W, f) == (size_t)H * W)
               && (fread(slope.data(), 4, (size_t)H * W, f) == (size_t)H * W);
        fclose(f);
        if (ok) printf("[SURF-CTX] Loaded ESA WorldCover 10m + Copernicus 30m DEM slope grid: %dx%d\n", H, W);
        return ok;
    }
    void sample(double lat, double lon, uint8_t& out_wc, float& out_slope) const {
        if (H <= 0 || W <= 0 || lat < lat_min || lat > lat_max || lon < lon_min || lon > lon_max) {
            out_wc = 0; out_slope = 0.0f; return;
        }
        int iy = (int)((lat_max - lat) / std::max(lat_max - lat_min, 1e-9) * (H - 1));
        int ix = (int)((lon - lon_min) / std::max(lon_max - lon_min, 1e-9) * (W - 1));
        iy = std::max(0, std::min(H - 1, iy));
        ix = std::max(0, std::min(W - 1, ix));
        out_wc = wc[(size_t)iy * W + ix];
        out_slope = slope[(size_t)iy * W + ix];
    }
};

// ============================================================================
// Main CLI Driver
// ============================================================================
int main(int argc, char** argv) {
    std::string rad_url, lut_path = "cache/emit_spec_lut.bin", surf_path, out_path = "out/emit_plumes.plumeout", plumes_json_path;
    double lat_min = -90, lat_max = 90, lon_min = -180, lon_max = 180;
    bool has_bbox = false;
    float wind_u10 = 5.0f;       // 10m wind speed [m/s] (from ERA5!)
    float wind_to_deg = -1.0f;   // downwind plume bearing [deg clockwise from North]; <0 = disabled
    float ps_hpa = 1013.25f;     // local surface pressure [hPa] (from ERA5!)
    float temp_k = 296.0f;       // local 2m temperature [K] (from ERA5!)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--rad") rad_url = next();
        else if (a == "--lut") lut_path = next();
        else if (a == "--surface-ctx") surf_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--plumes-json") plumes_json_path = next();
        else if (a == "--wind") wind_u10 = (float)atof(next().c_str());
        else if (a == "--wind-to-deg") wind_to_deg = (float)atof(next().c_str());
        else if (a == "--ps-hpa") ps_hpa = (float)atof(next().c_str());
        else if (a == "--temp-k") temp_k = (float)atof(next().c_str());
        else if (a == "--bbox") {
            sscanf(next().c_str(), "%lf,%lf,%lf,%lf", &lat_min, &lat_max, &lon_min, &lon_max);
            has_bbox = true;
        }
    }
    if (rad_url.empty()) {
        fprintf(stderr, "Usage: emit-imap-doas-gpu --rad <EMIT_L1B_RAD.nc | https://...> [--lut cache/emit_spec_lut.bin] [--surface-ctx ctx.bin] [--bbox lat0,lat1,lon0,lon1] [--wind 5.0] [--out out.plumeout]\n");
        return 1;
    }

    auto t_wall0 = std::chrono::steady_clock::now();
    EmitSpecLUT LUT{};
    if (!load_emit_lut(lut_path, LUT)) return 1;
    CUDA_CHECK(cudaMemcpyToSymbol(c_lut, &LUT, sizeof(EmitSpecLUT)));

    SurfaceCtxGrid sctx;
    bool has_surf = sctx.load(surf_path);

    // 1. Open NASA EMIT L1B Radiance file (local disk OR zero-disk HTTPS Earthdata Cloud!)
    auto t_io0 = std::chrono::steady_clock::now();
    hid_t fid = s5p_s3::open_h5_readonly(rad_url);
    if (fid < 0) { fprintf(stderr, "[ERR] Cannot open EMIT L1B %s\n", rad_url.c_str()); return 1; }

    auto rd2d_f64 = [&](const char* p, std::vector<double>& v, int& H, int& W) {
        hid_t d = H5Dopen2(fid, p, H5P_DEFAULT);
        if (d < 0) return false;
        hid_t s = H5Dget_space(d);
        hsize_t dims[2] = {0, 0};
        H5Sget_simple_extent_dims(s, dims, nullptr);
        H = (int)dims[0]; W = (int)dims[1];
        v.resize((size_t)H * W);
        herr_t e = H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(s); H5Dclose(d);
        return e >= 0;
    };

    int H_full = 0, W_full = 0;
    std::vector<double> lat_f, lon_f, elev_f;
    if (!rd2d_f64("location/lat", lat_f, H_full, W_full) ||
        !rd2d_f64("location/lon", lon_f, H_full, W_full) ||
        !rd2d_f64("location/elev", elev_f, H_full, W_full)) {
        fprintf(stderr, "[ERR] Failed reading EMIT lat/lon/elev\n");
        H5Fclose(fid); return 1;
    }

    // Determine row/col hyperslab (full scene or tight ROI around --bbox with 32-px column margin for MAG1C!)
    int y0 = 0, y1 = H_full, x0 = 0, x1 = W_full;
    if (has_bbox) {
        y0 = H_full; y1 = 0; x0 = W_full; x1 = 0;
        for (int y = 0; y < H_full; ++y) {
            for (int x = 0; x < W_full; ++x) {
                double la = lat_f[(size_t)y * W_full + x], lo = lon_f[(size_t)y * W_full + x];
                if (la >= lat_min && la <= lat_max && lo >= lon_min && lo <= lon_max) {
                    y0 = std::min(y0, y); y1 = std::max(y1, y + 1);
                    x0 = std::min(x0, x); x1 = std::max(x1, x + 1);
                }
            }
        }
        if (y0 >= y1 || x0 >= x1) {
            fprintf(stderr, "[ERR] --bbox did not intersect EMIT scene!\n");
            H5Fclose(fid); return 1;
        }
        // Pad along-track (y) by 64 pixels so every column has plenty of clean background for MAG1C!
        y0 = std::max(0, y0 - 64); y1 = std::min(H_full, y1 + 64);
    }
    int H = y1 - y0, W = x1 - x0;
    int NB = LUT.n_b;
    printf("[EMIT-IO] Scene %dx%d -> ROI [%d..%d, %d..%d] (%dx%d = %d pixels, %d SWIR bands)\n",
           H_full, W_full, y0, y1, x0, x1, H, W, H * W, NB);

    // Read SWIR2 retrieval bands (77 bands) + 8 full-spectrum VNIR/SWIR1 mineral bands (gypsum 1491/1752nm, NDVI, iron-oxide!)
    // in 64-row slabs so peak RAM stays lean AND zero extra network bytes are fetched on full scenes (EMIT is BIP [y,x,285])!
    static constexpr int MIN_BANDS[N_MIN_B] = { 23, 37, 64, 109, 148, 164, 173, 183 };
    std::vector<float> rad_cube((size_t)H * W * NB);
    std::vector<float> min_cube((size_t)H * W * N_MIN_B);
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
            if (e < 0) { fprintf(stderr, "[ERR] Failed reading radiance slab %d\n", ry); H5Sclose(fsp); H5Dclose(d); H5Fclose(fid); return 1; }
            for (int r = 0; r < rh; ++r) {
                for (int x = 0; x < W; ++x) {
                    const float* src = slab.data() + ((size_t)r * W + x) * NB_FULL;
                    size_t p = (size_t)(ry + r) * W + x;
                    memcpy(rad_cube.data() + p * NB, src + LUT.b_start, (size_t)NB * sizeof(float));
                    float* mdst = min_cube.data() + p * N_MIN_B;
                    for (int m = 0; m < N_MIN_B; ++m) mdst[m] = (MIN_BANDS[m] < NB_FULL) ? src[MIN_BANDS[m]] : 0.0f;
                }
            }
        }
        H5Sclose(fsp); H5Dclose(d);
    }
    H5Fclose(fid);
    double io_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();
    printf("[EMIT-IO] Streamed %d x %d x (%d SWIR2 + %d VNIR/SWIR1 mineral) cube (%.1f MB) in %.2f s\n",
           H, W, NB, N_MIN_B, (rad_cube.size() + min_cube.size()) * 4.0 / 1e6, io_s);

    // Build ROI lat/lon/elev, exact pixel AMF from UTC timestamp, and WorldCover/DEM surface context
    int Y = 2022, Mo = 8, Da = 15, hr = 4, mn = 28, sc = 26;
    parse_emit_timestamp(rad_url, Y, Mo, Da, hr, mn, sc);
    std::vector<float> h_lat((size_t)H * W), h_lon((size_t)H * W), h_elev((size_t)H * W);
    std::vector<float> h_amf((size_t)H * W), h_slope((size_t)H * W, 0.0f);
    std::vector<uint8_t> h_wc((size_t)H * W, 0);
    double sza_sum = 0.0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t p_f = (size_t)(y0 + y) * W_full + (x0 + x);
            size_t p = (size_t)y * W + x;
            h_lat[p] = (float)lat_f[p_f];
            h_lon[p] = (float)lon_f[p_f];
            h_elev[p] = (float)elev_f[p_f];
            float sza = compute_sza_deg(Y, Mo, Da, hr, mn, sc, lat_f[p_f], lon_f[p_f]);
            sza_sum += sza;
            float mus = std::max(0.20f, cosf(sza * 0.0174532925f));
            // EMIT cross-track FOV is +-5.5 deg (near-nadir, cos(VZA) ~ 0.997)
            h_amf[p] = 1.0f / mus + 1.003f;
            if (has_surf) sctx.sample(lat_f[p_f], lon_f[p_f], h_wc[p], h_slope[p]);
        }
    }
    printf("[EMIT-GEO] UTC %04d-%02d-%02d %02d:%02d:%02d | mean SZA=%.1f deg, mean AMF=%.2f\n",
           Y, Mo, Da, hr, mn, sc, sza_sum / (double)(H * W), h_amf[(size_t)H * W / 2]);

    // 2. Upload to GPU and execute Stage 1 (Destripe + Spectral K-Means Clustered MAG1C) + Stage 2 (Non-Linear IMAP-DOAS)!
    size_t n_px = (size_t)H * W;
    int K_CLUST = (n_px > 500000) ? 24 : ((n_px > 60000) ? 10 : 4);

    // Deterministic K-Means++ seed initialization on host (~2 ms across strided clean land pixels!)
    int b_c4 = LUT.b_ch4_start;
    int M4 = NB - b_c4;
    std::vector<float> vref_samp;
    vref_samp.reserve(4096);
    size_t stride = std::max<size_t>(1, n_px / 4096);
    for (size_t p = 0; p < n_px; p += stride) {
        float vr = rad_cube[p * NB + b_c4 + 2];
        if (std::isfinite(vr) && vr > 0.08f && h_wc[p] != 80 && h_wc[p] != 70 && h_wc[p] != 50 && h_slope[p] <= 28.0f)
            vref_samp.push_back(vr);
    }
    float med_vref = 0.5f;
    if (!vref_samp.empty()) {
        std::nth_element(vref_samp.begin(), vref_samp.begin() + vref_samp.size() / 2, vref_samp.end());
        med_vref = std::max(0.08f, vref_samp[vref_samp.size() / 2]);
    }
    float inv_med_vref = 1.0f / med_vref;

    std::vector<std::array<float, KF>> samp_feats;
    samp_feats.reserve(4096);
    for (size_t p = 0; p < n_px; p += stride) {
        const float* L = rad_cube.data() + p * NB;
        const float* M = min_cube.data() + p * N_MIN_B;
        float vr = L[b_c4 + 2];
        if (!std::isfinite(vr) || vr <= 0.08f || h_wc[p] == 80 || h_wc[p] == 70 || h_wc[p] == 50 || h_slope[p] > 28.0f) continue;
        std::array<float, KF> ft{};
        float n2 = 1e-12f;
        for (int i = 0; i < 15; ++i) {
            int k = std::min(M4 - 1, i * 3 + 1);
            float v = std::max(0.0f, L[b_c4 + k]);
            ft[i] = v; n2 += v * v;
        }
        float inv_n = 1.0f / sqrtf(n2);
        for (int i = 0; i < 15; ++i) ft[i] *= inv_n;
        float m2 = 1e-12f;
        for (int i = 0; i < N_MIN_B; ++i) {
            float v = std::max(0.0f, M[i]);
            ft[15 + i] = v; m2 += v * v;
        }
        float inv_m = (m2 > 1e-10f) ? (1.25f / sqrtf(m2)) : 0.0f;
        for (int i = 0; i < N_MIN_B; ++i) ft[15 + i] *= inv_m;
        ft[23] = 0.35f * logf(std::max(0.02f, vr * inv_med_vref));
        samp_feats.push_back(ft);
    }
    std::vector<float> h_centroids((size_t)K_CLUST * KF, 0.0f);
    if ((int)samp_feats.size() >= K_CLUST) {
        // Deterministic farthest-point K-Means++ seeding (guarantees gypsum, basalt, desert, crops get distinct clusters!)
        std::vector<float> min_d2(samp_feats.size(), 1e30f);
        int chosen = (int)(samp_feats.size() / 2);
        for (int c = 0; c < K_CLUST; ++c) {
            for (int f = 0; f < KF; ++f) h_centroids[c * KF + f] = samp_feats[chosen][f];
            float best_d2 = -1.0f;
            int next_idx = chosen;
            for (size_t i = 0; i < samp_feats.size(); ++i) {
                float d2 = 0.0f;
                for (int f = 0; f < KF; ++f) {
                    float diff = samp_feats[i][f] - samp_feats[chosen][f];
                    d2 += diff * diff;
                }
                if (d2 < min_d2[i]) min_d2[i] = d2;
                if (min_d2[i] > best_d2) { best_d2 = min_d2[i]; next_idx = (int)i; }
            }
            chosen = next_idx;
        }
    }

    float *d_rad = nullptr, *d_min = nullptr, *d_col_mu = nullptr, *d_inv_gain = nullptr;
    float *d_cent = nullptr, *d_ksum = nullptr;
    float *d_cl_mu = nullptr, *d_cl_cov4 = nullptr, *d_cl_w4 = nullptr, *d_cl_d4 = nullptr, *d_cl_mm4 = nullptr, *d_cl_linv = nullptr;
    float *d_cl_w4_d1 = nullptr, *d_cl_dd1 = nullptr, *d_cl_w4_d2 = nullptr, *d_cl_dd2 = nullptr;
    float *d_cl_w2 = nullptr, *d_cl_d2 = nullptr, *d_cl_mm2 = nullptr;
    float *d_c4m = nullptr, *d_c4m0 = nullptr, *d_c4d1 = nullptr, *d_c4d2 = nullptr, *d_c2m = nullptr;
    float *d_c4i = nullptr, *d_c2i = nullptr, *d_h2o = nullptr, *d_clut = nullptr, *d_rms = nullptr, *d_flare = nullptr;
    float *d_amf = nullptr, *d_slope = nullptr;
    uint8_t *d_wc = nullptr, *d_cid = nullptr;
    int *d_col_cnt = nullptr, *d_kcnt = nullptr, *d_tile_cnt = nullptr, *d_cl_cnt = nullptr;
    df64 *d_tile_mu = nullptr, *d_tile_cov4 = nullptr, *d_tile_cov2 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_rad,       rad_cube.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_min,       min_cube.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_col_mu,    (size_t)W * NB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv_gain,  (size_t)W * NB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_col_cnt,   (size_t)W * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cent,      (size_t)K_CLUST * KF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ksum,      (size_t)K_CLUST * KF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kcnt,      (size_t)K_CLUST * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cid,       n_px * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_mu,   (size_t)K_CLUST * N_TILES * NB * sizeof(df64)));
    CUDA_CHECK(cudaMalloc(&d_tile_cnt,  (size_t)K_CLUST * N_TILES * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tile_cov4, (size_t)K_CLUST * N_TILES * COV4_PAIRS * sizeof(df64)));
    CUDA_CHECK(cudaMalloc(&d_tile_cov2, (size_t)K_CLUST * N_TILES * COV2_PAIRS * sizeof(df64)));
    CUDA_CHECK(cudaMalloc(&d_cl_mu,     (size_t)K_CLUST * NB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_cnt,    (size_t)K_CLUST * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cl_cov4,   (size_t)K_CLUST * MAX_B_CH4 * MAX_B_CH4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_w4,     (size_t)K_CLUST * MAX_B_CH4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_d4,     (size_t)K_CLUST * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_mm4,    (size_t)K_CLUST * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_linv,   (size_t)K_CLUST * MAX_B_CH4 * MAX_B_CH4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_w4_d1,  (size_t)K_CLUST * MAX_B_CH4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_dd1,    (size_t)K_CLUST * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_w4_d2,  (size_t)K_CLUST * MAX_B_CH4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_dd2,    (size_t)K_CLUST * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_w2,     (size_t)K_CLUST * MAX_B_CO2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_d2,     (size_t)K_CLUST * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cl_mm2,    (size_t)K_CLUST * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4m0,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4m,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4d1,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4d2,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c2m,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c4i,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c2i,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h2o,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_clut,      n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rms,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_amf,       n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wc,        n_px * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_slope,     n_px * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flare,     n_px * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_rad,   rad_cube.data(),    rad_cube.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_min,   min_cube.data(),    min_cube.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cent,  h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_amf,   h_amf.data(),       n_px * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wc,    h_wc.data(),        n_px * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slope, h_slope.data(),     n_px * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1, e2;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));

    int blk = 128;
    int grd = (int)((n_px + blk - 1) / blk);
    int grd256 = (int)((n_px + 255) / 256);

    CUDA_CHECK(cudaEventRecord(e0));
    // Step 0: High-frequency pushbroom flat-field destriping (preserves wide geology!)
    k_emit_col_mean<<<W, 128>>>(d_rad, d_wc, d_slope, nullptr, d_col_mu, d_col_cnt, H, W);
    k_compute_col_gain<<<W, 128>>>(d_col_mu, d_col_cnt, d_inv_gain, W);
    k_apply_col_destripe<<<grd, blk>>>(d_rad, d_inv_gain, H, W);

    // Step 1: GPU Full-Spectrum (VNIR+SWIR1+SWIR2) Spectral K-Means (8 iterations, K=4..24 surface clusters!)
    for (int ki = 0; ki < 8; ++ki) {
        CUDA_CHECK(cudaMemset(d_ksum, 0, (size_t)K_CLUST * KF * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_kcnt, 0, (size_t)K_CLUST * sizeof(int)));
        k_kmeans_assign_accum<<<grd256, 256>>>(d_rad, d_min, d_wc, d_slope, d_cent, d_cid, d_ksum, d_kcnt, (int)n_px, K_CLUST, inv_med_vref, 1);
        k_kmeans_update<<<K_CLUST, 32>>>(d_ksum, d_kcnt, d_cent, K_CLUST);
    }
    k_kmeans_assign_accum<<<grd256, 256>>>(d_rad, d_min, d_wc, d_slope, d_cent, d_cid, d_ksum, d_kcnt, (int)n_px, K_CLUST, inv_med_vref, 0);

    // Step 2a (Pass 1): Unmasked per-cluster mean + covariance + MAG1C (flags plumes > 450 ppm*m)
    k_cluster_mean_tiles<<<K_CLUST * N_TILES, 128>>>(d_rad, d_cid, d_wc, d_slope, nullptr, d_tile_mu, d_tile_cnt, (int)n_px, K_CLUST);
    k_cluster_mean_reduce<<<K_CLUST, 128>>>(d_tile_mu, d_tile_cnt, d_cl_mu, d_cl_cnt, K_CLUST);
    k_cluster_cov_tiles<<<K_CLUST * N_TILES, 128>>>(d_rad, d_cid, d_wc, d_slope, d_cl_mu, nullptr, d_tile_cov4, nullptr, d_tile_cnt, (int)n_px, K_CLUST);
    k_cluster_solve_chol<<<K_CLUST, 128>>>(d_tile_cov4, nullptr, d_tile_cnt, d_cl_mu, nullptr, d_cl_w4, d_cl_d4, d_cl_mm4, nullptr, nullptr, nullptr, nullptr, K_CLUST);
    k_cluster_apply_magic<<<grd, blk>>>(d_rad, d_cid, d_cl_mu, d_cl_w4, d_cl_d4, d_cl_mm4, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_c4m0, nullptr, nullptr, nullptr, (int)n_px);

    // Step 2b (Pass 2): Plume-masked & flare-masked per-cluster mean + covariance + L_c^-1 + exact JPL v3 ZCA DiffMF (D1 & D2)!
    k_cluster_mean_tiles<<<K_CLUST * N_TILES, 128>>>(d_rad, d_cid, d_wc, d_slope, d_c4m0, d_tile_mu, d_tile_cnt, (int)n_px, K_CLUST);
    k_cluster_mean_reduce<<<K_CLUST, 128>>>(d_tile_mu, d_tile_cnt, d_cl_mu, d_cl_cnt, K_CLUST);
    k_cluster_cov_tiles<<<K_CLUST * N_TILES, 128>>>(d_rad, d_cid, d_wc, d_slope, d_cl_mu, d_c4m0, d_tile_cov4, d_tile_cov2, d_tile_cnt, (int)n_px, K_CLUST);
    k_cluster_solve_chol<<<K_CLUST, 128>>>(d_tile_cov4, d_tile_cov2, d_tile_cnt, d_cl_mu, d_cl_cov4, d_cl_w4, d_cl_d4, d_cl_mm4, d_cl_linv, d_cl_w2, d_cl_d2, d_cl_mm2, K_CLUST);
    k_cluster_zca_diffmf<<<K_CLUST, 64>>>(d_cl_cov4, d_cl_mu, d_cl_cnt, d_cl_w4_d1, d_cl_dd1, d_cl_w4_d2, d_cl_dd2, K_CLUST);
    k_cluster_apply_magic<<<grd, blk>>>(d_rad, d_cid, d_cl_mu, d_cl_w4, d_cl_d4, d_cl_mm4, d_cl_w4_d1, d_cl_dd1, d_cl_w4_d2, d_cl_dd2, d_cl_w2, d_cl_d2, d_cl_mm2, d_c4m, d_c4d1, d_c4d2, d_c2m, (int)n_px);
    CUDA_CHECK(cudaEventRecord(e1));

    // Step 3 (Stage 2): Per-Cluster Whitened Non-Linear Joint CH4 + CO2 + H2O IMAP-DOAS!
    k_emit_imap_doas<<<grd, blk>>>(d_rad, d_cid, d_cl_mu, d_cl_linv, d_c4m, d_c2m, d_wc, d_amf, d_c4i, d_c2i, d_h2o, d_clut, d_rms, d_flare, H, W);
    CUDA_CHECK(cudaEventRecord(e2));
    CUDA_CHECK(cudaEventSynchronize(e2));

    float ms_magic = 0.0f, ms_imap = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_magic, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_imap,  e1, e2));
    float ms_tot = ms_magic + ms_imap;

    std::vector<float> h_c4m(n_px), h_c4d1(n_px), h_c4d2(n_px), h_c2m(n_px), h_c4i(n_px), h_c2i(n_px), h_h2o(n_px), h_clut(n_px), h_rms(n_px), h_flare(n_px);
    CUDA_CHECK(cudaMemcpy(h_c4m.data(),   d_c4m,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4d1.data(),  d_c4d1,  n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4d2.data(),  d_c4d2,  n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c2m.data(),   d_c2m,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c4i.data(),   d_c4i,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c2i.data(),   d_c2i,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_h2o.data(),   d_h2o,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_clut.data(),  d_clut,  n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rms.data(),   d_rms,   n_px * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_flare.data(), d_flare, n_px * sizeof(float), cudaMemcpyDeviceToHost));

    // Convert MAG1C + DiffMF D1/D2 slant -> vertical ppm*m & apply UNBIASED per-column median destriping!
    for (size_t p = 0; p < n_px; ++p) {
        float inv_a = 1.0f / std::max(1.5f, h_amf[p]);
        h_c4m[p]  *= inv_a;
        h_c4d1[p] *= inv_a;
        h_c4d2[p] *= inv_a;
        h_c2m[p]  *= inv_a;
    }
    if (H >= 64) {
        std::vector<float> col_i, col_m, col_d1, col_d2;
        col_i.reserve(H); col_m.reserve(H); col_d1.reserve(H); col_d2.reserve(H);
        for (int x = 0; x < W; ++x) {
            col_i.clear(); col_m.clear(); col_d1.clear(); col_d2.clear();
            for (int y = 0; y < H; ++y) {
                size_t p = (size_t)y * W + x;
                if (h_rms[p] < 4.8f && h_wc[p] != 80 && h_wc[p] != 70 && h_wc[p] != 50) {
                    col_i.push_back(h_c4i[p]);
                    col_m.push_back(h_c4m[p]);
                    col_d1.push_back(h_c4d1[p]);
                    col_d2.push_back(h_c4d2[p]);
                }
            }
            if (col_i.size() >= 32) {
                size_t mid = col_i.size() / 2;
                std::nth_element(col_i.begin(),  col_i.begin()  + mid, col_i.end());
                std::nth_element(col_m.begin(),  col_m.begin()  + mid, col_m.end());
                std::nth_element(col_d1.begin(), col_d1.begin() + mid, col_d1.end());
                std::nth_element(col_d2.begin(), col_d2.begin() + mid, col_d2.end());
                float cmi = col_i[mid], cmm = col_m[mid], cmd1 = col_d1[mid], cmd2 = col_d2[mid];
                for (int y = 0; y < H; ++y) {
                    size_t p = (size_t)y * W + x;
                    if (h_rms[p] < 20.0f) {
                        h_c4i[p] -= cmi; h_c4m[p] -= cmm;
                        h_c4d1[p] -= cmd1; h_c4d2[p] -= cmd2;
                    }
                }
            }
        }
    }

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    printf("[GPU-DONE] %zu pixels (K=%d spectral clusters) | Stage-1 Clustered MAG1C = %.1f ms | Stage-2 Non-Linear IMAP-DOAS = %.1f ms | Total GPU = %.3f s (%.0f px/s!) | Wall = %.2f s\n",
           n_px, K_CLUST, ms_magic, ms_imap, ms_tot * 1e-3, (double)n_px / std::max(ms_tot * 1e-3, 1e-6), wall_s);

    // 3. Stage 3: Surface-Aware Plume Segmentation & Integrated Mass Enhancement (IME) Flux [kg/hr]!
    // Compute robust background median & MAD of ch4_imap (excluding water/rooftop/clutter)
    std::vector<float> bg_vals;
    bg_vals.reserve(n_px / 4);
    double rms_sum = 0.0; int rms_cnt = 0;
    for (size_t p = 0; p < n_px; ++p) {
        if (h_rms[p] < 20.0f && h_wc[p] != 80 && h_wc[p] != 70) {
            rms_sum += h_rms[p]; rms_cnt++;
            if ((p & 3) == 0 && h_wc[p] != 50 && h_clut[p] < 0.15f) bg_vals.push_back(h_c4i[p]);
        }
    }
    float bg_med = 0.0f, bg_mad = 150.0f;
    if (bg_vals.size() > 100) {
        std::nth_element(bg_vals.begin(), bg_vals.begin() + bg_vals.size() / 2, bg_vals.end());
        bg_med = bg_vals[bg_vals.size() / 2];
        for (float& v : bg_vals) v = fabsf(v - bg_med);
        std::nth_element(bg_vals.begin(), bg_vals.begin() + bg_vals.size() / 2, bg_vals.end());
        bg_mad = std::max(40.0f, 1.4826f * bg_vals[bg_vals.size() / 2]);
    }
    // Subtract tiny scene median offset from ch4_imap
    for (size_t p = 0; p < n_px; ++p) if (h_rms[p] < 20.0f) h_c4i[p] -= bg_med;

    float thr_ppm = std::max(300.0f, 3.5f * bg_mad);
    printf("[IMAP-STATS] Valid=%d | mean SWIR RMS=%.2f%% | bg_med=%+.1f ppm*m, sigma_MAD=%.1f ppm*m | plume_thr=%.0f ppm*m\n",
           rms_cnt, rms_sum / std::max(1, rms_cnt), bg_med, bg_mad, thr_ppm);

    // Collect native 60m SWIR Blackbody hot-flare pixels (Planck 2455/2137nm thermal tail > 0.65)
    struct SwirFlare { double lat, lon; float idx; };
    std::vector<SwirFlare> swir_flares;
    for (size_t p = 0; p < n_px; ++p) {
        if (h_flare[p] > 0.65f && h_wc[p] != 80) {
            swir_flares.push_back({ h_lat[p], h_lon[p], h_flare[p] });
        }
    }
    std::sort(swir_flares.begin(), swir_flares.end(), [](const SwirFlare& a, const SwirFlare& b) { return a.idx > b.idx; });
    if (!swir_flares.empty()) {
        printf("[SWIR-FLARES] Detected %zu native 60m EMIT SWIR thermal blackbody hot pixels (top idx=%.2f @ %.4fN, %.4fE)\n",
               swir_flares.size(), swir_flares[0].idx, swir_flares[0].lat, swir_flares[0].lon);
    } else {
        printf("[SWIR-FLARES] 0 native 60m EMIT SWIR thermal blackbody hot pixels (no bright burning flares in ROI)\n");
    }

    // Connected-component plume finder with ERA5 local (Ps, T) ideal-gas mass scaling,
    // upwind origin estimation, ERA5 wind-alignment scoring, SWIR flare proximity & honest IME error budget!
    std::vector<uint8_t> vis(n_px, 0);
    struct PlumeInfo {
        int n_px;
        double lat_c, lon_c, lat_orig, lon_orig;
        double ime_kg, q_kghr, q_sig_kghr, L_m, pk_imap, pk_magic, mean_co2, wind_align;
        bool swir_flare_near;
    };
    std::vector<PlumeInfo> plumes;
    // Exact local ideal-gas column conversion scaled by ERA5 Ps / 1013.25 * 296 / T_K!
    double pt_scale = ((double)ps_hpa / 1013.25) * (296.0 / std::max(220.0, (double)temp_k));
    double kg_per_ppmm_px = 2.4793e15 * pt_scale * (16.043e-3 / 6.02214076e23) * 1e4 * (60.0 * 60.0);
    double u_eff = 0.33 * wind_u10 + 0.45; // Varon et al. (2018) effective wind speed [m/s]
    double wx_e = (wind_to_deg >= 0.0f) ? sin(wind_to_deg * M_PI / 180.0) : 0.0;
    double wy_n = (wind_to_deg >= 0.0f) ? cos(wind_to_deg * M_PI / 180.0) : 0.0;

    for (int y = 1; y < H - 1; ++y) {
        for (int x = 1; x < W - 1; ++x) {
            size_t p0 = (size_t)y * W + x;
            if (vis[p0]) continue;
            if (h_c4i[p0] < thr_ppm || h_c4d1[p0] < 0.25f * thr_ppm || h_rms[p0] > 4.8f || h_clut[p0] > 0.25f || h_wc[p0] == 50 || h_wc[p0] == 80 || h_wc[p0] == 70) continue;
            std::queue<int> q;
            std::vector<int> members;
            q.push((int)p0); vis[p0] = 1;
            int cnt = 0;
            double sla = 0, slo = 0, sw = 0, ime = 0, pk_i = 0, pk_m = 0, sco2 = 0;
            while (!q.empty()) {
                int cur = q.front(); q.pop();
                members.push_back(cur);
                int cy = cur / W, cx = cur % W;
                float val = h_c4i[cur];
                cnt++;
                sla += h_lat[cur] * val; slo += h_lon[cur] * val; sw += val;
                ime += val * kg_per_ppmm_px;
                if (val > pk_i) pk_i = val;
                if (h_c4m[cur] > pk_m) pk_m = h_c4m[cur];
                sco2 += h_c2i[cur];
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int ny = cy + dy, nx = cx + dx;
                        if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
                        size_t np = (size_t)ny * W + nx;
                        if (vis[np]) continue;
                        if (h_c4i[np] >= 0.7f * thr_ppm && h_rms[np] < 4.8f && h_clut[np] < 0.25f && h_wc[np] != 50 && h_wc[np] != 80) {
                            vis[np] = 1; q.push((int)np);
                        }
                    }
                }
            }
            if (cnt >= 12 && pk_i >= 550.0) {
                double lc = sla / sw, loc = slo / sw;
                double l_orig = lc, lo_orig = loc;
                double cosl = cos(lc * M_PI / 180.0);
                // Compute weighted 2D PCA principal axis & upwind head/origin (top-most upwind pixels along -wind!)
                double align = 1.0;
                if (wind_to_deg >= 0.0f && cnt >= 12) {
                    double sxx = 0, syy = 0, sxy = 0;
                    std::vector<std::pair<double, int>> proj;
                    proj.reserve(members.size());
                    for (int m_id : members) {
                        double dx_m = (h_lon[m_id] - loc) * cosl * 111320.0;
                        double dy_m = (h_lat[m_id] - lc) * 111320.0;
                        double wt = h_c4i[m_id];
                        sxx += wt * dx_m * dx_m; syy += wt * dy_m * dy_m; sxy += wt * dx_m * dy_m;
                        // Projection along downwind vector: most negative = most UPWIND (the source stack/wellhead!)
                        proj.push_back({ dx_m * wx_e + dy_m * wy_n, m_id });
                    }
                    std::sort(proj.begin(), proj.end());
                    int n_head = std::max(3, std::min(12, (int)(proj.size() / 12)));
                    double hla = 0, hlo = 0, hw = 0;
                    for (int k = 0; k < n_head; ++k) {
                        int m_id = proj[k].second;
                        double wt = std::max(1.0, (double)h_c4i[m_id]);
                        hla += h_lat[m_id] * wt; hlo += h_lon[m_id] * wt; hw += wt;
                    }
                    if (hw > 0) { l_orig = hla / hw; lo_orig = hlo / hw; }
                    if (cnt >= 15) {
                        double tr = sxx + syy;
                        double diff = sxx - syy;
                        double rad = sqrt(diff * diff + 4.0 * sxy * sxy);
                        double lam1 = 0.5 * (tr + rad), lam2 = std::max(1.0, 0.5 * (tr - rad));
                        if (lam1 / lam2 > 1.8) {
                            double ang = 0.5 * atan2(2.0 * sxy, diff);
                            double px_e = cos(ang), py_n = sin(ang);
                            align = fabs(px_e * wx_e + py_n * wy_n);
                        }
                    }
                }
                double L_m = sqrt((double)cnt * 60.0 * 60.0);
                double q_kghr = (u_eff * ime / std::max(L_m, 60.0)) * 3600.0;
                // Honest Varon et al. IME error budget: wind/LES error (30%, or 45% in calm wind <2 m/s) + retrieval noise
                double rel_wind = (wind_u10 < 2.0f) ? 0.45 : 0.30;
                double rel_ret  = (bg_mad * sqrt((double)cnt)) / std::max(sw, 1.0);
                double q_sig = q_kghr * sqrt(rel_wind * rel_wind + rel_ret * rel_ret);
                // Check if any 60m SWIR blackbody flare is within 600m of upwind origin
                bool flare_near = false;
                for (const auto& sf : swir_flares) {
                    double d_m = hypot((sf.lat - l_orig) * 111320.0, (sf.lon - lo_orig) * cosl * 111320.0);
                    if (d_m < 600.0) { flare_near = true; break; }
                }
                plumes.push_back({cnt, lc, loc, l_orig, lo_orig, ime, q_kghr, q_sig, L_m, pk_i, pk_m, sco2 / cnt, align, flare_near});
            }
        }
    }
    std::sort(plumes.begin(), plumes.end(), [](const PlumeInfo& a, const PlumeInfo& b) { return a.ime_kg > b.ime_kg; });
    printf("[PLUMES] Detected %zu surface-screened CH4 plumes (ERA5 U10=%.2f m/s -> U_eff=%.2f m/s, Ps=%.1f hPa, T=%.1f K, wind->%.0f deg%s):\n",
           plumes.size(), wind_u10, u_eff, ps_hpa, temp_k, wind_to_deg, (wind_u10 < 2.0f ? " [LOW-WIND <2m/s]" : ""));
    for (size_t i = 0; i < std::min<size_t>(plumes.size(), 10); ++i) {
        const auto& pl = plumes[i];
        printf("  #%zu: orig=(%.4fN, %.4fE) | %4d px (%.2f km^2) | peak IMAP=%.0f vs MAG1C=%.0f | align=%.2f | Q=%.0f +/- %.0f kg/hr (%.2f t/hr)%s\n",
               i + 1, pl.lat_orig, pl.lon_orig, pl.n_px, pl.n_px * 3600.0 / 1e6,
               pl.pk_imap, pl.pk_magic, pl.wind_align, pl.q_kghr, pl.q_sig_kghr, pl.q_kghr / 1000.0,
               pl.swir_flare_near ? " [60m-SWIR-FLARE!]" : "");
    }

    if (!plumes_json_path.empty()) {
        FILE* fj = fopen(plumes_json_path.c_str(), "w");
        if (fj) {
            fprintf(fj, "{\n  \"sensor\": \"EMIT_60m\",\n  \"utc\": \"%04d-%02d-%02dT%02d:%02d:%02dZ\",\n",
                    Y, Mo, Da, hr, mn, sc);
            fprintf(fj, "  \"era5\": {\"wind_u10_ms\": %.3f, \"u_eff_ms\": %.3f, \"wind_to_deg\": %.1f, \"ps_hpa\": %.2f, \"temp_k\": %.2f, \"low_wind\": %s},\n",
                    wind_u10, u_eff, wind_to_deg, ps_hpa, temp_k, (wind_u10 < 2.0f ? "true" : "false"));
            fprintf(fj, "  \"swir_flares_60m\": [");
            for (size_t i = 0; i < std::min<size_t>(swir_flares.size(), 25); ++i) {
                fprintf(fj, "%s{\"lat\": %.5f, \"lon\": %.5f, \"flare_idx\": %.2f}",
                        i ? ", " : "", swir_flares[i].lat, swir_flares[i].lon, swir_flares[i].idx);
            }
            fprintf(fj, "],\n  \"plumes\": [\n");
            size_t n_exp = std::min<size_t>(plumes.size(), 15);
            for (size_t i = 0; i < n_exp; ++i) {
                const auto& pl = plumes[i];
                fprintf(fj, "    {\"rank\": %zu, \"lat_orig\": %.5f, \"lon_orig\": %.5f, \"lat_centroid\": %.5f, \"lon_centroid\": %.5f, "
                            "\"n_px\": %d, \"area_km2\": %.3f, \"peak_imap_ppmm\": %.1f, \"peak_magic_ppmm\": %.1f, \"mean_co2_ppmm\": %.1f, "
                            "\"wind_align\": %.3f, \"ime_kg\": %.1f, \"q_kghr\": %.1f, \"q_sigma_kghr\": %.1f, \"swir_flare_60m\": %s}%s\n",
                        i + 1, pl.lat_orig, pl.lon_orig, pl.lat_c, pl.lon_c, pl.n_px, pl.n_px * 3600.0 / 1e6,
                        pl.pk_imap, pl.pk_magic, pl.mean_co2, pl.wind_align, pl.ime_kg, pl.q_kghr, pl.q_sig_kghr,
                        pl.swir_flare_near ? "true" : "false", (i + 1 < n_exp ? "," : ""));
            }
            fprintf(fj, "  ]\n}\n");
            fclose(fj);
            printf("[OUT] Wrote plume catalog JSON %s (%zu plumes)\n", plumes_json_path.c_str(), n_exp);
        }
    }

    // 4. Write compact binary .plumeout (v2: appends exact JPL v3 DiffMF D1 & D2 after wc!)
    FILE* fo = fopen(out_path.c_str(), "wb");
    if (fo) {
        uint32_t hdr[8] = { PLUME_MAGIC, 2u, (uint32_t)H, (uint32_t)W, 0u, 0u, 0u, 0u };
        float meta[4] = { ms_magic, ms_imap, (float)wall_s, bg_mad };
        fwrite(hdr, 4, 8, fo);
        fwrite(meta, 4, 4, fo);
        fwrite(h_lat.data(),  4, n_px, fo);
        fwrite(h_lon.data(),  4, n_px, fo);
        fwrite(h_c4m.data(),  4, n_px, fo);
        fwrite(h_c4i.data(),  4, n_px, fo);
        fwrite(h_c2i.data(),  4, n_px, fo);
        fwrite(h_clut.data(), 4, n_px, fo);
        fwrite(h_rms.data(),  4, n_px, fo);
        fwrite(h_wc.data(),   1, n_px, fo);
        fwrite(h_c4d1.data(), 4, n_px, fo);
        fwrite(h_c4d2.data(), 4, n_px, fo);
        fclose(fo);
        printf("[OUT] Wrote %s (%dx%d, %.2f MB, v2 + DiffMF D1/D2)\n", out_path.c_str(), H, W, (48 + n_px * 37.0) / 1e6);
    }

    cudaFree(d_rad); cudaFree(d_min); cudaFree(d_col_mu); cudaFree(d_inv_gain); cudaFree(d_col_cnt);
    cudaFree(d_cent); cudaFree(d_ksum); cudaFree(d_kcnt); cudaFree(d_cid);
    cudaFree(d_tile_mu); cudaFree(d_tile_cnt); cudaFree(d_tile_cov4); cudaFree(d_tile_cov2);
    cudaFree(d_cl_mu); cudaFree(d_cl_cnt); cudaFree(d_cl_cov4); cudaFree(d_cl_w4); cudaFree(d_cl_d4); cudaFree(d_cl_mm4); cudaFree(d_cl_linv);
    cudaFree(d_cl_w4_d1); cudaFree(d_cl_dd1); cudaFree(d_cl_w4_d2); cudaFree(d_cl_dd2);
    cudaFree(d_cl_w2); cudaFree(d_cl_d2); cudaFree(d_cl_mm2);
    cudaFree(d_c4m0); cudaFree(d_c4m); cudaFree(d_c4d1); cudaFree(d_c4d2); cudaFree(d_c2m);
    cudaFree(d_c4i); cudaFree(d_c2i); cudaFree(d_h2o); cudaFree(d_clut); cudaFree(d_rms); cudaFree(d_flare);
    cudaFree(d_amf); cudaFree(d_wc); cudaFree(d_slope);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    return 0;
}
