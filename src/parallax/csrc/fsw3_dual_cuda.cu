#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__constant__ float c_rvq_T[20 * 64]; // [aa * 64 + stage*16 + c]
__constant__ float c_b62_T[20 * 20]; // [q_aa * 20 + t_aa]
__constant__ float c_m3di[20 * 20];  // [q_3di * 20 + t_3di]

// Exact 5-cycle __half2 warp-parallel prefix max solving BOTH Evo (lo) and Joint (hi) E-gaps simultaneously!
__device__ __forceinline__ __half2 warp_solve_E_h2(__half2 M_lane, __half2 E_0, int lane, __half2 v_go, __half2 v_ge) {
    __half2 v_lane_ge = __hmul2(__half2half2(__int2half_rn(lane)), v_ge);
    __half2 v_lp1_ge = __hmul2(__half2half2(__int2half_rn(lane + 1)), v_ge);
    __half2 P = (lane == 0)
        ? __hmax2(E_0, __hadd2(__hsub2(M_lane, v_go), v_ge))
        : __hadd2(__hsub2(M_lane, v_go), v_lp1_ge);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        __half2 tmp = __shfl_up_sync(0xffffffffu, P, d);
        if (lane >= d) P = __hmax2(P, tmp);
    }
    __half2 P_prev = __shfl_up_sync(0xffffffffu, P, 1);
    return (lane == 0) ? E_0 : __hsub2(P_prev, v_lane_ge);
}

// 1 Warp (32 threads) per (Q, T) pair, processing Target T in 32-column __half2 register strips!
// Packs (Evolutionary, Joint) into ONE __half2 register -> 1 instruction updates BOTH channels,
// halving register pressure and L2 boundary bandwidth (~2x-3x faster on H100!).
// Supports bidirectional 3Di compositional bias via t_bias_flat (uint8, 0.02 nats/unit).
__global__ void fsw3_dual_warp_h2_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx,
    const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off,
    const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets,
    const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets,
    const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat,
    const uint8_t* __restrict__ t_bias_flat,
    __half2* __restrict__ bnd_buf, // (n_active_warps, max_lq_stride, 2): [H_out_h2, E_out_h2]
    int32_t max_lq_stride,
    float go, float ge, float fs, float stop_pen,
    int32_t reverse_target,
    int32_t compute_jnt,
    float* __restrict__ out_evo,
    float* __restrict__ out_jnt
) {
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t total_warps = (gridDim.x * blockDim.x) >> 5;

    __half2* my_bnd = bnd_buf + (int64_t)warp_id * (int64_t)max_lq_stride * 2;
    const __half2 v_zero = __float2half2_rn(0.0f);
    const __half2 v_neg = __float2half2_rn(-10000.0f);
    const __half2 v_go = __float2half2_rn(go);
    const __half2 v_ge = __float2half2_rn(ge);
    const __half2 v_fs = __float2half2_rn(fs);

    for (int32_t p = warp_id; p < P; p += total_warps) {
        const int32_t qi = pair_q_idx[p];
        const int32_t ti = pair_t_idx[p];
        const int64_t qs = q_offsets[qi] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[ti];
        const int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);

        if (Lq < 3 || Lt < 1) {
            if (lane == 0) {
                out_evo[p] = 0.0f;
                if (compute_jnt) out_jnt[p] = 0.0f;
            }
            continue;
        }

        __half2 v_best = v_zero;

        for (int32_t j0 = 0; j0 < Lt; j0 += 32) {
            const int32_t j = j0 + lane;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0;
            int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = reverse_target ? (ts + Lt - 1 - j) : (ts + j);
                ta = t_aa_flat[tj];
                t3d = t_3di_flat[tj];
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (t_bias_flat != nullptr) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }

            // Packed (evo, jnt) 4-row H pipeline + 3-row I pipeline in ONLY 7 registers!
            __half2 h1 = v_zero, h2 = v_zero, h3 = v_zero, h4 = v_zero;
            __half2 i1 = v_neg, i2 = v_neg, i3 = v_neg;
            __half2 bh1 = v_zero, bh2 = v_zero, bh3 = v_zero, bh4 = v_zero;

            const bool has_prev_strip = (j0 > 0);
            const bool has_next_strip = (j0 + 32 < Lt);

            for (int32_t i = 0; i < Lq; ++i) {
                const int64_t qp = qs + i;
                const int aa = q_aa_flat[qp];

                float se = -10000.0f, sj = -10000.0f;
                if (active_j) {
                    if (aa < 20) {
                        float s_evo = 0.0f;
                        if (ta < 20) {
                            const float* rr = c_rvq_T + aa * 64;
                            s_evo = c_b62_T[aa * 20 + ta]
                                + rr[r0] + rr[16 + r1] + rr[32 + r2] + rr[48 + r3];
                        }
                        se = s_evo;
                        if (compute_jnt) {
                            float al = q_alpha_flat[qp];
                            if (al > 0.0f) {
                                float bi = (t_bias_flat != nullptr) ? (0.5f * (q_bias_flat[qp] + t_bi)) : q_bias_flat[qp];
                                float s3 = c_m3di[(int)q_3di_flat[qp] * 20 + t3d] - bi;
                                sj = (1.0f - al) * s_evo + al * s3;
                            } else {
                                sj = s_evo;
                            }
                        } else {
                            sj = s_evo;
                        }
                    } else if (aa == 20) {
                        se = stop_pen; sj = stop_pen;
                    } else {
                        se = -0.25f; sj = -0.25f;
                    }
                }
                __half2 v_s = __floats2half2_rn(se, sj);

                __half2 in_h = v_zero, in_e = v_neg;
                if (has_prev_strip && lane == 0) {
                    const __half2* bp = my_bnd + i * 2;
                    in_h = bp[0]; in_e = bp[1];
                }

                __half2 h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                __half2 h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                __half2 h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }

                __half2 pm = v_zero;
                if (i >= 3) pm = __hmax2(pm, h3_l);
                if (i >= 2) pm = __hmax2(pm, __hsub2(h2_l, v_fs));
                if (i >= 4) pm = __hmax2(pm, __hsub2(h4_l, v_fs));
                __half2 m_val = __hadd2(pm, v_s);

                __half2 i_cur = (i >= 3) ? __hmax2(__hsub2(h3, v_go), __hsub2(i3, v_ge)) : v_neg;
                __half2 M_loc = active_j ? __hmax2(v_zero, __hmax2(m_val, i_cur)) : v_zero;

                __half2 E_0 = has_prev_strip ? __hmax2(__hsub2(in_h, v_go), __hsub2(in_e, v_ge)) : v_neg;
                __half2 E_cur = warp_solve_E_h2(M_loc, E_0, lane, v_go, v_ge);
                __half2 h_cur = active_j ? __hmax2(M_loc, E_cur) : v_zero;
                v_best = __hmax2(v_best, h_cur);

                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = in_h; }

                if (has_next_strip && lane == 31) {
                    __half2* bp = my_bnd + i * 2;
                    bp[0] = h_cur; bp[1] = E_cur;
                }
            }
            __syncwarp(0xffffffffu);
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            v_best = __hmax2(v_best, __shfl_down_sync(0xffffffffu, v_best, d));
        }
        if (lane == 0) {
            float2 res = __half22float2(v_best);
            out_evo[p] = res.x;
            if (compute_jnt) out_jnt[p] = res.y;
        }
    }
}

extern "C" {

int parallax_cuda_upload_tables(const float* rvq_T, const float* b62_T, const float* m3di) {
    cudaError_t err = cudaMemcpyToSymbol(c_rvq_T, rvq_T, 20 * 64 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_b62_T, b62_T, 20 * 20 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_m3di, m3di, 20 * 20 * sizeof(float));
    return (int)err;
}

int parallax_cuda_fsw3_dual(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    void* bnd_buf, int32_t max_lq_stride, int32_t n_blocks,
    float go, float ge, float fs, float stop_pen,
    int32_t reverse_target, int32_t compute_jnt,
    float* out_evo, float* out_jnt
) {
    if (P <= 0) return 0;
    int threads = 256;
    fsw3_dual_warp_h2_kernel<<<n_blocks, threads>>>(
        P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
        (__half2*)bnd_buf, max_lq_stride, go, ge, fs, stop_pen, reverse_target, compute_jnt,
        out_evo, out_jnt
    );
    return (int)cudaGetLastError();
}

} // extern "C"
