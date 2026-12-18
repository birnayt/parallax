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
// halving register pressure and L2 boundary bandwidth (~2x-3x faster on GPU!).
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
    int32_t q_stride,
    const int8_t* __restrict__ q_3di_prof_flat,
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

        const int32_t qs_step = (q_stride == 1) ? 1 : 3;
        if (Lq < qs_step || Lt < 1) {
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
                t3d = (int)(t_3di_flat[tj] & 0x1F);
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
                float s3_sh = 0.0f;
                if (compute_jnt && q_3di_prof_flat != nullptr) {
                    float p_val = (lane < 20) ? ((float)q_3di_prof_flat[qp * 20 + lane] * 0.0625f) : 0.0f;
                    s3_sh = __shfl_sync(0xffffffffu, p_val, t3d);
                }

                float se = -10000.0f, sj = -10000.0f;
                if (active_j) {
                    if (aa == 20 || ta == 20) {
                        se = stop_pen; sj = stop_pen;
                    } else if (aa >= 20 || ta >= 20) {
                        se = -0.25f; sj = -0.25f;
                    } else {
                        const float* rr = c_rvq_T + aa * 64;
                        float s_evo = c_b62_T[aa * 20 + ta]
                            + rr[r0] + rr[16 + r1] + rr[32 + r2] + rr[48 + r3];
                        se = s_evo;
                        if (compute_jnt) {
                            float al = q_alpha_flat[qp];
                            if (al > 0.0f) {
                                float bi = (t_bias_flat != nullptr) ? (0.5f * (q_bias_flat[qp] + t_bi)) : q_bias_flat[qp];
                                float s3_v = (q_3di_prof_flat != nullptr)
                                    ? s3_sh
                                    : c_m3di[(int)(q_3di_flat[qp] & 0x1F) * 20 + t3d];
                                sj = (1.0f - al) * s_evo + al * (s3_v - bi);
                            } else {
                                sj = s_evo;
                            }
                        } else {
                            sj = s_evo;
                        }
                    }
                }
                __half2 v_s = __floats2half2_rn(se, sj);

                __half2 in_h = v_zero, in_e = v_neg;
                if (has_prev_strip && lane == 0) {
                    const __half2* bp = my_bnd + i * 2;
                    in_h = bp[0]; in_e = bp[1];
                }

                __half2 pm = v_zero;
                __half2 i_cur = v_neg;
                if (qs_step == 1) {
                    __half2 h1_l = __shfl_up_sync(0xffffffffu, h1, 1);
                    if (lane == 0) h1_l = bh1;
                    if (i >= 1) {
                        pm = __hmax2(pm, h1_l);
                        i_cur = __hmax2(__hsub2(h1, v_go), __hsub2(i1, v_ge));
                    }
                } else {
                    __half2 h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    __half2 h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    __half2 h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3) pm = __hmax2(pm, h3_l);
                    if (i >= 2) pm = __hmax2(pm, __hsub2(h2_l, v_fs));
                    if (i >= 4) pm = __hmax2(pm, __hsub2(h4_l, v_fs));
                    if (i >= 3) i_cur = __hmax2(__hsub2(h3, v_go), __hsub2(i3, v_ge));
                }
                __half2 m_val = __hadd2(pm, v_s);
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


// Exact 5-cycle float32 warp-parallel prefix max for traceback horizontal gap E[j] = max(H[j-1]-go, E[j-1]-ge)
__device__ __forceinline__ float warp_solve_E_f32(float M_lane, float E_0, int lane, float go, float ge) {
    float P = (lane == 0) ? fmaxf(E_0, M_lane - go + ge) : (M_lane - go + (float)(lane + 1) * ge);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float tmp = __shfl_up_sync(0xffffffffu, P, d);
        if (lane >= d) P = fmaxf(P, tmp);
    }
    float P_prev = __shfl_up_sync(0xffffffffu, P, 1);
    return (lane == 0) ? E_0 : (P_prev - (float)lane * ge);
}

// 1 Warp (32 threads) per hit -> exact float32 3-state Gotoh affine-gap traceback on GPU!
// Coalesced 32-byte writes of 1-byte bt[i*Lt + j] into chunked HBM buffer; lane 0 walks back in L2 cache!
__global__ void fsw3_traceback_warp_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx,
    const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off,
    const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ bt_offsets,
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
    float* __restrict__ bnd_buf,   // (n_active_warps, max_lq_stride, 2): [H_out, E_out] float32
    int32_t max_lq_stride,
    uint8_t* __restrict__ bt_buf,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt,
    int32_t q_stride,
    const int8_t* __restrict__ q_3di_prof_flat,
    int32_t* __restrict__ out_tb   // (P, 9)
) {
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t total_warps = (gridDim.x * blockDim.x) >> 5;

    float* my_bnd = bnd_buf + (int64_t)warp_id * (int64_t)max_lq_stride * 2;
    const float NEG_INF = -1e9f;

    for (int32_t p = warp_id; p < P; p += total_warps) {
        const int32_t qi = pair_q_idx[p];
        const int32_t ti = pair_t_idx[p];
        const int64_t qs = q_offsets[qi] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[ti];
        const int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);

        const int32_t qs_step = (q_stride == 1) ? 1 : 3;
        if (Lq < qs_step || Lt < 1) {
            if (lane < 9) out_tb[(int64_t)p * 9 + lane] = 0;
            continue;
        }

        uint8_t* my_bt = bt_buf + bt_offsets[p];
        float best_h = 0.0f;
        int32_t best_i = 0, best_j = 0;

        for (int32_t j0 = 0; j0 < Lt; j0 += 32) {
            const int32_t j = j0 + lane;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0;
            int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = ts + j;
                ta = t_aa_flat[tj];
                t3d = (int)(t_3di_flat[tj] & 0x1F);
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (t_bias_flat != nullptr) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }

            float h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4 = 0.0f;
            float i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
            float bh1 = 0.0f, bh2 = 0.0f, bh3 = 0.0f, bh4 = 0.0f;
            const bool has_prev_strip = (j0 > 0);
            const bool has_next_strip = (j0 + 32 < Lt);

            for (int32_t i = 0; i < Lq; ++i) {
                const int64_t qp = qs + i;
                const int aa = q_aa_flat[qp];
                float s3_sh = 0.0f;
                if (use_jnt && q_3di_prof_flat != nullptr) {
                    float p_val = (lane < 20) ? ((float)q_3di_prof_flat[qp * 20 + lane] * 0.0625f) : 0.0f;
                    s3_sh = __shfl_sync(0xffffffffu, p_val, t3d);
                }

                float s_ij = NEG_INF;
                if (active_j) {
                    if (aa == 20 || ta == 20) {
                        s_ij = stop_pen;
                    } else if (aa >= 20 || ta >= 20) {
                        s_ij = -0.25f;
                    } else {
                        const float* rr = c_rvq_T + aa * 64;
                        float s_evo = c_b62_T[aa * 20 + ta]
                            + rr[r0] + rr[16 + r1] + rr[32 + r2] + rr[48 + r3];
                        if (use_jnt) {
                            float al = q_alpha_flat[qp];
                            if (al > 0.0f) {
                                float bi = (t_bias_flat != nullptr) ? (0.5f * (q_bias_flat[qp] + t_bi)) : q_bias_flat[qp];
                                float s3_v = (q_3di_prof_flat != nullptr)
                                    ? s3_sh
                                    : c_m3di[(int)(q_3di_flat[qp] & 0x1F) * 20 + t3d];
                                s_ij = (1.0f - al) * s_evo + al * (s3_v - bi);
                            } else s_ij = s_evo;
                        } else s_ij = s_evo;
                    }
                }

                float in_h = 0.0f, in_e = NEG_INF;
                if (has_prev_strip && lane == 0) {
                    const float* bp = my_bnd + i * 2;
                    in_h = bp[0]; in_e = bp[1];
                }

                float prev_m = 0.0f; uint8_t m_src = 1;
                float i_cur = NEG_INF; uint8_t i_ext_bit = 0x00;
                if (qs_step == 1) {
                    float h1_l = __shfl_up_sync(0xffffffffu, h1, 1);
                    if (lane == 0) h1_l = bh1;
                    if (i >= 1 && h1_l > prev_m) { prev_m = h1_l; m_src = 1; }
                    if (i >= 1) {
                        float io = h1 - go, ie = i1 - ge;
                        if (ie > io) { i_cur = ie; i_ext_bit = 0x10; } else i_cur = io;
                    }
                } else {
                    float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3 && h3_l > prev_m) { prev_m = h3_l; m_src = 1; }
                    if (i >= 2 && (h2_l - fs) > prev_m) { prev_m = h2_l - fs; m_src = 2; }
                    if (i >= 4 && (h4_l - fs) > prev_m) { prev_m = h4_l - fs; m_src = 3; }
                    if (i >= 3) {
                        float io = h3 - go, ie = i3 - ge;
                        if (ie > io) { i_cur = ie; i_ext_bit = 0x10; } else i_cur = io;
                    }
                }
                float m_val = prev_m + s_ij;

                float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                float E_0 = has_prev_strip ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                float E_cur = warp_solve_E_f32(M_loc, E_0, lane, go, ge);

                float h_cur = 0.0f; uint8_t code = 0;
                if (active_j) {
                    if (m_val > h_cur) { h_cur = m_val; code = m_src; }
                    if (E_cur > h_cur) { h_cur = E_cur; code = 4; }
                    if (i_cur > h_cur) { h_cur = i_cur; code = 5; }
                }

                // Exact Gotoh E-extension bit at (i, j) from (i, j-1)
                float H_left = __shfl_up_sync(0xffffffffu, h_cur, 1);
                float E_left = __shfl_up_sync(0xffffffffu, E_cur, 1);
                if (lane == 0) { H_left = in_h; E_left = in_e; }
                uint8_t e_ext_bit = ((E_left - ge) > (H_left - go)) ? 0x08 : 0x00;

                if (active_j) {
                    my_bt[(int64_t)i * (int64_t)Lt + (int64_t)j] = code | e_ext_bit | i_ext_bit;
                    if (h_cur > best_h || (h_cur == best_h && h_cur > 0.0f && (i < best_i || (i == best_i && j < best_j)))) {
                        best_h = h_cur; best_i = i; best_j = j;
                    }
                }

                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = in_h; }

                if (has_next_strip && lane == 31) {
                    float* bp = my_bnd + i * 2;
                    bp[0] = h_cur; bp[1] = E_cur;
                }
            }
            __syncwarp(0xffffffffu);
        }

        // Deterministic warp max reduction (tie-breaking by earliest (i, j) to match CPU row-major order!)
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float oh = __shfl_down_sync(0xffffffffu, best_h, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d);
            int32_t oj = __shfl_down_sync(0xffffffffu, best_j, d);
            if (oh > best_h || (oh == best_h && oh > 0.0f && (oi < best_i || (oi == best_i && oj < best_j)))) {
                best_h = oh; best_i = oi; best_j = oj;
            }
        }

        if (lane == 0) {
            int32_t* row = out_tb + (int64_t)p * 9;
            if (best_h <= 0.0f) {
                for (int z = 0; z < 9; ++z) row[z] = 0;
            } else {
                const uint8_t* q_aa = q_aa_flat + qs;
                const uint8_t* t_aa = t_aa_flat + ts;
                int32_t ci = best_i, cj = best_j; // 0-based target index j in [0..Lt-1]!
                int32_t q_end = best_i, t_end = best_j, q_start = best_i, t_start = best_j;
                int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
                while (ci >= 0 && cj >= 0) {
                    uint8_t packed = my_bt[(int64_t)ci * (int64_t)Lt + (int64_t)cj];
                    if (state == 0) {
                        uint8_t code = packed & 0x07;
                        if (code == 0) break;
                        if (code <= 3) {
                            q_start = ci; t_start = cj; ++alen;
                            if (q_aa[ci] == t_aa[cj] && q_aa[ci] < 20) ++n_id; else ++n_mm;
                            if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                            int32_t step_i = (code == 1) ? qs_step : ((code == 2) ? 2 : 4);
                            if (ci < step_i || cj == 0) break;
                            ci -= step_i; --cj;
                        } else if (code == 4) { ++n_go; state = 4; }
                        else { ++n_go; state = 5; }
                    } else if (state == 4) {
                        q_start = ci; t_start = cj; ++alen;
                        bool keep_e = (packed & 0x08) != 0;
                        if (cj == 0) break;
                        --cj; state = keep_e ? 4 : 0;
                    } else {
                        q_start = ci; t_start = cj; ++alen;
                        bool keep_i = (packed & 0x10) != 0;
                        if (ci < qs_step) break;
                        ci -= qs_step; state = keep_i ? 5 : 0;
                    }
                }
                row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
                row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;
            }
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
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    float* out_evo, float* out_jnt
) {
    if (P <= 0) return 0;
    int threads = 256;
    fsw3_dual_warp_h2_kernel<<<n_blocks, threads>>>(
        P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
        (__half2*)bnd_buf, max_lq_stride, go, ge, fs, stop_pen, reverse_target, compute_jnt, q_stride,
        q_3di_prof_flat, out_evo, out_jnt
    );
    return (int)cudaGetLastError();
}


int parallax_cuda_fsw3_traceback(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* bt_offsets,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    void* bnd_buf, int32_t max_lq_stride, int32_t n_blocks,
    uint8_t* bt_buf,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt, int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    int32_t* out_tb
) {
    if (P <= 0) return 0;
    int threads = 256;
    fsw3_traceback_warp_kernel<<<n_blocks, threads>>>(
        P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, bt_offsets,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
        (float*)bnd_buf, max_lq_stride, bt_buf, go, ge, fs, stop_pen, use_jnt, q_stride,
        q_3di_prof_flat, out_tb
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// =============================================================================
// 3. GPU PERSISTENT-CTA UNIFIED DUAL-ALPHABET PREFILTER (EXACT PARITY WITH CPU)
//    Order-independent 2-pass accumulator (b1 = max u; b2 = max u at 4<=|d-d1|<=60),
//    position-tiled seed collection (arbitrary query length for blastx & blastp),
//    direct-indexed lossless per-CTA buffers, and exact top-K with deterministic tie-break.
// =============================================================================
__device__ __forceinline__ float _gpu_ungapped_diag_dual(
    const uint8_t* __restrict__ q_aa, const uint8_t* __restrict__ q_3d,
    const float* __restrict__ q_al, const float* __restrict__ q_bi,
    int32_t q_len, int32_t q_pos, int32_t q_step,
    const uint8_t* __restrict__ t_aa, const uint8_t* __restrict__ t_3d,
    const uint8_t* __restrict__ t_bi, int32_t t_len, int32_t t_pos
) {
    float ble = 0.0f, sce = 0.0f, blj = 0.0f, scj = 0.0f;
    int32_t qi = q_pos, tj = t_pos;
    while (qi >= 0 && tj >= 0) {
        int qa = q_aa[qi], ta = t_aa[tj];
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = c_b62_T[qa * 20 + ta];
            float al = q_al[qi];
            if (al > 0.0f) {
                float bv = (t_bi != nullptr) ? (0.5f * (q_bi[qi] + (float)t_bi[tj] * 0.02f)) : q_bi[qi];
                sj = (1.0f - al) * se + al * (c_m3di[(int)(q_3d[qi] & 0x1F) * 20 + (int)(t_3d[tj] & 0x1F)] - bv);
            } else sj = se;
        }
        sce += se; scj += sj;
        if (sce > ble) ble = sce;
        if (scj > blj) blj = scj;
        if ((ble - sce > 5.5f) && (blj - scj > 5.5f)) break;
        qi -= q_step; --tj;
    }
    float bre = 0.0f, brj = 0.0f; sce = 0.0f; scj = 0.0f;
    qi = q_pos + q_step; tj = t_pos + 1;
    while (qi < q_len && tj < t_len) {
        int qa = q_aa[qi], ta = t_aa[tj];
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = c_b62_T[qa * 20 + ta];
            float al = q_al[qi];
            if (al > 0.0f) {
                float bv = (t_bi != nullptr) ? (0.5f * (q_bi[qi] + (float)t_bi[tj] * 0.02f)) : q_bi[qi];
                sj = (1.0f - al) * se + al * (c_m3di[(int)(q_3d[qi] & 0x1F) * 20 + (int)(t_3d[tj] & 0x1F)] - bv);
            } else sj = se;
        }
        sce += se; scj += sj;
        if (sce > bre) bre = sce;
        if (scj > brj) brj = scj;
        if ((bre - sce > 5.5f) && (brj - scj > 5.5f)) break;
        qi += q_step; ++tj;
    }
    float ue = ble + bre, uj = blj + brj;
    return (ue > uj) ? ue : uj;
}

__device__ __forceinline__ uint32_t _f2u_pos(float f) {
    return (f <= 0.0f) ? 0u : __float_as_uint(f);
}

__device__ __forceinline__ int _score_bucket_log(float sc) {
    // 64 monotone log-scaled buckets covering [0, ~7000+] nats with fine resolution across 4..1000+ nats
    int b = (int)(log2f(1.0f + fmaxf(0.0f, sc)) * 5.0f);
    if (b < 0) b = 0;
    if (b > 63) b = 63;
    return b;
}

__device__ __forceinline__ uint32_t _gpu_hash_seed_u64(uint64_t x, uint32_t n_keys) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return ((n_keys & (n_keys - 1u)) == 0u) ? (uint32_t)(x & (uint64_t)(n_keys - 1u)) : (uint32_t)(x % (uint64_t)n_keys);
}

__device__ __forceinline__ int32_t _compute_seed_key(
    int tbl, int32_t pos, int32_t q_len, int32_t q_step,
    const uint8_t* __restrict__ q_aa, const uint8_t* __restrict__ q_3d,
    const uint8_t* __restrict__ sh_m11,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys
) {
    if (tbl < 4) {
        const int8_t OFF[4][8] = {
            {0, 1, 2, 3, 4, 5, 6, 7},
            {0, 1, 3, 4, 5, 6, 7, 8},
            {0, 1, 2, 4, 5, 6, 7, 8},
            {0, 1, 3, 5, 6, 7, 8, 9},
        };
        int32_t span = (int32_t)OFF[tbl][w_m11 - 1] * q_step;
        if (pos + span >= q_len) return -1;
        uint64_t key = 0;
        for (int32_t c = 0; c < w_m11; ++c) {
            uint8_t a = q_aa[pos + (int32_t)OFF[tbl][c] * q_step];
            if (a >= 20) return -1;
            key = key * 11ULL + (uint64_t)sh_m11[a];
        }
        if (w_m11 == 6 && n_m11_keys == 1771561) return (int32_t)key;
        return (int32_t)_gpu_hash_seed_u64(key ^ ((uint64_t)tbl * 0x517cc1b727220a95ULL), (uint32_t)n_m11_keys);
    } else {
        const int8_t OFF3[2][6] = {
            {0, 1, 2, 3, 4, 5},
            {0, 1, 3, 4, 5, 6},
        };
        int t3 = tbl - 4;
        int32_t span = (int32_t)OFF3[t3][w_3di - 1] * q_step;
        if (pos + span >= q_len) return -1;
        uint64_t key = 0;
        for (int32_t c = 0; c < w_3di; ++c) {
            int32_t p = pos + (int32_t)OFF3[t3][c] * q_step;
            if (q_aa[p] >= 20) return -1;
            key = key * 20ULL + (uint64_t)(q_3d[p] & 0x1F);
        }
        if (w_3di == 5 && n_3di_keys == 3200000) return (int32_t)key;
        return (int32_t)_gpu_hash_seed_u64(key ^ ((uint64_t)tbl * 0x9e3779b97f4a7c15ULL), (uint32_t)n_3di_keys);
    }
}

__global__ void prefilter_unified_cuda_kernel(
    int32_t W,
    const int32_t* __restrict__ win_q_idx,
    const int32_t* __restrict__ win_q_off,
    const int32_t* __restrict__ win_q_len,
    const int64_t* __restrict__ q_offsets,
    const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets,
    const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat,
    const uint8_t* __restrict__ t_bias_flat,
    const uint8_t* __restrict__ aa2m11,
    const int64_t* __restrict__ m6_ind,  const uint32_t* __restrict__ m6_t,  const uint32_t* __restrict__ m6_p,
    const int64_t* __restrict__ m6s_ind, const uint32_t* __restrict__ m6s_t, const uint32_t* __restrict__ m6s_p,
    const int64_t* __restrict__ m6a_ind, const uint32_t* __restrict__ m6a_t, const uint32_t* __restrict__ m6a_p,
    const int64_t* __restrict__ m6b_ind, const uint32_t* __restrict__ m6b_t, const uint32_t* __restrict__ m6b_p,
    const int64_t* __restrict__ d5_ind,  const uint32_t* __restrict__ d5_t,  const uint32_t* __restrict__ d5_p,
    const int64_t* __restrict__ d5s_ind, const uint32_t* __restrict__ d5s_t, const uint32_t* __restrict__ d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys, int32_t q_stride,
    uint64_t* __restrict__ scratch_b1,
    uint32_t* __restrict__ scratch_b2,
    int32_t* __restrict__ scratch_touched,
    int32_t* __restrict__ cand_t,
    float* __restrict__ cand_s
) {
    const int32_t cta = blockIdx.x;
    const int32_t tid_t = threadIdx.x;
    uint64_t* s_b1 = scratch_b1 + (int64_t)cta * n_targets;
    uint32_t* s_b2 = scratch_b2 + (int64_t)cta * n_targets;
    int32_t* s_touched = scratch_touched + (int64_t)cta * n_targets;

    __shared__ uint8_t sh_m11[22];
    __shared__ int32_t sh_ntouched;
    __shared__ int32_t sh_seed_pos[1024];
    __shared__ int64_t sh_seed_ls[1024];
    __shared__ int64_t sh_seed_df[1024];
    __shared__ int32_t sh_nseeds;

    __shared__ int32_t sh_hist[64];
    __shared__ int32_t sh_cut_bucket;
    __shared__ int32_t sh_nfinal;
    __shared__ int32_t sh_fin_tid[1024];
    __shared__ float   sh_fin_sc[1024];
    __shared__ float   sh_best_sc[256];
    __shared__ int32_t sh_best_tid[256];
    __shared__ int32_t sh_best_idx[256];

    if (tid_t < 22) sh_m11[tid_t] = aa2m11[tid_t];
    __syncthreads();

    const int64_t* tbl_ind[6] = {m6_ind, m6s_ind, m6a_ind, m6b_ind, d5_ind, d5s_ind};
    const uint32_t* tbl_t[6]  = {m6_t,   m6s_t,   m6a_t,   m6b_t,   d5_t,   d5s_t};
    const uint32_t* tbl_p[6]  = {m6_p,   m6s_p,   m6a_p,   m6b_p,   d5_p,   d5s_p};

    for (int32_t wi = cta; wi < W; wi += gridDim.x) {
        if (tid_t == 0) sh_ntouched = 0;
        if (tid_t < 64) sh_hist[tid_t] = 0;
        __syncthreads();

        int32_t qi = win_q_idx[wi], q_off = win_q_off[wi], q_len = win_q_len[wi];
        int64_t qs = q_offsets[qi] + q_off;
        const uint8_t* q_aa_w = q_aa_flat + qs;
        const uint8_t* q_3d_w = q_3di_flat + qs;
        const float* q_al_w = q_alpha_flat + qs;
        const float* q_bi_w = q_bias_flat + qs;

        // 2-pass exact order-independent accumulation:
        //   pass=0: exact primary b1 = max_{h: u>=2.0} (u, diag) across all seeds (tiled by 1024 positions!)
        //   pass=1: exact secondary b2 = max_{h: 4<=|d-d1|<=60 && u>=2.0} u (skips >99% postings via L2 s_b1 check!)
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1 && sh_ntouched == 0) break;
            for (int tbl = 0; tbl < 6; ++tbl) {
                if (tbl < 4 && !use_aa) continue;
                if (tbl >= 4 && !use_3di) continue;
                const int32_t qs_step = (q_stride == 1) ? 1 : 3;
                int32_t max_pos = q_len;
                if (max_pos <= 0) continue;
                const int64_t* indp = tbl_ind[tbl];
                const uint32_t* pt_arr = tbl_t[tbl];
                const uint32_t* pp_arr = tbl_p[tbl];

                // Position-tiled in chunks of 1024 -> 100% lossless for arbitrary query length (blastx & blastp)!
                for (int32_t pos0 = 0; pos0 < max_pos; pos0 += 1024) {
                    int32_t pos_end = min(max_pos, pos0 + 1024);
                    if (tid_t == 0) sh_nseeds = 0;
                    __syncthreads();

                    for (int32_t pos = pos0 + tid_t; pos < pos_end; pos += blockDim.x) {
                        int32_t key = _compute_seed_key(tbl, pos, q_len, qs_step, q_aa_w, q_3d_w, sh_m11, w_m11, n_m11_keys, w_3di, n_3di_keys);
                        if (key >= 0) {
                            int64_t ls = indp[key], le = indp[key + 1];
                            int64_t df = le - ls;
                            if (df > 0 && df <= max_df) {
                                int32_t si = atomicAdd(&sh_nseeds, 1);
                                sh_seed_pos[si] = pos; sh_seed_ls[si] = ls; sh_seed_df[si] = df;
                            }
                        }
                    }
                    __syncthreads();

                    int32_t ns = sh_nseeds;
                    if (ns > 0) {
                        if (tid_t == 0) {
                            int64_t acc = 0;
                            for (int32_t si = 0; si < ns; ++si) {
                                acc += sh_seed_df[si];
                                sh_seed_df[si] = acc;
                            }
                        }
                        __syncthreads();
                        int64_t tot_hits = sh_seed_df[ns - 1];
                        for (int64_t h = (int64_t)tid_t; h < tot_hits; h += (int64_t)blockDim.x) {
                            int32_t lo = 0, hi = ns - 1;
                            while (lo < hi) {
                                int32_t mid = (lo + hi) >> 1;
                                if (sh_seed_df[mid] <= h) lo = mid + 1;
                                else hi = mid;
                            }
                            int32_t si = lo;
                            int64_t prev_end = (si > 0) ? sh_seed_df[si - 1] : 0;
                            int64_t off = h - prev_end;
                            int32_t pos = sh_seed_pos[si];
                            int64_t ls = sh_seed_ls[si];
                            int32_t t_id = (int32_t)pt_arr[ls + off];
                            int32_t tpos = (int32_t)pp_arr[ls + off];
                            int32_t diag = (qs_step == 1) ? (pos - tpos) : (pos - 3 * tpos);

                            if (pass == 0) {
                                int64_t ts = t_offsets[t_id], te = t_offsets[t_id + 1];
                                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                                float u = _gpu_ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                                                  t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos);
                                if (u >= 2.0f) {
                                    uint64_t pack = ((uint64_t)_f2u_pos(u) << 32) | (uint64_t)(uint32_t)(diag + 0x40000000);
                                    uint64_t old_b1 = atomicMax((unsigned long long*)&s_b1[t_id], (unsigned long long)pack);
                                    if (old_b1 == 0ULL) {
                                        int32_t p = atomicAdd(&sh_ntouched, 1);
                                        if (p < n_targets) s_touched[p] = t_id;
                                    }
                                }
                            } else {
                                uint64_t b1p = s_b1[t_id];
                                if (b1p == 0ULL || __uint_as_float((uint32_t)(b1p >> 32)) < 2.8f) continue;
                                int32_t d1 = (int32_t)(b1p & 0xffffffffULL) - 0x40000000;
                                int32_t dd = abs(diag - d1);
                                if (qs_step == 1) {
                                    if (dd <= 3 || dd > 60) continue;
                                } else {
                                    if (dd == 0 || ((dd % 3) == 0 && dd <= 9) || dd > 180) continue;
                                }
                                int64_t ts = t_offsets[t_id], te = t_offsets[t_id + 1];
                                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                                float u = _gpu_ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, qs_step,
                                                                  t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos);
                                if (u >= 2.0f) atomicMax(&s_b2[t_id], _f2u_pos(u));
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Exact top-K extraction with log-scaled 64-bucket histogram + lossless overflow fallback!
        int32_t nt = min(sh_ntouched, n_targets);
        int32_t* out_t = cand_t + (int64_t)wi * top_k_out;
        float* out_s = cand_s + (int64_t)wi * top_k_out;
        for (int32_t k = tid_t; k < top_k_out; k += blockDim.x) { out_t[k] = -1; out_s[k] = 0.0f; }

        for (int32_t i = tid_t; i < nt; i += blockDim.x) {
            int32_t t_id = s_touched[i];
            float b1 = __uint_as_float((uint32_t)(s_b1[t_id] >> 32));
            float b2 = __uint_as_float(s_b2[t_id]);
            float sc = b1 + 0.65f * (b2 * b2) / (b2 + 2.8f);
            if (sc >= min_u_score) {
                s_b2[t_id] = __float_as_uint(sc);
                atomicAdd(&sh_hist[_score_bucket_log(sc)], 1);
            } else {
                s_b2[t_id] = 0u;
            }
        }
        __syncthreads();

        if (tid_t == 0) {
            int32_t cum = 0, cut_b = 0;
            for (int b = 63; b >= 0; --b) {
                cum += sh_hist[b];
                cut_b = b;
                if (cum >= top_k_out) break;
            }
            sh_cut_bucket = cut_b;
            sh_nfinal = 0;
        }
        __syncthreads();

        int32_t cut_b = sh_cut_bucket;
        for (int32_t i = tid_t; i < nt; i += blockDim.x) {
            int32_t t_id = s_touched[i];
            uint32_t sb = s_b2[t_id];
            if (sb != 0u) {
                float sc = __uint_as_float(sb);
                if (_score_bucket_log(sc) >= cut_b) {
                    int32_t p = atomicAdd(&sh_nfinal, 1);
                    if (p < 1024) { sh_fin_tid[p] = t_id; sh_fin_sc[p] = sc; }
                }
            }
        }
        __syncthreads();

        int32_t k_lim = min(top_k_out, nt);
        if (sh_nfinal <= 1024) {
            // Fast path: all finalists fit in shared memory -> exact top-K with deterministic (sc, -tid) tie-break!
            int32_t nf = sh_nfinal;
            int32_t kl = min(k_lim, nf);
            for (int32_t k = 0; k < kl; ++k) {
                float my_best = 0.0f; int32_t my_tid = 0x7fffffff; int32_t my_i = -1;
                for (int32_t i = tid_t; i < nf; i += blockDim.x) {
                    float sc = sh_fin_sc[i]; int32_t t_id = sh_fin_tid[i];
                    if (sc > my_best || (sc == my_best && sc > 0.0f && t_id < my_tid)) {
                        my_best = sc; my_tid = t_id; my_i = i;
                    }
                }
                sh_best_sc[tid_t] = my_best; sh_best_tid[tid_t] = my_tid; sh_best_idx[tid_t] = my_i;
                __syncthreads();
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid_t < stride) {
                        float o_sc = sh_best_sc[tid_t + stride]; int32_t o_t = sh_best_tid[tid_t + stride]; int32_t o_i = sh_best_idx[tid_t + stride];
                        if (o_sc > sh_best_sc[tid_t] || (o_sc == sh_best_sc[tid_t] && o_sc > 0.0f && o_t < sh_best_tid[tid_t])) {
                            sh_best_sc[tid_t] = o_sc; sh_best_tid[tid_t] = o_t; sh_best_idx[tid_t] = o_i;
                        }
                    }
                    __syncthreads();
                }
                if (sh_best_sc[0] <= 0.0f) break;
                if (tid_t == 0) {
                    int32_t wi_f = sh_best_idx[0];
                    out_t[k] = sh_best_tid[0];
                    out_s[k] = sh_best_sc[0];
                    sh_fin_sc[wi_f] = 0.0f;
                }
                __syncthreads();
            }
        } else {
            // Exact overflow fallback when >1024 targets share the cutoff bucket: exact iterative scan over s_touched!
            for (int32_t k = 0; k < k_lim; ++k) {
                float my_best = 0.0f; int32_t my_tid = 0x7fffffff;
                for (int32_t i = tid_t; i < nt; i += blockDim.x) {
                    int32_t t_id = s_touched[i];
                    uint32_t sb = s_b2[t_id];
                    if (sb != 0u) {
                        float sc = __uint_as_float(sb);
                        if (sc > my_best || (sc == my_best && t_id < my_tid)) { my_best = sc; my_tid = t_id; }
                    }
                }
                sh_best_sc[tid_t] = my_best; sh_best_tid[tid_t] = my_tid;
                __syncthreads();
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid_t < stride) {
                        float o_sc = sh_best_sc[tid_t + stride]; int32_t o_t = sh_best_tid[tid_t + stride];
                        if (o_sc > sh_best_sc[tid_t] || (o_sc == sh_best_sc[tid_t] && o_sc > 0.0f && o_t < sh_best_tid[tid_t])) {
                            sh_best_sc[tid_t] = o_sc; sh_best_tid[tid_t] = o_t;
                        }
                    }
                    __syncthreads();
                }
                if (sh_best_sc[0] <= 0.0f) break;
                if (tid_t == 0) {
                    int32_t win_t = sh_best_tid[0];
                    out_t[k] = win_t;
                    out_s[k] = sh_best_sc[0];
                    s_b2[win_t] = 0u;
                }
                __syncthreads();
            }
        }

        // O(nt) clean reset of touched slots!
        for (int32_t i = tid_t; i < nt; i += blockDim.x) {
            int32_t t_id = s_touched[i];
            s_b1[t_id] = 0ULL;
            s_b2[t_id] = 0u;
        }
        __syncthreads();
    }
}

extern "C" int parallax_cuda_prefilter_unified(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const uint8_t* aa2m11,
    const int64_t* m6_ind,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_ind, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_ind, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_ind, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_ind,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_ind, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys, int32_t q_stride,
    int32_t n_ctas,
    uint64_t* scratch_b1, uint32_t* scratch_b2, int32_t* scratch_touched,
    int32_t* cand_t, float* cand_s
) {
    if (W <= 0 || n_targets <= 0) return 0;
    prefilter_unified_cuda_kernel<<<n_ctas, 256>>>(
        W, win_q_idx, win_q_off, win_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_bias_flat, aa2m11,
        m6_ind, m6_t, m6_p, m6s_ind, m6s_t, m6s_p,
        m6a_ind, m6a_t, m6a_p, m6b_ind, m6b_t, m6b_p,
        d5_ind, d5_t, d5_p, d5s_ind, d5s_t, d5s_p,
        n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di,
        w_m11, n_m11_keys, w_3di, n_3di_keys, q_stride,
        scratch_b1, scratch_b2, scratch_touched, cand_t, cand_s
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    return (int)cudaDeviceSynchronize();
}

extern "C" int32_t parallax_native_abi_version() { return 9; }
