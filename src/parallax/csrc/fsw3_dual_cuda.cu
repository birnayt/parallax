#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__constant__ float c_rvq_T[20 * 64]; // [aa * 64 + stage*16 + c]
__constant__ float c_b62_T[20 * 20]; // [q_aa * 20 + t_aa]
__constant__ float c_m3di[20 * 20];  // [q_3di * 20 + t_3di]

// =============================================================================
// Shared helpers: conflict-free uniform-aa warp-shuffle substitution score
// =============================================================================
template <bool NEED_JNT, bool HAS_PROF>
__device__ __forceinline__ void _warp_sub_score(
    int lane, int aa, bool active_j, bool ta_valid, bool ta_stop,
    int ta, int t3d, int r0, int r1, int r2, int r3, float t_bi,
    int64_t qp, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int8_t* __restrict__ q_3di_prof_flat,
    const float* __restrict__ sh_rvq, const float* __restrict__ sh_b62, const float* __restrict__ sh_m3di,
    bool has_tbias, float stop_pen, float neg_val,
    float& se, float& sj
) {
    se = neg_val; sj = neg_val;
    if (aa < 20) {
        float b_lane = (lane < 20) ? sh_b62[aa * 20 + lane] : 0.0f;
        float r01_lane = sh_rvq[aa * 64 + lane];
        float r23_lane = sh_rvq[aa * 64 + 32 + lane];
        float s_b62 = __shfl_sync(0xffffffffu, b_lane, ta);
        float s_r0 = __shfl_sync(0xffffffffu, r01_lane, r0);
        float s_r1 = __shfl_sync(0xffffffffu, r01_lane, 16 + r1);
        float s_r2 = __shfl_sync(0xffffffffu, r23_lane, r2);
        float s_r3 = __shfl_sync(0xffffffffu, r23_lane, 16 + r3);
        float s3_v = 0.0f, al = 0.0f;
        if constexpr (NEED_JNT) {
            al = q_alpha_flat[qp];
            if (al > 0.0f) {
                if constexpr (HAS_PROF) {
                    float pv = (lane < 20) ? ((float)q_3di_prof_flat[qp * 20 + lane] * 0.0625f) : 0.0f;
                    s3_v = __shfl_sync(0xffffffffu, pv, t3d);
                } else {
                    float mv = (lane < 20) ? sh_m3di[(int)(q_3di_flat[qp] & 0x1F) * 20 + lane] : 0.0f;
                    s3_v = __shfl_sync(0xffffffffu, mv, t3d);
                }
            }
        }
        if (active_j) {
            if (ta_valid) {
                float s_evo = s_b62 + s_r0 + s_r1 + s_r2 + s_r3;
                se = s_evo;
                if constexpr (NEED_JNT) {
                    if (al > 0.0f) {
                        float bi = has_tbias ? (0.5f * (q_bias_flat[qp] + t_bi)) : q_bias_flat[qp];
                        sj = (1.0f - al) * s_evo + al * (s3_v - bi);
                    } else {
                        sj = s_evo;
                    }
                } else {
                    sj = s_evo;
                }
            } else {
                se = ta_stop ? stop_pen : -0.25f;
                sj = se;
            }
        }
    } else if (active_j) {
        se = (aa == 20 || ta_stop) ? stop_pen : -0.25f;
        sj = se;
    }
}

__device__ __forceinline__ __half2 _warp_solve_E_h2(
    __half2 M_lane, __half2 E_0, int lane, __half2 v_go, __half2 v_ge, __half2 v_lge, __half2 v_lp1ge
) {
    __half2 P = (lane == 0)
        ? __hmax2(E_0, __hadd2(__hsub2(M_lane, v_go), v_ge))
        : __hadd2(__hsub2(M_lane, v_go), v_lp1ge);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        __half2 tmp = __shfl_up_sync(0xffffffffu, P, d);
        if (lane >= d) P = __hmax2(P, tmp);
    }
    __half2 P_prev = __shfl_up_sync(0xffffffffu, P, 1);
    return (lane == 0) ? E_0 : __hsub2(P_prev, v_lge);
}

__device__ __forceinline__ float _warp_solve_E_f32(
    float M_lane, float E_0, int lane, float go, float ge, float lane_ge, float lp1_ge
) {
    float P = (lane == 0) ? fmaxf(E_0, M_lane - go + ge) : (M_lane - go + lp1_ge);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float tmp = __shfl_up_sync(0xffffffffu, P, d);
        if (lane >= d) P = fmaxf(P, tmp);
    }
    float P_prev = __shfl_up_sync(0xffffffffu, P, 1);
    return (lane == 0) ? E_0 : (P_prev - lane_ge);
}

// =============================================================================
// 1. DUAL-CHANNEL HALF2 DP SCORE: WARP-PER-PAIR (32 cols/strip) + CTA-1024 (1024 cols/strip)
// =============================================================================
template <bool COMPUTE_JNT, int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(256, 4) fsw3_dual_warp_h2_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat, const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat, const uint8_t* __restrict__ t_bias_flat,
    __half2* __restrict__ bnd_buf, int32_t max_lq_stride, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, float go_j, float ge_j, float fs_j, int32_t reverse_target,
    const int8_t* __restrict__ q_3di_prof_flat,
    float* __restrict__ out_evo, float* __restrict__ out_jnt
) {
    __shared__ float sh_rvq[20 * 64], sh_b62[20 * 20], sh_m3di[20 * 20];
    for (int i = threadIdx.x; i < 1280; i += 256) sh_rvq[i] = c_rvq_T[i];
    for (int i = threadIdx.x; i < 400; i += 256) {
        sh_b62[i] = c_b62_T[i];
        if constexpr (COMPUTE_JNT && !HAS_PROF) sh_m3di[i] = c_m3di[i];
    }
    __syncthreads();

    const int32_t warp_id = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const bool has_tbias = (t_bias_flat != nullptr);
    const bool rev = (reverse_target != 0);
    __half2* my_bnd = bnd_buf + (int64_t)warp_id * (int64_t)max_lq_stride * 2;
    const __half2 v_zero = __float2half2_rn(0.0f), v_neg = __float2half2_rn(-10000.0f);
    const __half2 v_go = __floats2half2_rn(go, go_j), v_ge = __floats2half2_rn(ge, ge_j), v_fs = __floats2half2_rn(fs, fs_j);
    const __half2 v_lge = __hmul2(__half2half2(__int2half_rn(lane)), v_ge);
    const __half2 v_lp1ge = __hmul2(__half2half2(__int2half_rn(lane + 1)), v_ge);

    while (true) {
        int32_t p = (lane == 0) ? atomicAdd(cursor, 1) : 0;
        p = __shfl_sync(0xffffffffu, p, 0);
        if (p >= P) break;

        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int32_t Lt = (int32_t)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) {
            if (lane == 0) { out_evo[p] = 0.0f; if constexpr (COMPUTE_JNT) out_jnt[p] = 0.0f; }
            continue;
        }
        __half2 v_best = v_zero;
        for (int32_t j0 = 0; j0 < Lt; j0 += 32) {
            const int32_t j = j0 + lane;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = rev ? (ts + Lt - 1 - j) : (ts + j);
                ta = t_aa_flat[tj]; t3d = (int)(t_3di_flat[tj] & 0x1F);
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            __half2 h1 = v_zero, h2 = v_zero, h3 = v_zero, h4 = v_zero;
            __half2 i1 = v_neg, i2 = v_neg, i3 = v_neg;
            __half2 bh1 = v_zero, bh2 = v_zero, bh3 = v_zero, bh4 = v_zero;
            const bool has_prev = (j0 > 0), has_next = (j0 + 32 < Lt);

            for (int32_t i = 0; i < Lq; ++i) {
                const int64_t qp = qs + i;
                float se, sj;
                _warp_sub_score<COMPUTE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qp], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qp,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, -10000.0f, se, sj
                );
                __half2 v_s = __floats2half2_rn(se, sj);
                __half2 in_h = v_zero, in_e = v_neg;
                if (has_prev && lane == 0) { const __half2* bp = my_bnd + i * 2; in_h = bp[0]; in_e = bp[1]; }

                __half2 pm = v_zero, i_cur = v_neg;
                if constexpr (QS_STEP == 1) {
                    __half2 h1_l = __shfl_up_sync(0xffffffffu, h1, 1);
                    if (lane == 0) h1_l = bh1;
                    if (i >= 1) { pm = __hmax2(pm, h1_l); i_cur = __hmax2(__hsub2(h1, v_go), __hsub2(i1, v_ge)); }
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
                __half2 M_loc = active_j ? __hmax2(v_zero, __hmax2(__hadd2(pm, v_s), i_cur)) : v_zero;
                __half2 E_0 = has_prev ? __hmax2(__hsub2(in_h, v_go), __hsub2(in_e, v_ge)) : v_neg;
                __half2 E_cur = _warp_solve_E_h2(M_loc, E_0, lane, v_go, v_ge, v_lge, v_lp1ge);
                __half2 h_cur = active_j ? __hmax2(M_loc, E_cur) : v_zero;
                v_best = __hmax2(v_best, h_cur);

                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = in_h; }
                if (has_next && lane == 31) { __half2* bp = my_bnd + i * 2; bp[0] = h_cur; bp[1] = E_cur; }
            }
            __syncwarp(0xffffffffu);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) v_best = __hmax2(v_best, __shfl_down_sync(0xffffffffu, v_best, d));
        if (lane == 0) {
            float2 res = __half22float2(v_best);
            out_evo[p] = res.x;
            if constexpr (COMPUTE_JNT) out_jnt[p] = res.y;
        }
    }
}

template <bool COMPUTE_JNT, int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(1024) fsw3_dual_cta_h2_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat, const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat, const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ bnd_buf, int32_t max_lq_stride, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, float go_j, float ge_j, float fs_j, int32_t reverse_target,
    const int8_t* __restrict__ q_3di_prof_flat,
    float* __restrict__ out_evo, float* __restrict__ out_jnt
) {
    __shared__ float sh_rvq[20 * 64], sh_b62[20 * 20], sh_m3di[20 * 20];
    __shared__ float2 sh_we[32], sh_wi[32];
    __shared__ __half2 sh_wh[32];
    __shared__ float sh_be[32], sh_bj[32];
    __shared__ int32_t sh_p;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 1280; i += 1024) sh_rvq[i] = c_rvq_T[i];
    if (tid < 400) {
        sh_b62[tid] = c_b62_T[tid];
        if constexpr (COMPUTE_JNT && !HAS_PROF) sh_m3di[tid] = c_m3di[tid];
    }
    __syncthreads();

    const bool has_tbias = (t_bias_flat != nullptr), rev = (reverse_target != 0);
    float2* my_bnd = bnd_buf + (int64_t)blockIdx.x * (int64_t)max_lq_stride * 2;
    const __half2 v_zero = __float2half2_rn(0.0f), v_neg = __float2half2_rn(-10000.0f);
    const __half2 v_go = __floats2half2_rn(go, go_j), v_ge = __floats2half2_rn(ge, ge_j), v_fs = __floats2half2_rn(fs, fs_j);
    const __half2 v_lge = __hmul2(__half2half2(__int2half_rn(lane)), v_ge);
    const __half2 v_lp1ge = __hmul2(__half2half2(__int2half_rn(lane + 1)), v_ge);

    while (true) {
        if (tid == 0) sh_p = atomicAdd(cursor, 1);
        __syncthreads();
        const int32_t p = sh_p;
        if (p >= P) break;

        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int32_t Lt = (int32_t)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) {
            if (tid == 0) { out_evo[p] = 0.0f; if constexpr (COMPUTE_JNT) out_jnt[p] = 0.0f; }
            __syncthreads();
            continue;
        }
        __half2 v_best = v_zero;
        for (int32_t j0 = 0; j0 < Lt; j0 += 1024) {
            const int32_t j = j0 + tid;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = rev ? (ts + Lt - 1 - j) : (ts + j);
                ta = t_aa_flat[tj]; t3d = (int)(t_3di_flat[tj] & 0x1F);
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            __half2 h1 = v_zero, h2 = v_zero, h3 = v_zero, h4 = v_zero;
            __half2 i1 = v_neg, i2 = v_neg, i3 = v_neg;
            __half2 bh1 = v_zero, bh2 = v_zero, bh3 = v_zero, bh4 = v_zero;
            const bool has_prev = (j0 > 0), has_next = (j0 + 1024 < Lt);

            for (int32_t i = 0; i < Lq; ++i) {
                const int64_t qp = qs + i;
                float se, sj;
                _warp_sub_score<COMPUTE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qp], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qp,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, -10000.0f, se, sj
                );
                __half2 v_s = __floats2half2_rn(se, sj);
                __half2 in_h = v_zero, in_e = v_neg;
                if (tid == 0 && has_prev) {
                    float2 hb = my_bnd[i * 2], eb = my_bnd[i * 2 + 1];
                    in_h = __floats2half2_rn(hb.x, hb.y);
                    in_e = __floats2half2_rn(eb.x, eb.y);
                }
                __half2 pm = v_zero, i_cur = v_neg;
                if constexpr (QS_STEP == 1) {
                    __half2 h1_l = __shfl_up_sync(0xffffffffu, h1, 1);
                    if (lane == 0) h1_l = bh1;
                    if (i >= 1) { pm = __hmax2(pm, h1_l); i_cur = __hmax2(__hsub2(h1, v_go), __hsub2(i1, v_ge)); }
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
                __half2 M_loc = active_j ? __hmax2(v_zero, __hmax2(__hadd2(pm, v_s), i_cur)) : v_zero;
                __half2 E0_loc = (wid == 0 && has_prev) ? __hmax2(__hsub2(in_h, v_go), __hsub2(in_e, v_ge)) : v_neg;
                __half2 E_loc = _warp_solve_E_h2(M_loc, E0_loc, lane, v_go, v_ge, v_lge, v_lp1ge);
                if (lane == 31) {
                    float2 hl = __half22float2(__hmax2(M_loc, E_loc));
                    float2 el = __half22float2(E_loc);
                    sh_we[wid] = make_float2(fmaxf(hl.x - go, el.x - ge), fmaxf(hl.y - go_j, el.y - ge_j));
                }
                __syncthreads();
                if (wid == 0) {
                    float w_ge = 32.0f * ge, w_ge_j = 32.0f * ge_j;
                    float2 c = (lane == 0) ? make_float2(-1e9f, -1e9f) : sh_we[lane - 1];
                    float px = c.x + (float)lane * w_ge, py = c.y + (float)lane * w_ge_j;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        float tx = __shfl_up_sync(0xffffffffu, px, d);
                        float ty = __shfl_up_sync(0xffffffffu, py, d);
                        if (lane >= d) { px = fmaxf(px, tx); py = fmaxf(py, ty); }
                    }
                    sh_wi[lane] = make_float2(px - (float)lane * w_ge, py - (float)lane * w_ge_j);
                }
                __syncthreads();
                __half2 E_cur = E_loc;
                if (wid > 0) {
                    float2 wv = sh_wi[wid];
                    float lg = (float)lane * ge, lg_j = (float)lane * ge_j;
                    E_cur = __hmax2(E_loc, __floats2half2_rn(fmaxf(-10000.0f, wv.x - lg), fmaxf(-10000.0f, wv.y - lg_j)));
                }
                __half2 h_cur = active_j ? __hmax2(M_loc, E_cur) : v_zero;
                v_best = __hmax2(v_best, h_cur);
                if (lane == 31) sh_wh[wid] = h_cur;
                __syncthreads();
                __half2 next_bh = (wid == 0) ? in_h : sh_wh[wid - 1];
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = next_bh; }
                if (has_next && tid == 1023) { my_bnd[i * 2] = __half22float2(h_cur); my_bnd[i * 2 + 1] = __half22float2(E_cur); }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) v_best = __hmax2(v_best, __shfl_down_sync(0xffffffffu, v_best, d));
        if (lane == 0) { float2 r = __half22float2(v_best); sh_be[wid] = r.x; sh_bj[wid] = r.y; }
        __syncthreads();
        if (wid == 0) {
            float be = sh_be[lane], bj = sh_bj[lane];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                be = fmaxf(be, __shfl_down_sync(0xffffffffu, be, d));
                bj = fmaxf(bj, __shfl_down_sync(0xffffffffu, bj, d));
            }
            if (lane == 0) { out_evo[p] = be; if constexpr (COMPUTE_JNT) out_jnt[p] = bj; }
        }
        __syncthreads();
    }
}

// =============================================================================
// 2. EXACT FP32 3-STATE GOTOH TRACEBACK: CHECKPOINTED WARP + CHECKPOINTED CTA-1024
// =============================================================================
template <int QS_STEP, bool FLAT_ROW>
__device__ __forceinline__ int _walk_bt_block(
    const uint8_t* __restrict__ my_bt, int32_t max_lq_stride, int32_t blk_j0,
    const uint8_t* __restrict__ q_aa, const uint8_t* __restrict__ t_aa,
    int32_t& ci, int32_t& cj, int32_t& state,
    int32_t& q_start, int32_t& t_start,
    int32_t& alen, int32_t& n_id, int32_t& n_mm, int32_t& n_go, int32_t& n_fs
) {
    while (ci >= 0 && cj >= blk_j0) {
        int32_t lj = cj - blk_j0;
        uint8_t packed = FLAT_ROW
            ? my_bt[(int64_t)ci * 1024 + lj]
            : my_bt[((int64_t)(lj >> 5) * (int64_t)max_lq_stride + ci) * 32 + (lj & 31)];
        if (state == 0) {
            uint8_t code = packed & 0x07;
            if (code == 0) return 1;
            if (code <= 3) {
                q_start = ci; t_start = cj; ++alen;
                if (q_aa[ci] == t_aa[cj] && q_aa[ci] < 20) ++n_id; else ++n_mm;
                if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                int32_t step_i = (code == 1) ? QS_STEP : ((code == 2) ? 2 : 4);
                if (ci < step_i || cj == 0) return 1;
                ci -= step_i; --cj;
            } else if (code == 4) { ++n_go; state = 4; }
            else { ++n_go; state = 5; }
        } else if (state == 4) {
            q_start = ci; t_start = cj; ++alen;
            bool keep_e = (packed & 0x08) != 0;
            if (cj == 0) return 1;
            --cj; state = keep_e ? 4 : 0;
        } else {
            q_start = ci; t_start = cj; ++alen;
            bool keep_i = (packed & 0x10) != 0;
            if (ci < QS_STEP) return 1;
            ci -= QS_STEP; state = keep_i ? 5 : 0;
        }
    }
    return (ci < 0 || cj < 0) ? 1 : 0;
}

template <bool USE_JNT, int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(256, 4) fsw3_traceback_warp_ckpt_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat, const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat, const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ bnd_buf, float2* __restrict__ ckpt_buf, uint8_t* __restrict__ bt_buf,
    int32_t max_lq_stride, int32_t s_chk_strips, int32_t max_ckpts, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, const int8_t* __restrict__ q_3di_prof_flat,
    int32_t* __restrict__ out_tb
) {
    __shared__ float sh_rvq[20 * 64], sh_b62[20 * 20], sh_m3di[20 * 20];
    for (int i = threadIdx.x; i < 1280; i += 256) sh_rvq[i] = c_rvq_T[i];
    for (int i = threadIdx.x; i < 400; i += 256) {
        sh_b62[i] = c_b62_T[i];
        if constexpr (USE_JNT && !HAS_PROF) sh_m3di[i] = c_m3di[i];
    }
    __syncthreads();

    const int32_t warp_id = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t s_chk = s_chk_strips << 5;
    const bool has_tbias = (t_bias_flat != nullptr);
    float2* my_bnd = bnd_buf + (int64_t)warp_id * (int64_t)max_lq_stride;
    float2* my_ckpt = ckpt_buf + (int64_t)warp_id * (int64_t)max_ckpts * (int64_t)max_lq_stride;
    uint8_t* my_bt = bt_buf + (int64_t)warp_id * (int64_t)s_chk_strips * (int64_t)max_lq_stride * 32;
    const float NEG_INF = -1e9f, lane_ge = (float)lane * ge, lp1_ge = (float)(lane + 1) * ge;

    while (true) {
        int32_t p = (lane == 0) ? atomicAdd(cursor, 1) : 0;
        p = __shfl_sync(0xffffffffu, p, 0);
        if (p >= P) break;

        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int32_t Lt = (int32_t)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) { if (lane < 9) out_tb[(int64_t)p * 9 + lane] = 0; continue; }

        const bool single_pass = (Lt <= s_chk);
        float best_h = 0.0f;
        int32_t best_i = 0, best_j = 0;

        for (int32_t j0 = 0; j0 < Lt; j0 += 32) {
            const int32_t strip = j0 >> 5, j = j0 + lane;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0; float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = ts + j;
                ta = t_aa_flat[tj]; t3d = (int)(t_3di_flat[tj] & 0x1F);
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            float h1 = 0, h2 = 0, h3 = 0, h4 = 0, i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
            float bh1 = 0, bh2 = 0, bh3 = 0, bh4 = 0;
            const bool has_prev = (j0 > 0), has_next = (j0 + 32 < Lt);
            const bool save_ckpt = (!single_pass) && has_next && ((strip % s_chk_strips) == s_chk_strips - 1);
            float2* ck_dst = save_ckpt ? (my_ckpt + (int64_t)(strip / s_chk_strips) * max_lq_stride) : nullptr;
            uint8_t* bt_strip = my_bt + (int64_t)strip * max_lq_stride * 32;

            for (int32_t i = 0; i < Lq; ++i) {
                float se, sj;
                _warp_sub_score<USE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qs + i], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qs + i,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, NEG_INF, se, sj
                );
                float s_ij = USE_JNT ? sj : se;
                float in_h = 0.0f, in_e = NEG_INF;
                if (has_prev && lane == 0) { float2 bp = my_bnd[i]; in_h = bp.x; in_e = bp.y; }

                float prev_m = 0.0f, i_cur = NEG_INF; uint8_t m_src = 1, i_ext = 0;
                if constexpr (QS_STEP == 1) {
                    float h1_l = __shfl_up_sync(0xffffffffu, h1, 1); if (lane == 0) h1_l = bh1;
                    if (i >= 1 && h1_l > prev_m) { prev_m = h1_l; m_src = 1; }
                    if (i >= 1) { float io = h1 - go, ie = i1 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                } else {
                    float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3 && h3_l > prev_m) { prev_m = h3_l; m_src = 1; }
                    if (i >= 2 && (h2_l - fs) > prev_m) { prev_m = h2_l - fs; m_src = 2; }
                    if (i >= 4 && (h4_l - fs) > prev_m) { prev_m = h4_l - fs; m_src = 3; }
                    if (i >= 3) { float io = h3 - go, ie = i3 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                }
                float m_val = prev_m + s_ij;
                float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                float E_0 = has_prev ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                float E_cur = _warp_solve_E_f32(M_loc, E_0, lane, go, ge, lane_ge, lp1_ge);
                float h_cur = 0.0f; uint8_t code = 0;
                if (active_j) {
                    if (m_val > h_cur) { h_cur = m_val; code = m_src; }
                    if (E_cur > h_cur) { h_cur = E_cur; code = 4; }
                    if (i_cur > h_cur) { h_cur = i_cur; code = 5; }
                }
                if (single_pass) {
                    float H_l = __shfl_up_sync(0xffffffffu, h_cur, 1);
                    float E_l = __shfl_up_sync(0xffffffffu, E_cur, 1);
                    if (lane == 0) { H_l = in_h; E_l = in_e; }
                    if (active_j) bt_strip[(int64_t)i * 32 + lane] = code | (((E_l - ge) > (H_l - go)) ? 0x08 : 0x00) | i_ext;
                }
                if (active_j && (h_cur > best_h || (h_cur == best_h && h_cur > 0.0f && (i < best_i || (i == best_i && j < best_j))))) {
                    best_h = h_cur; best_i = i; best_j = j;
                }
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = in_h; }
                if (has_next && lane == 31) {
                    float2 ov = make_float2(h_cur, E_cur);
                    my_bnd[i] = ov;
                    if (save_ckpt) ck_dst[i] = ov;
                }
            }
            __syncwarp(0xffffffffu);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float oh = __shfl_down_sync(0xffffffffu, best_h, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d), oj = __shfl_down_sync(0xffffffffu, best_j, d);
            if (oh > best_h || (oh == best_h && oh > 0.0f && (oi < best_i || (oi == best_i && oj < best_j)))) {
                best_h = oh; best_i = oi; best_j = oj;
            }
        }
        best_h = __shfl_sync(0xffffffffu, best_h, 0);
        best_i = __shfl_sync(0xffffffffu, best_i, 0);
        best_j = __shfl_sync(0xffffffffu, best_j, 0);
        if (best_h <= 0.0f) { if (lane < 9) out_tb[(int64_t)p * 9 + lane] = 0; continue; }

        int32_t ci = best_i, cj = best_j, q_end = best_i, t_end = best_j, q_start = best_i, t_start = best_j;
        int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
        const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* t_aa = t_aa_flat + ts;

        if (single_pass) {
            if (lane == 0) _walk_bt_block<QS_STEP, false>(my_bt, max_lq_stride, 0, q_aa, t_aa, ci, cj, state, q_start, t_start, alen, n_id, n_mm, n_go, n_fs);
        } else {
            int done = 0; int32_t cur_blk = cj / s_chk;
            while (!done) {
                const int32_t blk_j0 = cur_blk * s_chk, blk_je = min(Lt, cj + 1), n_rows = ci + 1;
                const float2* ck_src = (cur_blk > 0) ? (my_ckpt + (int64_t)(cur_blk - 1) * max_lq_stride) : nullptr;
                for (int32_t j0 = blk_j0; j0 < blk_je; j0 += 32) {
                    const int32_t ls = (j0 - blk_j0) >> 5, j = j0 + lane;
                    const bool active_j = (j < blk_je);
                    int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0; float t_bi = 0.0f;
                    if (active_j) {
                        const int64_t tj = ts + j;
                        ta = t_aa_flat[tj]; t3d = (int)(t_3di_flat[tj] & 0x1F);
                        uint16_t rc = t_rvq_flat[tj];
                        r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                        if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
                    }
                    const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
                    float h1 = 0, h2 = 0, h3 = 0, h4 = 0, i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
                    float bh1 = 0, bh2 = 0, bh3 = 0, bh4 = 0;
                    const bool has_prev = (j0 > 0), read_ck = (j0 == blk_j0) && (cur_blk > 0), has_next = (j0 + 32 < blk_je);
                    uint8_t* bt_strip = my_bt + (int64_t)ls * max_lq_stride * 32;
                    for (int32_t i = 0; i < n_rows; ++i) {
                        float se, sj;
                        _warp_sub_score<USE_JNT, HAS_PROF>(
                            lane, q_aa_flat[qs + i], active_j, ta_valid, ta_stop,
                            ta, t3d, r0, r1, r2, r3, t_bi, qs + i,
                            q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                            sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, NEG_INF, se, sj
                        );
                        float s_ij = USE_JNT ? sj : se;
                        float in_h = 0.0f, in_e = NEG_INF;
                        if (has_prev && lane == 0) { float2 bp = read_ck ? ck_src[i] : my_bnd[i]; in_h = bp.x; in_e = bp.y; }
                        float prev_m = 0.0f, i_cur = NEG_INF; uint8_t m_src = 1, i_ext = 0;
                        if constexpr (QS_STEP == 1) {
                            float h1_l = __shfl_up_sync(0xffffffffu, h1, 1); if (lane == 0) h1_l = bh1;
                            if (i >= 1 && h1_l > prev_m) { prev_m = h1_l; m_src = 1; }
                            if (i >= 1) { float io = h1 - go, ie = i1 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                        } else {
                            float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                            float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                            float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                            if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                            if (i >= 3 && h3_l > prev_m) { prev_m = h3_l; m_src = 1; }
                            if (i >= 2 && (h2_l - fs) > prev_m) { prev_m = h2_l - fs; m_src = 2; }
                            if (i >= 4 && (h4_l - fs) > prev_m) { prev_m = h4_l - fs; m_src = 3; }
                            if (i >= 3) { float io = h3 - go, ie = i3 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                        }
                        float m_val = prev_m + s_ij;
                        float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                        float E_0 = has_prev ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                        float E_cur = _warp_solve_E_f32(M_loc, E_0, lane, go, ge, lane_ge, lp1_ge);
                        float h_cur = 0.0f; uint8_t code = 0;
                        if (active_j) {
                            if (m_val > h_cur) { h_cur = m_val; code = m_src; }
                            if (E_cur > h_cur) { h_cur = E_cur; code = 4; }
                            if (i_cur > h_cur) { h_cur = i_cur; code = 5; }
                        }
                        float H_l = __shfl_up_sync(0xffffffffu, h_cur, 1);
                        float E_l = __shfl_up_sync(0xffffffffu, E_cur, 1);
                        if (lane == 0) { H_l = in_h; E_l = in_e; }
                        if (active_j) bt_strip[(int64_t)i * 32 + lane] = code | (((E_l - ge) > (H_l - go)) ? 0x08 : 0x00) | i_ext;
                        h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                        i3 = i2; i2 = i1; i1 = i_cur;
                        if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = in_h; }
                        if (has_next && lane == 31) my_bnd[i] = make_float2(h_cur, E_cur);
                    }
                    __syncwarp(0xffffffffu);
                }
                if (lane == 0) done = _walk_bt_block<QS_STEP, false>(my_bt, max_lq_stride, blk_j0, q_aa, t_aa, ci, cj, state, q_start, t_start, alen, n_id, n_mm, n_go, n_fs);
                done = __shfl_sync(0xffffffffu, done, 0);
                ci = __shfl_sync(0xffffffffu, ci, 0);
                cj = __shfl_sync(0xffffffffu, cj, 0);
                --cur_blk;
            }
        }
        if (lane == 0) {
            int32_t* row = out_tb + (int64_t)p * 9;
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;
        }
        __syncwarp(0xffffffffu);
    }
}

// 1024-thread (32-warp) cooperative-CTA exact fp32 checkpointed traceback for long targets (1024 cols/strip!)
template <bool USE_JNT, int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(1024) fsw3_traceback_cta_ckpt_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat, const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat, const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ ckpt_buf,  // (n_blocks, max_ckpts, max_lq_stride)
    uint8_t* __restrict__ bt_buf,   // (n_blocks, max_lq_stride, 1024)
    int32_t max_lq_stride, int32_t max_ckpts, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, const int8_t* __restrict__ q_3di_prof_flat,
    int32_t* __restrict__ out_tb
) {
    __shared__ float sh_rvq[20 * 64], sh_b62[20 * 20], sh_m3di[20 * 20];
    __shared__ double sh_we[32], sh_wi[32];
    __shared__ float sh_wh[32], sh_wef[32], sh_bh[32];
    __shared__ int32_t sh_bi[32], sh_bj[32], sh_ctrl[4]; // [0]=p/done, [1]=ci, [2]=cj, [3]=0

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 1280; i += 1024) sh_rvq[i] = c_rvq_T[i];
    if (tid < 400) {
        sh_b62[tid] = c_b62_T[tid];
        if constexpr (USE_JNT && !HAS_PROF) sh_m3di[tid] = c_m3di[tid];
    }
    __syncthreads();

    const bool has_tbias = (t_bias_flat != nullptr);
    float2* my_ckpt = ckpt_buf + (int64_t)blockIdx.x * (int64_t)max_ckpts * max_lq_stride;
    uint8_t* my_bt = bt_buf + (int64_t)blockIdx.x * (int64_t)max_lq_stride * 1024;
    const float NEG_INF = -1e9f, lane_ge = (float)lane * ge, lp1_ge = (float)(lane + 1) * ge;

    while (true) {
        if (tid == 0) sh_ctrl[0] = atomicAdd(cursor, 1);
        __syncthreads();
        const int32_t p = sh_ctrl[0];
        if (p >= P) break;

        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int32_t Lt = (int32_t)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) {
            if (tid < 9) out_tb[(int64_t)p * 9 + tid] = 0;
            __syncthreads(); continue;
        }

        // Pass 1: 1024 cols/strip, store (H, E) checkpoint after every strip!
        float best_h = 0.0f; int32_t best_i = 0, best_j = 0;
        const int32_t n_strips = (Lt + 1023) >> 10;
        for (int32_t st = 0; st < n_strips; ++st) {
            const int32_t j0 = st << 10, j = j0 + tid;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0; float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = ts + j;
                ta = t_aa_flat[tj]; t3d = (int)(t_3di_flat[tj] & 0x1F);
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            float h1 = 0, h2 = 0, h3 = 0, h4 = 0, i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
            float bh1 = 0, bh2 = 0, bh3 = 0, bh4 = 0;
            const bool has_prev = (st > 0), has_next = (st + 1 < n_strips);
            const float2* ck_in = has_prev ? (my_ckpt + (int64_t)(st - 1) * max_lq_stride) : nullptr;
            float2* ck_out = has_next ? (my_ckpt + (int64_t)st * max_lq_stride) : nullptr;

            for (int32_t i = 0; i < Lq; ++i) {
                float se, sj;
                _warp_sub_score<USE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qs + i], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qs + i,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, NEG_INF, se, sj
                );
                float s_ij = USE_JNT ? sj : se;
                float in_h = 0.0f, in_e = NEG_INF;
                if (tid == 0 && has_prev) { float2 bp = ck_in[i]; in_h = bp.x; in_e = bp.y; }

                float prev_m = 0.0f, i_cur = NEG_INF;
                if constexpr (QS_STEP == 1) {
                    float h1_l = __shfl_up_sync(0xffffffffu, h1, 1); if (lane == 0) h1_l = bh1;
                    if (i >= 1) { prev_m = fmaxf(0.0f, h1_l); i_cur = fmaxf(h1 - go, i1 - ge); }
                } else {
                    float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3) prev_m = fmaxf(prev_m, h3_l);
                    if (i >= 2) prev_m = fmaxf(prev_m, h2_l - fs);
                    if (i >= 4) prev_m = fmaxf(prev_m, h4_l - fs);
                    if (i >= 3) i_cur = fmaxf(h3 - go, i3 - ge);
                }
                float m_val = prev_m + s_ij;
                float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                float E0_loc = (wid == 0 && has_prev) ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                float E_loc = _warp_solve_E_f32(M_loc, E0_loc, lane, go, ge, lane_ge, lp1_ge);
                if (lane == 31) sh_we[wid] = fmax((double)fmaxf(M_loc, E_loc) - (double)go, (double)E_loc - (double)ge);
                __syncthreads();
                if (wid == 0) {
                    double w_ge = 32.0 * (double)ge;
                    double c = (lane == 0) ? -1e9 : sh_we[lane - 1];
                    double px = c + (double)lane * w_ge;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        double tx = __shfl_up_sync(0xffffffffu, px, d);
                        if (lane >= d) px = fmax(px, tx);
                    }
                    sh_wi[lane] = px - (double)lane * w_ge;
                }
                __syncthreads();
                float E_cur = (wid > 0) ? fmaxf(E_loc, (float)(sh_wi[wid] - (double)lane * (double)ge)) : E_loc;
                float h_cur = active_j ? fmaxf(M_loc, E_cur) : 0.0f;
                if (active_j && (h_cur > best_h || (h_cur == best_h && h_cur > 0.0f && (i < best_i || (i == best_i && j < best_j))))) {
                    best_h = h_cur; best_i = i; best_j = j;
                }
                if (lane == 31) sh_wh[wid] = h_cur;
                __syncthreads();
                float next_bh = (wid == 0) ? in_h : sh_wh[wid - 1];
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = next_bh; }
                if (has_next && tid == 1023) ck_out[i] = make_float2(h_cur, E_cur);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float oh = __shfl_down_sync(0xffffffffu, best_h, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d), oj = __shfl_down_sync(0xffffffffu, best_j, d);
            if (oh > best_h || (oh == best_h && oh > 0.0f && (oi < best_i || (oi == best_i && oj < best_j)))) {
                best_h = oh; best_i = oi; best_j = oj;
            }
        }
        if (lane == 0) { sh_bh[wid] = best_h; sh_bi[wid] = best_i; sh_bj[wid] = best_j; }
        __syncthreads();
        if (wid == 0) {
            float bh = sh_bh[lane]; int32_t bi = sh_bi[lane], bj = sh_bj[lane];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                float oh = __shfl_down_sync(0xffffffffu, bh, d);
                int32_t oi = __shfl_down_sync(0xffffffffu, bi, d), oj = __shfl_down_sync(0xffffffffu, bj, d);
                if (oh > bh || (oh == bh && oh > 0.0f && (oi < bi || (oi == bi && oj < bj)))) { bh = oh; bi = oi; bj = oj; }
            }
            if (lane == 0) { sh_bh[0] = bh; sh_ctrl[1] = bi; sh_ctrl[2] = bj; sh_ctrl[0] = (bh <= 0.0f) ? 1 : 0; }
        }
        __syncthreads();
        if (sh_ctrl[0]) { if (tid < 9) out_tb[(int64_t)p * 9 + tid] = 0; __syncthreads(); continue; }

        int32_t ci = sh_ctrl[1], cj = sh_ctrl[2];
        int32_t q_end = ci, t_end = cj, q_start = ci, t_start = cj;
        int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
        const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* t_aa = t_aa_flat + ts;
        int32_t cur_st = cj >> 10;

        // Pass 2: replay only the 1024-col strips touched by the optimal alignment!
        while (!sh_ctrl[0]) {
            const int32_t blk_j0 = cur_st << 10, blk_je = min(Lt, cj + 1), n_rows = ci + 1;
            const int32_t j = blk_j0 + tid;
            const bool active_j = (j < blk_je);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0; float t_bi = 0.0f;
            if (active_j) {
                const int64_t tj = ts + j;
                ta = t_aa_flat[tj]; t3d = (int)(t_3di_flat[tj] & 0x1F);
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            float h1 = 0, h2 = 0, h3 = 0, h4 = 0, i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
            float bh1 = 0, bh2 = 0, bh3 = 0, bh4 = 0;
            const bool has_prev = (cur_st > 0);
            const float2* ck_in = has_prev ? (my_ckpt + (int64_t)(cur_st - 1) * max_lq_stride) : nullptr;

            for (int32_t i = 0; i < n_rows; ++i) {
                float se, sj;
                _warp_sub_score<USE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qs + i], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qs + i,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, NEG_INF, se, sj
                );
                float s_ij = USE_JNT ? sj : se;
                float in_h = 0.0f, in_e = NEG_INF;
                if (tid == 0 && has_prev) { float2 bp = ck_in[i]; in_h = bp.x; in_e = bp.y; }
                float prev_m = 0.0f, i_cur = NEG_INF; uint8_t m_src = 1, i_ext = 0;
                if constexpr (QS_STEP == 1) {
                    float h1_l = __shfl_up_sync(0xffffffffu, h1, 1); if (lane == 0) h1_l = bh1;
                    if (i >= 1 && h1_l > prev_m) { prev_m = h1_l; m_src = 1; }
                    if (i >= 1) { float io = h1 - go, ie = i1 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                } else {
                    float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3 && h3_l > prev_m) { prev_m = h3_l; m_src = 1; }
                    if (i >= 2 && (h2_l - fs) > prev_m) { prev_m = h2_l - fs; m_src = 2; }
                    if (i >= 4 && (h4_l - fs) > prev_m) { prev_m = h4_l - fs; m_src = 3; }
                    if (i >= 3) { float io = h3 - go, ie = i3 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                }
                float m_val = prev_m + s_ij;
                float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                float E0_loc = (wid == 0 && has_prev) ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                float E_loc = _warp_solve_E_f32(M_loc, E0_loc, lane, go, ge, lane_ge, lp1_ge);
                if (lane == 31) sh_we[wid] = fmax((double)fmaxf(M_loc, E_loc) - (double)go, (double)E_loc - (double)ge);
                __syncthreads();
                if (wid == 0) {
                    double w_ge = 32.0 * (double)ge;
                    double c = (lane == 0) ? -1e9 : sh_we[lane - 1];
                    double px = c + (double)lane * w_ge;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        double tx = __shfl_up_sync(0xffffffffu, px, d);
                        if (lane >= d) px = fmax(px, tx);
                    }
                    sh_wi[lane] = px - (double)lane * w_ge;
                }
                __syncthreads();
                float E_cur = (wid > 0) ? fmaxf(E_loc, (float)(sh_wi[wid] - (double)lane * (double)ge)) : E_loc;
                float h_cur = 0.0f; uint8_t code = 0;
                if (active_j) {
                    if (m_val > h_cur) { h_cur = m_val; code = m_src; }
                    if (E_cur > h_cur) { h_cur = E_cur; code = 4; }
                    if (i_cur > h_cur) { h_cur = i_cur; code = 5; }
                }
                if (lane == 31) { sh_wh[wid] = h_cur; sh_wef[wid] = E_cur; }
                __syncthreads();
                float H_l = __shfl_up_sync(0xffffffffu, h_cur, 1);
                float E_l = __shfl_up_sync(0xffffffffu, E_cur, 1);
                if (lane == 0) { H_l = (wid == 0) ? in_h : sh_wh[wid - 1]; E_l = (wid == 0) ? in_e : sh_wef[wid - 1]; }
                if (active_j) my_bt[(int64_t)i * 1024 + tid] = code | (((E_l - ge) > (H_l - go)) ? 0x08 : 0x00) | i_ext;
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = H_l; }
            }
            __syncthreads();
            if (tid == 0) {
                sh_ctrl[0] = _walk_bt_block<QS_STEP, true>(my_bt, max_lq_stride, blk_j0, q_aa, t_aa, ci, cj, state, q_start, t_start, alen, n_id, n_mm, n_go, n_fs);
                sh_ctrl[1] = ci; sh_ctrl[2] = cj;
            }
            __syncthreads();
            ci = sh_ctrl[1]; cj = sh_ctrl[2]; --cur_st;
        }
        if (tid == 0) {
            int32_t* row = out_tb + (int64_t)p * 9;
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;
        }
        __syncthreads();
    }
}

// =============================================================================
// 3. MULTI-CTA L2-RESIDENT PACKED-TARGET DUAL-ALPHABET PREFILTER (EXACT PARITY)
// =============================================================================
struct SeedTask { int64_t ls; int32_t pos; uint16_t len; uint8_t tbl; uint8_t pad; };
struct TblPtrs { const int64_t* ind[6]; const uint32_t* pt[6]; const uint32_t* pp[6]; };

__device__ __forceinline__ uint32_t _f2u_pos(float f) { return (f <= 0.0f) ? 0u : __float_as_uint(f); }
__device__ __forceinline__ int _score_bucket_log256(float sc) {
    int b = (int)(log2f(1.0f + fmaxf(0.0f, sc)) * 20.0f);
    return (b < 0) ? 0 : ((b > 255) ? 255 : b);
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
        const int8_t OFF[4][8] = {{0,1,2,3,4,5,6,7},{0,1,3,4,5,6,7,8},{0,1,2,4,5,6,7,8},{0,1,3,5,6,7,8,9}};
        if (pos + (int32_t)OFF[tbl][w_m11 - 1] * q_step >= q_len) return -1;
        uint64_t key = 0;
        for (int32_t c = 0; c < w_m11; ++c) {
            uint8_t a = q_aa[pos + (int32_t)OFF[tbl][c] * q_step];
            if (a >= 20) return -1;
            key = key * 11ULL + (uint64_t)sh_m11[a];
        }
        if (w_m11 == 6 && n_m11_keys == 1771561) return (int32_t)key;
        return (int32_t)_gpu_hash_seed_u64(key ^ ((uint64_t)tbl * 0x517cc1b727220a95ULL), (uint32_t)n_m11_keys);
    } else {
        const int8_t OFF3[2][6] = {{0,1,2,3,4,5},{0,1,3,4,5,6}};
        int t3 = tbl - 4;
        if (pos + (int32_t)OFF3[t3][w_3di - 1] * q_step >= q_len) return -1;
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

__global__ void pack_target_u32_kernel(
    int64_t N, const uint8_t* __restrict__ t_aa, const uint8_t* __restrict__ t_3di,
    const uint8_t* __restrict__ t_bias, uint32_t* __restrict__ out
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = (uint32_t)t_aa[i] | ((uint32_t)(t_3di[i] & 0x1F) << 8) | ((t_bias != nullptr ? (uint32_t)t_bias[i] : 0u) << 16);
    }
}

__global__ void pref_prep_tasks_kernel(
    int32_t w_base, int32_t s_win,
    const int32_t* __restrict__ wq, const int32_t* __restrict__ wo, const int32_t* __restrict__ wl,
    const int64_t* __restrict__ qo, const uint8_t* __restrict__ qa_f, const uint8_t* __restrict__ q3_f,
    const uint8_t* __restrict__ aa2m11, TblPtrs tp,
    int32_t max_df, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_step,
    int32_t chunk_sz, int32_t max_tpw,
    SeedTask* __restrict__ tasks, int32_t* __restrict__ n_tasks, int32_t* __restrict__ cursors,
    int32_t* __restrict__ g_hist, int32_t* __restrict__ g_nfin, int32_t* __restrict__ d_overflow
) {
    int32_t sw = blockIdx.x;
    if (sw >= s_win) return;
    __shared__ uint8_t sh_m11[22];
    if (threadIdx.x < 22) sh_m11[threadIdx.x] = aa2m11[threadIdx.x];
    if (threadIdx.x == 0) { n_tasks[sw] = 0; cursors[sw * 2] = 0; cursors[sw * 2 + 1] = 0; g_nfin[sw] = 0; }
    g_hist[sw * 256 + threadIdx.x] = 0;
    __syncthreads();

    int32_t wi = w_base + sw;
    int64_t qs = qo[wq[wi]] + wo[wi];
    int32_t q_len = wl[wi];
    const uint8_t* qa = qa_f + qs; const uint8_t* q3 = q3_f + qs;
    SeedTask* mt = tasks + (int64_t)sw * max_tpw;

    for (int tbl = 0; tbl < 6; ++tbl) {
        if (tbl < 4 && !use_aa) continue;
        if (tbl >= 4 && !use_3di) continue;
        const int64_t* indp = tp.ind[tbl];
        for (int32_t pos = threadIdx.x; pos < q_len; pos += 256) {
            int32_t key = _compute_seed_key(tbl, pos, q_len, q_step, qa, q3, sh_m11, w_m11, n_m11, w_3di, n_3di);
            if (key >= 0) {
                int64_t ls = indp[key], le = indp[key + 1], df = le - ls;
                if (df > 0 && df <= max_df) {
                    int32_t nc = (int32_t)((df + chunk_sz - 1) / chunk_sz);
                    int32_t base = atomicAdd(&n_tasks[sw], nc);
                    if (base + nc > max_tpw) {
                        atomicMax(d_overflow, base + nc);
                    } else {
                        for (int32_t c = 0; c < nc; ++c) {
                            int32_t off = c * chunk_sz;
                            mt[base + c] = {ls + off, pos, (uint16_t)min((int64_t)chunk_sz, df - off), (uint8_t)tbl, 0};
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ float _gpu_ungapped_packed(
    const float* __restrict__ sh_b62, const float* __restrict__ sh_m3di,
    const uint8_t* __restrict__ qa_w, const uint8_t* __restrict__ q3_w,
    const float* __restrict__ qal_w, const float* __restrict__ qbi_w,
    int32_t q_len, int32_t q_pos, int32_t q_step,
    const uint32_t* __restrict__ tp32, int64_t ts, int32_t t_len, int32_t t_pos, bool has_tbias
) {
    float ble = 0.0f, sce = 0.0f, blj = 0.0f, scj = 0.0f;
    int32_t qi = q_pos, tj = t_pos;
    while (qi >= 0 && tj >= 0) {
        int qa = qa_w[qi];
        uint32_t v = __ldcs(&tp32[ts + tj]);
        int ta = v & 255, t3 = (v >> 8) & 31, tb = (v >> 16) & 255;
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = sh_b62[qa * 20 + ta];
            float al = qal_w[qi];
            if (al > 0.0f) {
                float bv = has_tbias ? (0.5f * (qbi_w[qi] + (float)tb * 0.02f)) : qbi_w[qi];
                sj = (1.0f - al) * se + al * (sh_m3di[(int)(q3_w[qi] & 0x1F) * 20 + t3] - bv);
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
        int qa = qa_w[qi];
        uint32_t v = __ldcs(&tp32[ts + tj]);
        int ta = v & 255, t3 = (v >> 8) & 31, tb = (v >> 16) & 255;
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = sh_b62[qa * 20 + ta];
            float al = qal_w[qi];
            if (al > 0.0f) {
                float bv = has_tbias ? (0.5f * (qbi_w[qi] + (float)tb * 0.02f)) : qbi_w[qi];
                sj = (1.0f - al) * se + al * (sh_m3di[(int)(q3_w[qi] & 0x1F) * 20 + t3] - bv);
            } else sj = se;
        }
        sce += se; scj += sj;
        if (sce > bre) bre = sce;
        if (scj > brj) brj = scj;
        if ((bre - sce > 5.5f) && (brj - scj > 5.5f)) break;
        qi += q_step; ++tj;
    }
    return fmaxf(ble + bre, blj + brj);
}

template <int PASS>
__global__ void __launch_bounds__(256, 4) pref_pass_multi_kernel(
    int32_t w_base, int32_t s_win, int32_t g_ctas,
    const int32_t* __restrict__ wq, const int32_t* __restrict__ wo, const int32_t* __restrict__ wl,
    const int64_t* __restrict__ qo, const uint8_t* __restrict__ qa_f, const uint8_t* __restrict__ q3_f,
    const float* __restrict__ qal_f, const float* __restrict__ qbi_f,
    const int64_t* __restrict__ t_offsets, const uint32_t* __restrict__ tp32,
    TblPtrs tp, int32_t n_targets, int32_t q_step, int32_t has_tbias,
    const SeedTask* __restrict__ tasks, const int32_t* __restrict__ n_tasks,
    int32_t max_tpw, int32_t* __restrict__ cursors,
    uint64_t* __restrict__ scratch_b1, uint32_t* __restrict__ scratch_b2
) {
    int32_t sw = blockIdx.x / g_ctas;
    if (sw >= s_win) return;
    int32_t nt_w = n_tasks[sw];
    if (nt_w <= 0 || nt_w > max_tpw) return;

    __shared__ float sh_b62[400], sh_m3di[400];
    __shared__ uint8_t sh_qa[1088], sh_q3[1088];
    __shared__ float sh_qal[1088], sh_qbi[1088];

    int32_t wi = w_base + sw;
    int64_t qs = qo[wq[wi]] + wo[wi];
    int32_t q_len = wl[wi];
    const bool q_in_smem = (q_len <= 1088);
    for (int i = threadIdx.x; i < 400; i += 256) { sh_b62[i] = c_b62_T[i]; sh_m3di[i] = c_m3di[i]; }
    if (q_in_smem) {
        for (int i = threadIdx.x; i < q_len; i += 256) {
            sh_qa[i] = qa_f[qs + i]; sh_q3[i] = q3_f[qs + i]; sh_qal[i] = qal_f[qs + i]; sh_qbi[i] = qbi_f[qs + i];
        }
    }
    __syncthreads();

    const uint8_t* qa = q_in_smem ? sh_qa : (qa_f + qs);
    const uint8_t* q3 = q_in_smem ? sh_q3 : (q3_f + qs);
    const float* qal = q_in_smem ? sh_qal : (qal_f + qs);
    const float* qbi = q_in_smem ? sh_qbi : (qbi_f + qs);
    const SeedTask* mt = tasks + (int64_t)sw * max_tpw;
    int32_t* my_cur = cursors + sw * 2 + PASS;
    uint64_t* s_b1 = scratch_b1 + (int64_t)sw * n_targets;
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    const int lane = threadIdx.x & 31;
    const bool htb = (has_tbias != 0);

    while (true) {
        int32_t ti_idx = (lane == 0) ? atomicAdd(my_cur, 1) : 0;
        ti_idx = __shfl_sync(0xffffffffu, ti_idx, 0);
        if (ti_idx >= nt_w) break;
        SeedTask st = mt[ti_idx];
        const uint32_t* pt_arr = tp.pt[st.tbl] + st.ls;
        const uint32_t* pp_arr = tp.pp[st.tbl] + st.ls;
        int32_t pos = st.pos, ln = (int32_t)st.len;

        for (int32_t off = lane; off < ln; off += 32) {
            int32_t t_id = (int32_t)__ldcs(&pt_arr[off]);
            int32_t tpos = (int32_t)__ldcs(&pp_arr[off]);
            int32_t diag = (q_step == 1) ? (pos - tpos) : (pos - 3 * tpos);
            if constexpr (PASS == 0) {
                int64_t ts = __ldg(&t_offsets[t_id]), te = __ldg(&t_offsets[t_id + 1]);
                float u = _gpu_ungapped_packed(sh_b62, sh_m3di, qa, q3, qal, qbi, q_len, pos, q_step, tp32, ts, (int32_t)(te - ts), tpos, htb);
                if (u >= 2.0f) {
                    uint64_t pack = ((uint64_t)_f2u_pos(u) << 32) | (uint64_t)(uint32_t)(diag + 0x40000000);
                    atomicMax((unsigned long long*)&s_b1[t_id], (unsigned long long)pack);
                }
            } else {
                uint64_t b1p = s_b1[t_id];
                if (b1p == 0ULL || __uint_as_float((uint32_t)(b1p >> 32)) < 2.8f) continue;
                int32_t d1 = (int32_t)(b1p & 0xffffffffULL) - 0x40000000;
                int32_t dd = abs(diag - d1);
                if (q_step == 1) { if (dd <= 3 || dd > 60) continue; }
                else { if (dd == 0 || ((dd % 3) == 0 && dd <= 9) || dd > 180) continue; }
                int64_t ts = __ldg(&t_offsets[t_id]), te = __ldg(&t_offsets[t_id + 1]);
                float u = _gpu_ungapped_packed(sh_b62, sh_m3di, qa, q3, qal, qbi, q_len, pos, q_step, tp32, ts, (int32_t)(te - ts), tpos, htb);
                if (u >= 2.0f) atomicMax(&s_b2[t_id], _f2u_pos(u));
            }
        }
    }
}

__global__ void pref_topk_hist_kernel(
    int32_t s_win, int32_t g_tk, int32_t n_targets, float min_u_score,
    uint64_t* __restrict__ scratch_b1, uint32_t* __restrict__ scratch_b2, int32_t* __restrict__ g_hist
) {
    int32_t sw = blockIdx.x / g_tk, lc = blockIdx.x % g_tk;
    if (sw >= s_win) return;
    __shared__ int32_t sh_h[256];
    sh_h[threadIdx.x] = 0;
    __syncthreads();
    uint64_t* s_b1 = scratch_b1 + (int64_t)sw * n_targets;
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    int32_t chunk = (n_targets + g_tk - 1) / g_tk;
    int32_t i0 = lc * chunk, i1 = min(n_targets, i0 + chunk);
    for (int32_t i = i0 + threadIdx.x; i < i1; i += 256) {
        uint64_t b1p = s_b1[i];
        if (b1p != 0ULL) {
            s_b1[i] = 0ULL;
            float b1 = __uint_as_float((uint32_t)(b1p >> 32));
            uint32_t b2u = s_b2[i];
            float b2 = __uint_as_float(b2u);
            float sc = b1 + 0.65f * (b2 * b2) / (b2 + 2.8f);
            if (sc >= min_u_score) {
                s_b2[i] = __float_as_uint(sc);
                atomicAdd(&sh_h[_score_bucket_log256(sc)], 1);
            } else if (b2u != 0u) {
                s_b2[i] = 0u;
            }
        }
    }
    __syncthreads();
    if (sh_h[threadIdx.x] > 0) atomicAdd(&g_hist[sw * 256 + threadIdx.x], sh_h[threadIdx.x]);
}

__global__ void pref_topk_collect_kernel(
    int32_t s_win, int32_t g_tk, int32_t n_targets, int32_t top_k_out, int32_t max_fin,
    uint32_t* __restrict__ scratch_b2, const int32_t* __restrict__ g_hist,
    int32_t* __restrict__ g_nfin, int32_t* __restrict__ g_fin_tid, float* __restrict__ g_fin_sc
) {
    int32_t sw = blockIdx.x / g_tk, lc = blockIdx.x % g_tk;
    if (sw >= s_win) return;
    __shared__ int32_t sh_cut;
    if (threadIdx.x == 0) {
        const int32_t* h = g_hist + sw * 256;
        int32_t cum = 0, cb = 0;
        for (int b = 255; b >= 0; --b) { cum += h[b]; cb = b; if (cum >= top_k_out) break; }
        sh_cut = cb;
    }
    __syncthreads();
    int32_t cut_b = sh_cut;
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    int32_t* ft = g_fin_tid + (int64_t)sw * max_fin;
    float* fs = g_fin_sc + (int64_t)sw * max_fin;
    int32_t chunk = (n_targets + g_tk - 1) / g_tk;
    int32_t i0 = lc * chunk, i1 = min(n_targets, i0 + chunk);
    for (int32_t i = i0 + threadIdx.x; i < i1; i += 256) {
        uint32_t sb = s_b2[i];
        if (sb != 0u) {
            float sc = __uint_as_float(sb);
            if (_score_bucket_log256(sc) >= cut_b) {
                int32_t p = atomicAdd(&g_nfin[sw], 1);
                if (p < max_fin) { ft[p] = i; fs[p] = sc; }
            } else {
                s_b2[i] = 0u;
            }
        }
    }
}

__global__ void pref_topk_finalize_kernel(
    int32_t w_base, int32_t s_win, int32_t n_targets, int32_t top_k_out, int32_t max_fin,
    uint32_t* __restrict__ scratch_b2, const int32_t* __restrict__ g_nfin,
    int32_t* __restrict__ g_fin_tid, float* __restrict__ g_fin_sc,
    int32_t* __restrict__ cand_t, float* __restrict__ cand_s
) {
    int32_t sw = blockIdx.x, tid = threadIdx.x;
    if (sw >= s_win) return;
    int32_t wi = w_base + sw;
    int32_t* out_t = cand_t + (int64_t)wi * top_k_out;
    float* out_s = cand_s + (int64_t)wi * top_k_out;
    for (int32_t k = tid; k < top_k_out; k += 512) { out_t[k] = -1; out_s[k] = 0.0f; }

    __shared__ float sh_bs[512];
    __shared__ int32_t sh_bt[512], sh_bi[512];
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    int32_t nf = g_nfin[sw];
    int32_t* ft = g_fin_tid + (int64_t)sw * max_fin;
    float* fs = g_fin_sc + (int64_t)sw * max_fin;
    int32_t k_lim = min(top_k_out, n_targets);

    if (nf <= max_fin) {
        int32_t kl = min(k_lim, nf);
        for (int32_t k = 0; k < kl; ++k) {
            float mb = 0.0f; int32_t mt = 0x7fffffff, mi = -1;
            for (int32_t i = tid; i < nf; i += 512) {
                float sc = fs[i]; int32_t t_id = ft[i];
                if (sc > mb || (sc == mb && sc > 0.0f && t_id < mt)) { mb = sc; mt = t_id; mi = i; }
            }
            sh_bs[tid] = mb; sh_bt[tid] = mt; sh_bi[tid] = mi;
            __syncthreads();
            for (int s = 256; s > 0; s >>= 1) {
                if (tid < s) {
                    float os = sh_bs[tid + s]; int32_t ot = sh_bt[tid + s], oi = sh_bi[tid + s];
                    if (os > sh_bs[tid] || (os == sh_bs[tid] && os > 0.0f && ot < sh_bt[tid])) {
                        sh_bs[tid] = os; sh_bt[tid] = ot; sh_bi[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (sh_bs[0] <= 0.0f) break;
            if (tid == 0) { out_t[k] = sh_bt[0]; out_s[k] = sh_bs[0]; fs[sh_bi[0]] = 0.0f; }
            __syncthreads();
        }
        for (int32_t i = tid; i < nf; i += 512) s_b2[ft[i]] = 0u;
    } else {
        for (int32_t k = 0; k < k_lim; ++k) {
            float mb = 0.0f; int32_t mt = 0x7fffffff;
            for (int32_t i = tid; i < n_targets; i += 512) {
                uint32_t sb = s_b2[i];
                if (sb != 0u) {
                    float sc = __uint_as_float(sb);
                    if (sc > mb || (sc == mb && i < mt)) { mb = sc; mt = i; }
                }
            }
            sh_bs[tid] = mb; sh_bt[tid] = mt;
            __syncthreads();
            for (int s = 256; s > 0; s >>= 1) {
                if (tid < s) {
                    float os = sh_bs[tid + s]; int32_t ot = sh_bt[tid + s];
                    if (os > sh_bs[tid] || (os == sh_bs[tid] && os > 0.0f && ot < sh_bt[tid])) {
                        sh_bs[tid] = os; sh_bt[tid] = ot;
                    }
                }
                __syncthreads();
            }
            if (sh_bs[0] <= 0.0f) break;
            if (tid == 0) { out_t[k] = sh_bt[0]; out_s[k] = sh_bs[0]; s_b2[sh_bt[0]] = 0u; }
            __syncthreads();
        }
        for (int32_t i = tid; i < n_targets; i += 512) { if (s_b2[i] != 0u) s_b2[i] = 0u; }
    }
}

// =============================================================================
// 4. EXTERN "C" ABI v10
// =============================================================================
extern "C" {

int parallax_cuda_device_l2_sm(int32_t* out_l2_bytes, int32_t* out_sm_count) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int l2 = 0, sm = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    *out_l2_bytes = (int32_t)l2;
    *out_sm_count = (int32_t)sm;
    return 0;
}

int parallax_cuda_upload_tables(const float* rvq_T, const float* b62_T, const float* m3di) {
    cudaError_t err = cudaMemcpyToSymbol(c_rvq_T, rvq_T, 20 * 64 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_b62_T, b62_T, 20 * 20 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    return (int)cudaMemcpyToSymbol(c_m3di, m3di, 20 * 20 * sizeof(float));
}

int parallax_cuda_pack_target_u32(
    int64_t N, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* t_bias, uint32_t* out
) {
    if (N <= 0) return 0;
    int64_t nb = (N + 255) / 256;
    pack_target_u32_kernel<<<(int)nb, 256>>>(N, t_aa, t_3di, t_bias, out);
    return (int)cudaGetLastError();
}

int parallax_cuda_fsw3_dual(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, int32_t max_lq, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j,
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    const int8_t* qprof, float* oe, float* oj
) {
    if (P <= 0) return 0;
    cudaMemsetAsync(cursor, 0, sizeof(int32_t));
    int key = ((compute_jnt != 0) ? 4 : 0) | ((q_stride == 1) ? 2 : 0) | ((qprof != nullptr) ? 1 : 0);
    if (!use_cta) {
        #define LD(CJ, QS, HP) fsw3_dual_warp_h2_kernel<CJ, QS, HP><<<n_blocks, 256>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (__half2*)bnd_buf, max_lq, cursor, go, ge, fs, stop_pen, go_j, ge_j, fs_j, reverse_target, qprof, oe, oj)
        switch (key) {
            case 0: LD(false,3,false); break; case 1: LD(false,3,true); break;
            case 2: LD(false,1,false); break; case 3: LD(false,1,true); break;
            case 4: LD(true,3,false);  break; case 5: LD(true,3,true);  break;
            case 6: LD(true,1,false);  break; default: LD(true,1,true); break;
        }
        #undef LD
    } else {
        #define LC(CJ, QS, HP) fsw3_dual_cta_h2_kernel<CJ, QS, HP><<<n_blocks, 1024>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)bnd_buf, max_lq, cursor, go, ge, fs, stop_pen, go_j, ge_j, fs_j, reverse_target, qprof, oe, oj)
        switch (key) {
            case 0: LC(false,3,false); break; case 1: LC(false,3,true); break;
            case 2: LC(false,1,false); break; case 3: LC(false,1,true); break;
            case 4: LC(true,3,false);  break; case 5: LC(true,3,true);  break;
            case 6: LC(true,1,false);  break; default: LC(true,1,true); break;
        }
        #undef LC
    }
    return (int)cudaGetLastError();
}

int parallax_cuda_fsw3_traceback(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, void* ckpt_buf, uint8_t* bt_buf,
    int32_t max_lq, int32_t s_chk_strips, int32_t max_ckpts, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt, int32_t q_stride, const int8_t* qprof, int32_t* out_tb
) {
    if (P <= 0) return 0;
    cudaMemsetAsync(cursor, 0, sizeof(int32_t));
    int key = ((use_jnt != 0) ? 4 : 0) | ((q_stride == 1) ? 2 : 0) | ((qprof != nullptr) ? 1 : 0);
    if (!use_cta) {
        #define LTW(UJ, QS, HP) fsw3_traceback_warp_ckpt_kernel<UJ, QS, HP><<<n_blocks, 256>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)bnd_buf, (float2*)ckpt_buf, bt_buf, max_lq, s_chk_strips, max_ckpts, cursor, \
            go, ge, fs, stop_pen, qprof, out_tb)
        switch (key) {
            case 0: LTW(false,3,false); break; case 1: LTW(false,3,true); break;
            case 2: LTW(false,1,false); break; case 3: LTW(false,1,true); break;
            case 4: LTW(true,3,false);  break; case 5: LTW(true,3,true);  break;
            case 6: LTW(true,1,false);  break; default: LTW(true,1,true); break;
        }
        #undef LTW
    } else {
        #define LTC(UJ, QS, HP) fsw3_traceback_cta_ckpt_kernel<UJ, QS, HP><<<n_blocks, 1024>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)ckpt_buf, bt_buf, max_lq, max_ckpts, cursor, go, ge, fs, stop_pen, qprof, out_tb)
        switch (key) {
            case 0: LTC(false,3,false); break; case 1: LTC(false,3,true); break;
            case 2: LTC(false,1,false); break; case 3: LTC(false,1,true); break;
            case 4: LTC(true,3,false);  break; case 5: LTC(true,3,true);  break;
            case 6: LTC(true,1,false);  break; default: LTC(true,1,true); break;
        }
        #undef LTC
    }
    return (int)cudaGetLastError();
}

int parallax_cuda_prefilter_unified(
    int32_t W,
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint32_t* tp32, int32_t has_tbias, const uint8_t* aa2m11,
    const int64_t* m6_i,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_i, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_i, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_i, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_i,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_i, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, float min_u_score,
    int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_stride,
    int32_t s_win, int32_t g_ctas, int32_t g_tk, int32_t max_tpw, int32_t max_fin,
    void* tasks_buf, int32_t* n_tasks, int32_t* cursors,
    int32_t* g_hist, int32_t* g_nfin, int32_t* g_fin_tid, float* g_fin_sc, int32_t* d_overflow,
    uint64_t* s_b1, uint32_t* s_b2, int32_t* cand_t, float* cand_s
) {
    if (W <= 0 || n_targets <= 0 || top_k_out <= 0) return 0;
    const int32_t q_step = (q_stride == 1) ? 1 : 3;
    TblPtrs tp;
    tp.ind[0]=m6_i;  tp.pt[0]=m6_t;  tp.pp[0]=m6_p;
    tp.ind[1]=m6s_i; tp.pt[1]=m6s_t; tp.pp[1]=m6s_p;
    tp.ind[2]=m6a_i; tp.pt[2]=m6a_t; tp.pp[2]=m6a_p;
    tp.ind[3]=m6b_i; tp.pt[3]=m6b_t; tp.pp[3]=m6b_p;
    tp.ind[4]=d5_i;  tp.pt[4]=d5_t;  tp.pp[4]=d5_p;
    tp.ind[5]=d5s_i; tp.pt[5]=d5s_t; tp.pp[5]=d5s_p;

    cudaMemsetAsync(d_overflow, 0, sizeof(int32_t));
    for (int32_t wb = 0; wb < W; wb += s_win) {
        int32_t sw = min(s_win, W - wb);
        pref_prep_tasks_kernel<<<sw, 256>>>(
            wb, sw, wq, wo, wl, qo, qa, q3, aa2m11, tp, max_df, use_aa, use_3di,
            w_m11, n_m11, w_3di, n_3di, q_step, 128, max_tpw,
            (SeedTask*)tasks_buf, n_tasks, cursors, g_hist, g_nfin, d_overflow
        );
        pref_pass_multi_kernel<0><<<sw * g_ctas, 256>>>(
            wb, sw, g_ctas, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, tp,
            n_targets, q_step, has_tbias, (SeedTask*)tasks_buf, n_tasks, max_tpw, cursors, s_b1, s_b2
        );
        pref_pass_multi_kernel<1><<<sw * g_ctas, 256>>>(
            wb, sw, g_ctas, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, tp,
            n_targets, q_step, has_tbias, (SeedTask*)tasks_buf, n_tasks, max_tpw, cursors, s_b1, s_b2
        );
        pref_topk_hist_kernel<<<sw * g_tk, 256>>>(sw, g_tk, n_targets, min_u_score, s_b1, s_b2, g_hist);
        pref_topk_collect_kernel<<<sw * g_tk, 256>>>(sw, g_tk, n_targets, top_k_out, max_fin, s_b2, g_hist, g_nfin, g_fin_tid, g_fin_sc);
        pref_topk_finalize_kernel<<<sw, 512>>>(wb, sw, n_targets, top_k_out, max_fin, s_b2, g_nfin, g_fin_tid, g_fin_sc, cand_t, cand_s);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    int32_t h_ovf = 0;
    err = cudaMemcpy(&h_ovf, d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return (int)err;
    return (h_ovf > 0) ? -h_ovf : 0;
}

int32_t parallax_native_abi_version() { return 10; }

} // extern "C"
