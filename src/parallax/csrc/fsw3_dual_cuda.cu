#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

// Constant memory for tiny read-only scoring tables (total = 8.3 KB -> broadcast L1 constant cache!)
__constant__ float c_rvq_T[20 * 64]; // [aa * 64 + stage*16 + c]
__constant__ float c_b62_T[20 * 20]; // [q_aa * 20 + t_aa]
__constant__ float c_m3di[20 * 20];  // [q_3di * 20 + t_3di]

// Exact 5-cycle warp-parallel prefix max for horizontal gap recurrence E[j] = max(H[j-1]-go, E[j-1]-ge)
__device__ __forceinline__ float warp_solve_E(float M_lane, float E_0, int lane, float go, float ge) {
    float P = (lane == 0) ? fmaxf(E_0, M_lane - go + ge) : (M_lane - go + (float)(lane + 1) * ge);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float tmp = __shfl_up_sync(0xffffffffu, P, d);
        if (lane >= d) P = fmaxf(P, tmp);
    }
    float P_prev = __shfl_up_sync(0xffffffffu, P, 1);
    return (lane == 0) ? E_0 : (P_prev - (float)lane * ge);
}

// 1 Warp (32 threads) per (Q, T) pair, processing Target T in 32-column register strips!
// ZERO HBM scratch for H/I! Only a tiny per-warp boundary ring in global/L2 when Lt > 32 (4 floats * max_Lq per warp).
// Computes BOTH out_evo (pure evolutionary) AND out_jnt (convex 3Di+evo) in ONE fused pass!
__global__ void fsw3_dual_warp_kernel(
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
    float* __restrict__ bnd_buf, // (n_active_warps, max_lq_stride, 4): [He_out, Ee_out, Hj_out, Ej_out]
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

    float* my_bnd = bnd_buf + (int64_t)warp_id * (int64_t)max_lq_stride * 4;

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

        float best_e = 0.0f;
        float best_j = 0.0f;

        // Process target T in 32-column register strips!
        for (int32_t j0 = 0; j0 < Lt; j0 += 32) {
            const int32_t j = j0 + lane;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0;
            int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            if (active_j) {
                const int64_t tj = reverse_target ? (ts + Lt - 1 - j) : (ts + j);
                ta = t_aa_flat[tj];
                t3d = t_3di_flat[tj];
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
            }

            // 4-row H register pipeline + 3-row I register pipeline (100% IN GPU REGISTERS!)
            float he1 = 0.0f, he2 = 0.0f, he3 = 0.0f, he4 = 0.0f;
            float ie1 = -1e9f, ie2 = -1e9f, ie3 = -1e9f;
            float hj1 = 0.0f, hj2 = 0.0f, hj3 = 0.0f, hj4 = 0.0f;
            float ij1 = -1e9f, ij2 = -1e9f, ij3 = -1e9f;

            // Boundary H(i-2..i-4, j0-1) from previous strip (lane 0 only!)
            float b_he1 = 0.0f, b_he2 = 0.0f, b_he3 = 0.0f, b_he4 = 0.0f;
            float b_hj1 = 0.0f, b_hj2 = 0.0f, b_hj3 = 0.0f, b_hj4 = 0.0f;

            const bool has_prev_strip = (j0 > 0);
            const bool has_next_strip = (j0 + 32 < Lt);

            for (int32_t i = 0; i < Lq; ++i) {
                const int64_t qp = qs + i;
                const int aa = q_aa_flat[qp];

                float se = -1e6f, sj = -1e6f;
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
                                float s3 = c_m3di[(int)q_3di_flat[qp] * 20 + t3d] - q_bias_flat[qp];
                                sj = (1.0f - al) * s_evo + al * s3;
                            } else {
                                sj = s_evo;
                            }
                        }
                    } else if (aa == 20) {
                        se = stop_pen; sj = stop_pen;
                    } else {
                        se = -0.25f; sj = -0.25f;
                    }
                }

                // Read incoming boundary from previous strip (only lane 0 needs it!)
                float in_he_cur = 0.0f, in_ee_cur = -1e9f;
                float in_hj_cur = 0.0f, in_ej_cur = -1e9f;
                if (has_prev_strip && lane == 0) {
                    const float* bp = my_bnd + i * 4;
                    in_he_cur = bp[0]; in_ee_cur = bp[1];
                    if (compute_jnt) { in_hj_cur = bp[2]; in_ej_cur = bp[3]; }
                }

                // --- Channel 1: Evolutionary DP step ---
                float he3_l = __shfl_up_sync(0xffffffffu, he3, 1);
                float he2_l = __shfl_up_sync(0xffffffffu, he2, 1);
                float he4_l = __shfl_up_sync(0xffffffffu, he4, 1);
                if (lane == 0) { he3_l = b_he3; he2_l = b_he2; he4_l = b_he4; }

                float pme = 0.0f;
                if (i >= 3) pme = fmaxf(pme, he3_l);
                if (i >= 2) pme = fmaxf(pme, he2_l - fs);
                if (i >= 4) pme = fmaxf(pme, he4_l - fs);
                float me = pme + se;

                float ie_cur = (i >= 3) ? fmaxf(he3 - go, ie3 - ge) : -1e9f;
                float Me_loc = active_j ? fmaxf(0.0f, fmaxf(me, ie_cur)) : 0.0f;

                float Ee_0 = has_prev_strip ? fmaxf(in_he_cur - go, in_ee_cur - ge) : -1e9f;
                float Ee_cur = warp_solve_E(Me_loc, Ee_0, lane, go, ge);
                float he_cur = active_j ? fmaxf(Me_loc, Ee_cur) : 0.0f;
                best_e = fmaxf(best_e, he_cur);

                // Shift H/I registers for Channel 1
                he4 = he3; he3 = he2; he2 = he1; he1 = he_cur;
                ie3 = ie2; ie2 = ie1; ie1 = ie_cur;
                if (lane == 0) { b_he4 = b_he3; b_he3 = b_he2; b_he2 = b_he1; b_he1 = in_he_cur; }

                // --- Channel 2: Joint Structural-Evo DP step ---
                float hj_cur = 0.0f, Ej_cur = -1e9f;
                if (compute_jnt) {
                    float hj3_l = __shfl_up_sync(0xffffffffu, hj3, 1);
                    float hj2_l = __shfl_up_sync(0xffffffffu, hj2, 1);
                    float hj4_l = __shfl_up_sync(0xffffffffu, hj4, 1);
                    if (lane == 0) { hj3_l = b_hj3; hj2_l = b_hj2; hj4_l = b_hj4; }

                    float pmj = 0.0f;
                    if (i >= 3) pmj = fmaxf(pmj, hj3_l);
                    if (i >= 2) pmj = fmaxf(pmj, hj2_l - fs);
                    if (i >= 4) pmj = fmaxf(pmj, hj4_l - fs);
                    float mj = pmj + sj;

                    float ij_cur = (i >= 3) ? fmaxf(hj3 - go, ij3 - ge) : -1e9f;
                    float Mj_loc = active_j ? fmaxf(0.0f, fmaxf(mj, ij_cur)) : 0.0f;

                    float Ej_0 = has_prev_strip ? fmaxf(in_hj_cur - go, in_ej_cur - ge) : -1e9f;
                    Ej_cur = warp_solve_E(Mj_loc, Ej_0, lane, go, ge);
                    hj_cur = active_j ? fmaxf(Mj_loc, Ej_cur) : 0.0f;
                    best_j = fmaxf(best_j, hj_cur);

                    hj4 = hj3; hj3 = hj2; hj2 = hj1; hj1 = hj_cur;
                    ij3 = ij2; ij2 = ij1; ij1 = ij_cur;
                    if (lane == 0) { b_hj4 = b_hj3; b_hj3 = b_hj2; b_hj2 = b_hj1; b_hj1 = in_hj_cur; }
                }

                // Save outgoing boundary from lane 31 for the next strip!
                if (has_next_strip && lane == 31) {
                    float* bp = my_bnd + i * 4;
                    bp[0] = he_cur; bp[1] = Ee_cur;
                    if (compute_jnt) { bp[2] = hj_cur; bp[3] = Ej_cur; }
                }
            }
            __syncwarp(0xffffffffu);
        }

        // Warp-reduce max(best_e), max(best_j) across 32 lanes
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            best_e = fmaxf(best_e, __shfl_down_sync(0xffffffffu, best_e, d));
            if (compute_jnt) best_j = fmaxf(best_j, __shfl_down_sync(0xffffffffu, best_j, d));
        }
        if (lane == 0) {
            out_evo[p] = best_e;
            if (compute_jnt) out_jnt[p] = best_j;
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
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat,
    float* bnd_buf, int32_t max_lq_stride, int32_t n_blocks,
    float go, float ge, float fs, float stop_pen,
    int32_t reverse_target, int32_t compute_jnt,
    float* out_evo, float* out_jnt
) {
    if (P <= 0) return 0;
    int threads = 256;
    fsw3_dual_warp_kernel<<<n_blocks, threads>>>(
        P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len,
        q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
        t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat,
        bnd_buf, max_lq_stride, go, ge, fs, stop_pen, reverse_target, compute_jnt,
        out_evo, out_jnt
    );
    return (int)cudaGetLastError();
}

} // extern "C"
