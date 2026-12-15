#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <omp.h>

extern "C" {

// =============================================================================
// 1. 32-WIDE AVX-512 INT16 (OR PORTABLE OPENMP) FUSED DUAL-CHANNEL 3-PHASE FSW DP
//    Supports bidirectional 3Di compositional bias via t_bias_flat (uint8, 0.02 nats/unit).
// =============================================================================
void fsw3_dual_int16_avx512(
    int32_t P,
    const int32_t* pair_q_idx,
    const int32_t* pair_t_idx,
    const int32_t* pair_q_off,
    const int32_t* pair_q_len,
    const int64_t* q_offsets,
    const uint8_t* q_aa_flat,
    const uint8_t* q_3di_flat,
    const float* q_alpha_flat,
    const float* q_bias_flat,
    const int64_t* t_offsets,
    const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat,
    const uint8_t* t_bias_flat,
    const float* rvq_cb_T,
    const float* b62_T,
    const float* m3di,
    float go,
    float ge,
    float fs,
    float stop_pen,
    int32_t reverse_target,
    int32_t compute_jnt,
    float* out_evo,
    float* out_jnt
) {
    if (P <= 0) return;
#ifdef __AVX512BW__
    constexpr float SC = 32.0f;
    constexpr float INV_SC = 1.0f / 32.0f;
    const int16_t i_go = (int16_t)std::lround(go * SC);
    const int16_t i_ge = (int16_t)std::lround(ge * SC);
    const int16_t i_fs = (int16_t)std::lround(fs * SC);
    const int16_t i_stop = (int16_t)std::lround(stop_pen * SC);
    const int16_t i_unk = (int16_t)std::lround(-0.25f * SC);
    const int16_t NEG_INF = -16000;

    alignas(64) int16_t rvq_q[20 * 64];
    alignas(64) int16_t b62_q[20 * 20];
    alignas(64) int16_t m3d_q[20 * 20];
    for (int k = 0; k < 20 * 64; ++k) rvq_q[k] = (int16_t)std::lround(rvq_cb_T[k] * SC);
    for (int k = 0; k < 20 * 20; ++k) {
        b62_q[k] = (int16_t)std::lround(b62_T[k] * SC);
        m3d_q[k] = (int16_t)std::lround(m3di[k] * SC);
    }

    std::vector<int32_t> order(P);
    for (int32_t k = 0; k < P; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        int64_t la = t_offsets[pair_t_idx[a] + 1] - t_offsets[pair_t_idx[a]];
        int64_t lb = t_offsets[pair_t_idx[b] + 1] - t_offsets[pair_t_idx[b]];
        if (la != lb) return la < lb;
        return pair_q_len[a] < pair_q_len[b];
    });

    int32_t n_groups = (P + 31) / 32;
    const bool has_tb = (t_bias_flat != nullptr);

    #pragma omp parallel
    {
        std::vector<int16_t> He_buf, Ie_buf, Hj_buf, Ij_buf;

        #pragma omp for schedule(dynamic, 4)
        for (int32_t g = 0; g < n_groups; ++g) {
            int32_t base_k = g * 32;
            int32_t cnt = std::min(32, P - base_k);

            int64_t qs[32], ts[32];
            int32_t lq[32], lt[32];
            int32_t max_lq = 0, max_lt = 0;
            for (int lane = 0; lane < 32; ++lane) {
                int32_t k = order[base_k + (lane < cnt ? lane : 0)];
                int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
                qs[lane] = q_offsets[qi] + pair_q_off[k];
                int32_t raw_lq = (lane < cnt) ? pair_q_len[k] : 0;
                ts[lane] = t_offsets[ti];
                int32_t raw_lt = (lane < cnt) ? (int32_t)(t_offsets[ti + 1] - t_offsets[ti]) : 0;
                bool ok_lane = (raw_lq >= 3 && raw_lt >= 1);
                lq[lane] = ok_lane ? raw_lq : 0;
                lt[lane] = ok_lane ? raw_lt : 0;
                if (lq[lane] > max_lq) max_lq = lq[lane];
                if (lt[lane] > max_lt) max_lt = lt[lane];
            }

            if (max_lq < 3 || max_lt < 1) {
                for (int lane = 0; lane < cnt; ++lane) {
                    out_evo[order[base_k + lane]] = 0.0f;
                    if (compute_jnt) out_jnt[order[base_k + lane]] = 0.0f;
                }
                continue;
            }

            size_t row_stride = (size_t)(max_lt + 1) * 32;
            if (He_buf.size() < 8 * row_stride) {
                He_buf.resize(8 * row_stride); Ie_buf.resize(8 * row_stride);
                if (compute_jnt) { Hj_buf.resize(8 * row_stride); Ij_buf.resize(8 * row_stride); }
            }

            const __m512i v_zero = _mm512_setzero_si512();
            const __m512i v_neg = _mm512_set1_epi16(NEG_INF);
            const __m512i v_go = _mm512_set1_epi16(i_go);
            const __m512i v_ge = _mm512_set1_epi16(i_ge);
            const __m512i v_fs = _mm512_set1_epi16(i_fs);

            for (int r = 0; r < 8; ++r) {
                int16_t* hre = He_buf.data() + r * row_stride;
                int16_t* ire = Ie_buf.data() + r * row_stride;
                for (int j = 0; j <= max_lt; ++j) {
                    _mm512_storeu_si512(hre + j * 32, v_zero);
                    _mm512_storeu_si512(ire + j * 32, v_neg);
                }
                if (compute_jnt) {
                    int16_t* hrj = Hj_buf.data() + r * row_stride;
                    int16_t* irj = Ij_buf.data() + r * row_stride;
                    for (int j = 0; j <= max_lt; ++j) {
                        _mm512_storeu_si512(hrj + j * 32, v_zero);
                        _mm512_storeu_si512(irj + j * 32, v_neg);
                    }
                }
            }

            __m512i v_best_e = v_zero, v_best_j = v_zero;
            alignas(64) int16_t se_arr[32], sj_arr[32];
            int32_t qa_l[32];
            const int16_t* rvq_row_l[32];
            const int16_t* b62_row_l[32];
            const int16_t* m3d_row_l[32];
            int32_t al_q8[32], om_q8[32], bi_q[32];

            for (int i = 0; i < max_lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                bool has_m2 = i >= 2, has_m3 = i >= 3, has_m4 = i >= 4;

                for (int lane = 0; lane < 32; ++lane) {
                    if (i < lq[lane]) {
                        int64_t qp = qs[lane] + i;
                        int aa = q_aa_flat[qp];
                        qa_l[lane] = aa;
                        if (aa < 20) {
                            rvq_row_l[lane] = rvq_q + aa * 64;
                            b62_row_l[lane] = b62_q + aa * 20;
                        }
                        if (compute_jnt) {
                            m3d_row_l[lane] = m3d_q + (int)q_3di_flat[qp] * 20;
                            int32_t aq = (int32_t)std::lround(q_alpha_flat[qp] * 256.0f);
                            al_q8[lane] = aq; om_q8[lane] = 256 - aq;
                            bi_q[lane] = (int32_t)std::lround(q_bias_flat[qp] * SC);
                        }
                    } else { qa_l[lane] = 22; }
                }

                int16_t* He_cur = He_buf.data() + cur * row_stride;
                int16_t* Ie_cur = Ie_buf.data() + cur * row_stride;
                const int16_t* He_m2 = He_buf.data() + im2 * row_stride;
                const int16_t* He_m3 = He_buf.data() + im3 * row_stride;
                const int16_t* He_m4 = He_buf.data() + im4 * row_stride;
                const int16_t* Ie_m3 = Ie_buf.data() + im3 * row_stride;
                __m512i v_Ee = v_neg, v_He_prev = v_zero;
                _mm512_storeu_si512(He_cur, v_zero);
                _mm512_storeu_si512(Ie_cur, v_neg);

                int16_t* Hj_cur = nullptr; int16_t* Ij_cur = nullptr;
                const int16_t* Hj_m2 = nullptr; const int16_t* Hj_m3 = nullptr;
                const int16_t* Hj_m4 = nullptr; const int16_t* Ij_m3 = nullptr;
                __m512i v_Ej = v_neg, v_Hj_prev = v_zero;
                if (compute_jnt) {
                    Hj_cur = Hj_buf.data() + cur * row_stride; Ij_cur = Ij_buf.data() + cur * row_stride;
                    Hj_m2 = Hj_buf.data() + im2 * row_stride; Hj_m3 = Hj_buf.data() + im3 * row_stride;
                    Hj_m4 = Hj_buf.data() + im4 * row_stride; Ij_m3 = Ij_buf.data() + im3 * row_stride;
                    _mm512_storeu_si512(Hj_cur, v_zero); _mm512_storeu_si512(Ij_cur, v_neg);
                }

                for (int j = 1; j <= max_lt; ++j) {
                    int jm1 = j - 1;
                    for (int lane = 0; lane < 32; ++lane) {
                        int aa = qa_l[lane];
                        if (aa < 20 && jm1 < lt[lane]) {
                            int64_t tj = reverse_target ? (ts[lane] + lt[lane] - 1 - jm1) : (ts[lane] + jm1);
                            int ta = t_aa_flat[tj];
                            int32_t s_evo = 0;
                            if (ta < 20) {
                                uint16_t rc = t_rvq_flat[tj];
                                const int16_t* rr = rvq_row_l[lane];
                                s_evo = (int32_t)b62_row_l[lane][ta]
                                    + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                    + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                            }
                            se_arr[lane] = (int16_t)s_evo;
                            if (compute_jnt) {
                                int32_t aq = al_q8[lane];
                                if (aq > 0) {
                                    int32_t bi = bi_q[lane];
                                    if (has_tb) {
                                        // 0.02 * 32 = 0.64 -> (t_bias * 41 + 32) >> 6 in SC=32 units, avg with bi_q
                                        int32_t tb_q = ((int32_t)t_bias_flat[tj] * 41 + 32) >> 6;
                                        bi = (bi + tb_q + 1) >> 1;
                                    }
                                    int32_t s3 = (int32_t)m3d_row_l[lane][t_3di_flat[tj]] - bi;
                                    sj_arr[lane] = (int16_t)((om_q8[lane] * s_evo + aq * s3 + 128) >> 8);
                                } else { sj_arr[lane] = (int16_t)s_evo; }
                            }
                        } else if (aa == 20 && jm1 < lt[lane]) {
                            se_arr[lane] = i_stop; if (compute_jnt) sj_arr[lane] = i_stop;
                        } else if (aa == 21 && jm1 < lt[lane]) {
                            se_arr[lane] = i_unk; if (compute_jnt) sj_arr[lane] = i_unk;
                        } else {
                            se_arr[lane] = NEG_INF; if (compute_jnt) sj_arr[lane] = NEG_INF;
                        }
                    }

                    __m512i v_se = _mm512_load_si512(se_arr);
                    __m512i v_pme = v_zero;
                    if (has_m3) v_pme = _mm512_max_epi16(v_pme, _mm512_loadu_si512(He_m3 + jm1 * 32));
                    if (has_m2) v_pme = _mm512_max_epi16(v_pme, _mm512_subs_epi16(_mm512_loadu_si512(He_m2 + jm1 * 32), v_fs));
                    if (has_m4) v_pme = _mm512_max_epi16(v_pme, _mm512_subs_epi16(_mm512_loadu_si512(He_m4 + jm1 * 32), v_fs));
                    __m512i v_me = _mm512_adds_epi16(v_pme, v_se);
                    v_Ee = _mm512_max_epi16(_mm512_subs_epi16(v_He_prev, v_go), _mm512_subs_epi16(v_Ee, v_ge));
                    __m512i v_Ie = v_neg;
                    if (has_m3) v_Ie = _mm512_max_epi16(_mm512_subs_epi16(_mm512_loadu_si512(He_m3 + j * 32), v_go), _mm512_subs_epi16(_mm512_loadu_si512(Ie_m3 + j * 32), v_ge));
                    __m512i v_he = _mm512_max_epi16(v_zero, _mm512_max_epi16(v_me, _mm512_max_epi16(v_Ee, v_Ie)));
                    _mm512_storeu_si512(He_cur + j * 32, v_he);
                    _mm512_storeu_si512(Ie_cur + j * 32, v_Ie);
                    v_He_prev = v_he; v_best_e = _mm512_max_epi16(v_best_e, v_he);

                    if (compute_jnt) {
                        __m512i v_sj = _mm512_load_si512(sj_arr);
                        __m512i v_pmj = v_zero;
                        if (has_m3) v_pmj = _mm512_max_epi16(v_pmj, _mm512_loadu_si512(Hj_m3 + jm1 * 32));
                        if (has_m2) v_pmj = _mm512_max_epi16(v_pmj, _mm512_subs_epi16(_mm512_loadu_si512(Hj_m2 + jm1 * 32), v_fs));
                        if (has_m4) v_pmj = _mm512_max_epi16(v_pmj, _mm512_subs_epi16(_mm512_loadu_si512(Hj_m4 + jm1 * 32), v_fs));
                        __m512i v_mj = _mm512_adds_epi16(v_pmj, v_sj);
                        v_Ej = _mm512_max_epi16(_mm512_subs_epi16(v_Hj_prev, v_go), _mm512_subs_epi16(v_Ej, v_ge));
                        __m512i v_Ij = v_neg;
                        if (has_m3) v_Ij = _mm512_max_epi16(_mm512_subs_epi16(_mm512_loadu_si512(Hj_m3 + j * 32), v_go), _mm512_subs_epi16(_mm512_loadu_si512(Ij_m3 + j * 32), v_ge));
                        __m512i v_hj = _mm512_max_epi16(v_zero, _mm512_max_epi16(v_mj, _mm512_max_epi16(v_Ej, v_Ij)));
                        _mm512_storeu_si512(Hj_cur + j * 32, v_hj);
                        _mm512_storeu_si512(Ij_cur + j * 32, v_Ij);
                        v_Hj_prev = v_hj; v_best_j = _mm512_max_epi16(v_best_j, v_hj);
                    }
                }
            }

            alignas(64) int16_t be_arr[32], bj_arr[32];
            _mm512_store_si512(be_arr, v_best_e);
            if (compute_jnt) _mm512_store_si512(bj_arr, v_best_j);
            for (int lane = 0; lane < cnt; ++lane) {
                int32_t idx_o = order[base_k + lane];
                out_evo[idx_o] = (float)be_arr[lane] * INV_SC;
                if (compute_jnt) out_jnt[idx_o] = (float)bj_arr[lane] * INV_SC;
            }
        }
    }
#elif defined(__AVX2__)
    // 16-wide AVX2 int16 fused dual-channel 3-phase frameshift DP (OpenMP)
    // Runs on all modern x86-64 CPUs without AVX-512 (~5x-8x faster than scalar OpenMP!)
    constexpr float SC = 32.0f;
    constexpr float INV_SC = 1.0f / 32.0f;
    const int16_t i_go = (int16_t)std::lround(go * SC);
    const int16_t i_ge = (int16_t)std::lround(ge * SC);
    const int16_t i_fs = (int16_t)std::lround(fs * SC);
    const int16_t i_stop = (int16_t)std::lround(stop_pen * SC);
    const int16_t i_unk = (int16_t)std::lround(-0.25f * SC);
    const int16_t NEG_INF = -16000;

    alignas(32) int16_t rvq_q[20 * 64];
    alignas(32) int16_t b62_q[20 * 20];
    alignas(32) int16_t m3d_q[20 * 20];
    for (int k = 0; k < 20 * 64; ++k) rvq_q[k] = (int16_t)std::lround(rvq_cb_T[k] * SC);
    for (int k = 0; k < 20 * 20; ++k) {
        b62_q[k] = (int16_t)std::lround(b62_T[k] * SC);
        m3d_q[k] = (int16_t)std::lround(m3di[k] * SC);
    }

    std::vector<int32_t> order(P);
    for (int32_t k = 0; k < P; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        int64_t la = t_offsets[pair_t_idx[a] + 1] - t_offsets[pair_t_idx[a]];
        int64_t lb = t_offsets[pair_t_idx[b] + 1] - t_offsets[pair_t_idx[b]];
        if (la != lb) return la < lb;
        return pair_q_len[a] < pair_q_len[b];
    });

    int32_t n_groups = (P + 15) / 16;
    const bool has_tb = (t_bias_flat != nullptr);

    #pragma omp parallel
    {
        std::vector<int16_t> He_buf, Ie_buf, Hj_buf, Ij_buf;

        #pragma omp for schedule(dynamic, 4)
        for (int32_t g = 0; g < n_groups; ++g) {
            int32_t base_k = g * 16;
            int32_t cnt = std::min(16, P - base_k);

            int64_t qs[16], ts[16];
            int32_t lq[16], lt[16];
            int32_t max_lq = 0, max_lt = 0;
            for (int lane = 0; lane < 16; ++lane) {
                int32_t k = order[base_k + (lane < cnt ? lane : 0)];
                int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
                qs[lane] = q_offsets[qi] + pair_q_off[k];
                int32_t raw_lq = (lane < cnt) ? pair_q_len[k] : 0;
                ts[lane] = t_offsets[ti];
                int32_t raw_lt = (lane < cnt) ? (int32_t)(t_offsets[ti + 1] - t_offsets[ti]) : 0;
                bool ok_lane = (raw_lq >= 3 && raw_lt >= 1);
                lq[lane] = ok_lane ? raw_lq : 0;
                lt[lane] = ok_lane ? raw_lt : 0;
                if (lq[lane] > max_lq) max_lq = lq[lane];
                if (lt[lane] > max_lt) max_lt = lt[lane];
            }

            if (max_lq < 3 || max_lt < 1) {
                for (int lane = 0; lane < cnt; ++lane) {
                    out_evo[order[base_k + lane]] = 0.0f;
                    if (compute_jnt) out_jnt[order[base_k + lane]] = 0.0f;
                }
                continue;
            }

            size_t row_stride = (size_t)(max_lt + 1) * 16;
            if (He_buf.size() < 8 * row_stride) {
                He_buf.resize(8 * row_stride); Ie_buf.resize(8 * row_stride);
                if (compute_jnt) { Hj_buf.resize(8 * row_stride); Ij_buf.resize(8 * row_stride); }
            }

            const __m256i v_zero = _mm256_setzero_si256();
            const __m256i v_neg = _mm256_set1_epi16(NEG_INF);
            const __m256i v_go = _mm256_set1_epi16(i_go);
            const __m256i v_ge = _mm256_set1_epi16(i_ge);
            const __m256i v_fs = _mm256_set1_epi16(i_fs);

            for (int r = 0; r < 8; ++r) {
                int16_t* hre = He_buf.data() + r * row_stride;
                int16_t* ire = Ie_buf.data() + r * row_stride;
                for (int j = 0; j <= max_lt; ++j) {
                    _mm256_storeu_si256((__m256i*)(hre + j * 16), v_zero);
                    _mm256_storeu_si256((__m256i*)(ire + j * 16), v_neg);
                }
                if (compute_jnt) {
                    int16_t* hrj = Hj_buf.data() + r * row_stride;
                    int16_t* irj = Ij_buf.data() + r * row_stride;
                    for (int j = 0; j <= max_lt; ++j) {
                        _mm256_storeu_si256((__m256i*)(hrj + j * 16), v_zero);
                        _mm256_storeu_si256((__m256i*)(irj + j * 16), v_neg);
                    }
                }
            }

            __m256i v_best_e = v_zero, v_best_j = v_zero;
            alignas(32) int16_t se_arr[16], sj_arr[16];
            int32_t qa_l[16];
            const int16_t* rvq_row_l[16];
            const int16_t* b62_row_l[16];
            const int16_t* m3d_row_l[16];
            int32_t al_q8[16], om_q8[16], bi_q[16];

            for (int i = 0; i < max_lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                bool has_m2 = i >= 2, has_m3 = i >= 3, has_m4 = i >= 4;

                for (int lane = 0; lane < 16; ++lane) {
                    if (i < lq[lane]) {
                        int64_t qp = qs[lane] + i;
                        int aa = q_aa_flat[qp];
                        qa_l[lane] = aa;
                        if (aa < 20) {
                            rvq_row_l[lane] = rvq_q + aa * 64;
                            b62_row_l[lane] = b62_q + aa * 20;
                        }
                        if (compute_jnt) {
                            m3d_row_l[lane] = m3d_q + (int)q_3di_flat[qp] * 20;
                            int32_t aq = (int32_t)std::lround(q_alpha_flat[qp] * 256.0f);
                            al_q8[lane] = aq; om_q8[lane] = 256 - aq;
                            bi_q[lane] = (int32_t)std::lround(q_bias_flat[qp] * SC);
                        }
                    } else { qa_l[lane] = 22; }
                }

                int16_t* He_cur = He_buf.data() + cur * row_stride;
                int16_t* Ie_cur = Ie_buf.data() + cur * row_stride;
                const int16_t* He_m2 = He_buf.data() + im2 * row_stride;
                const int16_t* He_m3 = He_buf.data() + im3 * row_stride;
                const int16_t* He_m4 = He_buf.data() + im4 * row_stride;
                const int16_t* Ie_m3 = Ie_buf.data() + im3 * row_stride;
                __m256i v_Ee = v_neg, v_He_prev = v_zero;
                _mm256_storeu_si256((__m256i*)He_cur, v_zero);
                _mm256_storeu_si256((__m256i*)Ie_cur, v_neg);

                int16_t* Hj_cur = nullptr; int16_t* Ij_cur = nullptr;
                const int16_t* Hj_m2 = nullptr; const int16_t* Hj_m3 = nullptr;
                const int16_t* Hj_m4 = nullptr; const int16_t* Ij_m3 = nullptr;
                __m256i v_Ej = v_neg, v_Hj_prev = v_zero;
                if (compute_jnt) {
                    Hj_cur = Hj_buf.data() + cur * row_stride; Ij_cur = Ij_buf.data() + cur * row_stride;
                    Hj_m2 = Hj_buf.data() + im2 * row_stride; Hj_m3 = Hj_buf.data() + im3 * row_stride;
                    Hj_m4 = Hj_buf.data() + im4 * row_stride; Ij_m3 = Ij_buf.data() + im3 * row_stride;
                    _mm256_storeu_si256((__m256i*)Hj_cur, v_zero); _mm256_storeu_si256((__m256i*)Ij_cur, v_neg);
                }

                for (int j = 1; j <= max_lt; ++j) {
                    int jm1 = j - 1;
                    for (int lane = 0; lane < 16; ++lane) {
                        int aa = qa_l[lane];
                        if (aa < 20 && jm1 < lt[lane]) {
                            int64_t tj = reverse_target ? (ts[lane] + lt[lane] - 1 - jm1) : (ts[lane] + jm1);
                            int ta = t_aa_flat[tj];
                            int32_t s_evo = 0;
                            if (ta < 20) {
                                uint16_t rc = t_rvq_flat[tj];
                                const int16_t* rr = rvq_row_l[lane];
                                s_evo = (int32_t)b62_row_l[lane][ta]
                                    + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                    + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                            }
                            se_arr[lane] = (int16_t)s_evo;
                            if (compute_jnt) {
                                int32_t aq = al_q8[lane];
                                if (aq > 0) {
                                    int32_t bi = bi_q[lane];
                                    if (has_tb) {
                                        int32_t tb_q = ((int32_t)t_bias_flat[tj] * 41 + 32) >> 6;
                                        bi = (bi + tb_q + 1) >> 1;
                                    }
                                    int32_t s3 = (int32_t)m3d_row_l[lane][t_3di_flat[tj]] - bi;
                                    sj_arr[lane] = (int16_t)((om_q8[lane] * s_evo + aq * s3 + 128) >> 8);
                                } else { sj_arr[lane] = (int16_t)s_evo; }
                            }
                        } else if (aa == 20 && jm1 < lt[lane]) {
                            se_arr[lane] = i_stop; if (compute_jnt) sj_arr[lane] = i_stop;
                        } else if (aa == 21 && jm1 < lt[lane]) {
                            se_arr[lane] = i_unk; if (compute_jnt) sj_arr[lane] = i_unk;
                        } else {
                            se_arr[lane] = NEG_INF; if (compute_jnt) sj_arr[lane] = NEG_INF;
                        }
                    }

                    __m256i v_se = _mm256_load_si256((const __m256i*)se_arr);
                    __m256i v_pme = v_zero;
                    if (has_m3) v_pme = _mm256_max_epi16(v_pme, _mm256_loadu_si256((const __m256i*)(He_m3 + jm1 * 16)));
                    if (has_m2) v_pme = _mm256_max_epi16(v_pme, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(He_m2 + jm1 * 16)), v_fs));
                    if (has_m4) v_pme = _mm256_max_epi16(v_pme, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(He_m4 + jm1 * 16)), v_fs));
                    __m256i v_me = _mm256_adds_epi16(v_pme, v_se);
                    v_Ee = _mm256_max_epi16(_mm256_subs_epi16(v_He_prev, v_go), _mm256_subs_epi16(v_Ee, v_ge));
                    __m256i v_Ie = v_neg;
                    if (has_m3) v_Ie = _mm256_max_epi16(_mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(He_m3 + j * 16)), v_go), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Ie_m3 + j * 16)), v_ge));
                    __m256i v_he = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_me, _mm256_max_epi16(v_Ee, v_Ie)));
                    _mm256_storeu_si256((__m256i*)(He_cur + j * 16), v_he);
                    _mm256_storeu_si256((__m256i*)(Ie_cur + j * 16), v_Ie);
                    v_He_prev = v_he; v_best_e = _mm256_max_epi16(v_best_e, v_he);

                    if (compute_jnt) {
                        __m256i v_sj = _mm256_load_si256((const __m256i*)sj_arr);
                        __m256i v_pmj = v_zero;
                        if (has_m3) v_pmj = _mm256_max_epi16(v_pmj, _mm256_loadu_si256((const __m256i*)(Hj_m3 + jm1 * 16)));
                        if (has_m2) v_pmj = _mm256_max_epi16(v_pmj, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Hj_m2 + jm1 * 16)), v_fs));
                        if (has_m4) v_pmj = _mm256_max_epi16(v_pmj, _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Hj_m4 + jm1 * 16)), v_fs));
                        __m256i v_mj = _mm256_adds_epi16(v_pmj, v_sj);
                        v_Ej = _mm256_max_epi16(_mm256_subs_epi16(v_Hj_prev, v_go), _mm256_subs_epi16(v_Ej, v_ge));
                        __m256i v_Ij = v_neg;
                        if (has_m3) v_Ij = _mm256_max_epi16(_mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Hj_m3 + j * 16)), v_go), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i*)(Ij_m3 + j * 16)), v_ge));
                        __m256i v_hj = _mm256_max_epi16(v_zero, _mm256_max_epi16(v_mj, _mm256_max_epi16(v_Ej, v_Ij)));
                        _mm256_storeu_si256((__m256i*)(Hj_cur + j * 16), v_hj);
                        _mm256_storeu_si256((__m256i*)(Ij_cur + j * 16), v_Ij);
                        v_Hj_prev = v_hj; v_best_j = _mm256_max_epi16(v_best_j, v_hj);
                    }
                }
            }

            alignas(32) int16_t be_arr[16], bj_arr[16];
            _mm256_store_si256((__m256i*)be_arr, v_best_e);
            if (compute_jnt) _mm256_store_si256((__m256i*)bj_arr, v_best_j);
            for (int lane = 0; lane < cnt; ++lane) {
                int32_t idx_o = order[base_k + lane];
                out_evo[idx_o] = (float)be_arr[lane] * INV_SC;
                if (compute_jnt) out_jnt[idx_o] = (float)bj_arr[lane] * INV_SC;
            }
        }
    }
#else
    const bool has_tb = (t_bias_flat != nullptr);
    #pragma omp parallel
    {
        std::vector<float> He, Ie, Hj, Ij;
        #pragma omp for schedule(dynamic, 8)
        for (int32_t k = 0; k < P; ++k) {
            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti];
            int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < 3 || Lt < 1) { out_evo[k] = 0.0f; if (compute_jnt) out_jnt[k] = 0.0f; continue; }
            size_t rs = (size_t)(Lt + 1);
            if (He.size() < 8 * rs) {
                He.resize(8 * rs); Ie.resize(8 * rs);
                if (compute_jnt) { Hj.resize(8 * rs); Ij.resize(8 * rs); }
            }
            std::fill(He.begin(), He.begin() + 8 * rs, 0.0f);
            std::fill(Ie.begin(), Ie.begin() + 8 * rs, -1e9f);
            if (compute_jnt) {
                std::fill(Hj.begin(), Hj.begin() + 8 * rs, 0.0f);
                std::fill(Ij.begin(), Ij.begin() + 8 * rs, -1e9f);
            }
            float best_e = 0.0f, best_j = 0.0f;
            for (int32_t i = 0; i < Lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                int aa = q_aa_flat[qs + i];
                float al = compute_jnt ? q_alpha_flat[qs + i] : 0.0f;
                float om = 1.0f - al, qbi = compute_jnt ? q_bias_flat[qs + i] : 0.0f;
                const float* rr = (aa < 20) ? (rvq_cb_T + aa * 64) : nullptr;
                const float* br = (aa < 20) ? (b62_T + aa * 20) : nullptr;
                const float* mr = (compute_jnt && al > 0.0f) ? (m3di + (int)q_3di_flat[qs + i] * 20) : nullptr;
                float Ee = -1e9f, Ej = -1e9f;
                He[cur * rs] = 0.0f; Ie[cur * rs] = -1e9f;
                if (compute_jnt) { Hj[cur * rs] = 0.0f; Ij[cur * rs] = -1e9f; }
                for (int32_t j = 1; j <= Lt; ++j) {
                    int32_t jm1 = j - 1;
                    int64_t tj = reverse_target ? (ts + Lt - 1 - jm1) : (ts + jm1);
                    float se, sj;
                    if (aa < 20) {
                        int ta = t_aa_flat[tj]; se = 0.0f;
                        if (ta < 20) {
                            uint16_t rc = t_rvq_flat[tj];
                            se = br[ta] + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                               + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                        }
                        if (compute_jnt && al > 0.0f) {
                            float bi = has_tb ? (0.5f * (qbi + (float)t_bias_flat[tj] * 0.02f)) : qbi;
                            sj = om * se + al * (mr[t_3di_flat[tj]] - bi);
                        } else sj = se;
                    } else if (aa == 20) { se = stop_pen; sj = stop_pen; }
                    else { se = -0.25f; sj = -0.25f; }

                    float pme = 0.0f;
                    if (i >= 3) pme = std::max(pme, He[im3 * rs + jm1]);
                    if (i >= 2) pme = std::max(pme, He[im2 * rs + jm1] - fs);
                    if (i >= 4) pme = std::max(pme, He[im4 * rs + jm1] - fs);
                    Ee = std::max(He[cur * rs + jm1] - go, Ee - ge);
                    float Iev = (i >= 3) ? std::max(He[im3 * rs + j] - go, Ie[im3 * rs + j] - ge) : -1e9f;
                    float hev = std::max(0.0f, std::max(pme + se, std::max(Ee, Iev)));
                    He[cur * rs + j] = hev; Ie[cur * rs + j] = Iev;
                    if (hev > best_e) best_e = hev;

                    if (compute_jnt) {
                        float pmj = 0.0f;
                        if (i >= 3) pmj = std::max(pmj, Hj[im3 * rs + jm1]);
                        if (i >= 2) pmj = std::max(pmj, Hj[im2 * rs + jm1] - fs);
                        if (i >= 4) pmj = std::max(pmj, Hj[im4 * rs + jm1] - fs);
                        Ej = std::max(Hj[cur * rs + jm1] - go, Ej - ge);
                        float Ijv = (i >= 3) ? std::max(Hj[im3 * rs + j] - go, Ij[im3 * rs + j] - ge) : -1e9f;
                        float hjv = std::max(0.0f, std::max(pmj + sj, std::max(Ej, Ijv)));
                        Hj[cur * rs + j] = hjv; Ij[cur * rs + j] = Ijv;
                        if (hjv > best_j) best_j = hjv;
                    }
                }
            }
            out_evo[k] = best_e; if (compute_jnt) out_jnt[k] = best_j;
        }
    }
#endif
}

// =============================================================================
// 2. UNGAPPED DIAGONAL EXTENSION (BIDIRECTIONAL compBias) + STANDARD & LARGE-DB PREFILTERS
// =============================================================================
static inline float ungapped_diag_dual(
    const uint8_t* q_aa, const uint8_t* q_3d, const float* q_al, const float* q_bi,
    int32_t Lq, int32_t q_pos_nt,
    const uint8_t* t_aa, const uint8_t* t_3d, const uint8_t* t_bi, int32_t Lt, int32_t t_pos,
    const float* b62, const float* m3di
) {
    float sce = 0.0f, ble = 0.0f, scj = 0.0f, blj = 0.0f;
    int32_t qi = q_pos_nt, ti = t_pos;
    while (qi >= 0 && ti >= 0) {
        int qa = q_aa[qi], ta = t_aa[ti];
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = b62[ta * 20 + qa];
            float al = q_al[qi];
            float bi = (t_bi != nullptr) ? (0.5f * (q_bi[qi] + (float)t_bi[ti] * 0.02f)) : q_bi[qi];
            sj = (1.0f - al) * se + al * (m3di[(int)q_3d[qi] * 20 + t_3d[ti]] - bi);
        }
        sce += se; scj += sj;
        if (sce > ble) ble = sce;
        if (scj > blj) blj = scj;
        if ((ble - sce > 5.5f) && (blj - scj > 5.5f)) break;
        qi -= 3; ti -= 1;
    }
    sce = 0.0f; float bre = 0.0f; scj = 0.0f; float brj = 0.0f;
    qi = q_pos_nt + 3; ti = t_pos + 1;
    while (qi < Lq && ti < Lt) {
        int qa = q_aa[qi], ta = t_aa[ti];
        float se, sj;
        if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
        else {
            se = b62[ta * 20 + qa];
            float al = q_al[qi];
            float bi = (t_bi != nullptr) ? (0.5f * (q_bi[qi] + (float)t_bi[ti] * 0.02f)) : q_bi[qi];
            sj = (1.0f - al) * se + al * (m3di[(int)q_3d[qi] * 20 + t_3d[ti]] - bi);
        }
        sce += se; scj += sj;
        if (sce > bre) bre = sce;
        if (scj > brj) brj = scj;
        if ((bre - sce > 5.5f) && (brj - scj > 5.5f)) break;
        qi += 3; ti += 1;
    }
    float ue = ble + bre, uj = blj + brj;
    return (ue > uj) ? ue : uj;
}

void prefilter_v4_cpp(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat, const float* q_conf_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di,
    const uint8_t* aa2m11, const uint8_t* top3_3di, const float* top3_3di_w,
    const int64_t* m11_ind, const uint32_t* m11_t, const uint16_t* m11_p,
    const int64_t* m11s_ind, const uint32_t* m11s_t, const uint16_t* m11s_p,
    const int64_t* d4_ind, const uint32_t* d4_t, const uint16_t* d4_p,
    const int64_t* d5s_ind, const uint32_t* d5s_t, const uint16_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, int32_t two_hit_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t* cand_t, float* cand_s
) {
    for (int64_t i = 0; i < (int64_t)W * top_k_out; ++i) { cand_t[i] = -1; cand_s[i] = 0.0f; }
    if (W <= 0 || n_targets <= 0) return;

    #pragma omp parallel
    {
        std::vector<float> b1_sc(n_targets, 0.0f), b2_sc(n_targets, 0.0f);
        std::vector<int32_t> b1_diag(n_targets, 0), b2_diag(n_targets, -999999);
        std::vector<int32_t> seen_stamp(n_targets, 0), last_diag(n_targets, -999999);
        std::vector<int32_t> hit_stamp(n_targets, 0), hit_diag(n_targets, -999999);
        std::vector<int32_t> touched(n_targets);
        int32_t stamp = 0;

        auto process_list = [&](const uint32_t* pt, const uint16_t* pp, int64_t ls, int64_t le,
                                const uint8_t* q_aa_w, const uint8_t* q_3d_w, const float* q_al_w, const float* q_bi_w,
                                int32_t q_len, int32_t pos, int32_t q_aa_pos, int32_t& n_touched) {
            int64_t df = le - ls;
            if (df <= 0 || df > max_df) return;
            bool need_two_hit = (df > two_hit_df);
            for (int64_t idx = ls; idx < le; ++idx) {
                int32_t tid = (int32_t)pt[idx], tpos = (int32_t)pp[idx], diag = q_aa_pos - tpos;
                if (need_two_hit) {
                    if (hit_stamp[tid] != stamp) { hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue; }
                    int32_t ddh = std::abs(diag - hit_diag[tid]); hit_diag[tid] = diag;
                    if (ddh > 24) continue;
                }
                if (seen_stamp[tid] == stamp && std::abs(diag - last_diag[tid]) <= 2) continue;
                int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                float u = ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos,
                                             t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di);
                if (seen_stamp[tid] != stamp) {
                    seen_stamp[tid] = stamp; b1_sc[tid] = u; b1_diag[tid] = diag;
                    b2_sc[tid] = 0.0f; b2_diag[tid] = -999999; last_diag[tid] = diag;
                    touched[n_touched++] = tid;
                } else {
                    last_diag[tid] = diag;
                    int32_t dd1 = std::abs(diag - b1_diag[tid]);
                    if (dd1 <= 3) { if (u > b1_sc[tid]) { b1_sc[tid] = u; b1_diag[tid] = diag; } }
                    else if (dd1 <= 60) {
                        if (u > b1_sc[tid]) { b2_sc[tid] = b1_sc[tid]; b2_diag[tid] = b1_diag[tid]; b1_sc[tid] = u; b1_diag[tid] = diag; }
                        else if (u > b2_sc[tid]) { b2_sc[tid] = u; b2_diag[tid] = diag; }
                    } else if (u > b1_sc[tid]) { b1_sc[tid] = u; b1_diag[tid] = diag; b2_sc[tid] = 0.0f; b2_diag[tid] = -999999; }
                }
            }
        };

        #pragma omp for schedule(dynamic, 8)
        for (int32_t wi = 0; wi < W; ++wi) {
            ++stamp; int32_t n_touched = 0;
            int32_t qi = win_q_idx[wi], q_off = win_q_off[wi], q_len = win_q_len[wi];
            int64_t qs = q_offsets[qi] + q_off;
            const uint8_t* q_aa_w = q_aa_flat + qs; const uint8_t* q_3d_w = q_3di_flat + qs;
            const float* q_al_w = q_alpha_flat + qs; const float* q_bi_w = q_bias_flat + qs; const float* q_cf_w = q_conf_flat + qs;

            if (use_aa && q_len >= 18) {
                for (int32_t pos = 0; pos < q_len - 15; ++pos) {
                    int c0 = aa2m11[q_aa_w[pos]]; if (c0 >= 11) continue;
                    int c1 = aa2m11[q_aa_w[pos + 3]]; if (c1 >= 11) continue;
                    int c2 = aa2m11[q_aa_w[pos + 6]], c3 = aa2m11[q_aa_w[pos + 9]];
                    int c4 = aa2m11[q_aa_w[pos + 12]], c5 = aa2m11[q_aa_w[pos + 15]];
                    int32_t q_aa_pos = pos / 3;
                    if (c2 < 11 && c3 < 11 && c4 < 11) {
                        int32_t k1 = (((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4;
                        process_list(m11_t, m11_p, m11_ind[k1], m11_ind[k1 + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                    if (c3 < 11 && c4 < 11 && c5 < 11) {
                        int32_t k2 = (((c0 * 11 + c1) * 11 + c3) * 11 + c4) * 11 + c5;
                        process_list(m11s_t, m11s_p, m11s_ind[k2], m11s_ind[k2 + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                }
            }
            if (use_3di && q_len >= 15) {
                for (int32_t pos = 0; pos < q_len - 12; ++pos) {
                    if (q_aa_w[pos] >= 20 || q_aa_w[pos + 3] >= 20 || q_aa_w[pos + 6] >= 20 || q_aa_w[pos + 9] >= 20) continue;
                    float cm = 0.25f * (q_cf_w[pos] + q_cf_w[pos + 3] + q_cf_w[pos + 6] + q_cf_w[pos + 9]);
                    if (cm < 0.25f) continue;
                    int s0 = q_3d_w[pos], s1 = q_3d_w[pos + 3], s2 = q_3d_w[pos + 6], s3 = q_3d_w[pos + 9];
                    int32_t q_aa_pos = pos / 3;
                    int32_t k0 = ((s0 * 20 + s1) * 20 + s2) * 20 + s3;
                    process_list(d4_t, d4_p, d4_ind[k0], d4_ind[k0 + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    if (top3_3di_w[s0 * 3] >= 0.35f) {
                        int32_t ka = (((int)top3_3di[s0 * 3] * 20 + s1) * 20 + s2) * 20 + s3;
                        process_list(d4_t, d4_p, d4_ind[ka], d4_ind[ka + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                    if (top3_3di_w[s1 * 3] >= 0.35f) {
                        int32_t ka = ((s0 * 20 + (int)top3_3di[s1 * 3]) * 20 + s2) * 20 + s3;
                        process_list(d4_t, d4_p, d4_ind[ka], d4_ind[ka + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                    if (top3_3di_w[s2 * 3] >= 0.35f) {
                        int32_t ka = ((s0 * 20 + s1) * 20 + (int)top3_3di[s2 * 3]) * 20 + s3;
                        process_list(d4_t, d4_p, d4_ind[ka], d4_ind[ka + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                    if (top3_3di_w[s3 * 3] >= 0.35f) {
                        int32_t ka = ((s0 * 20 + s1) * 20 + s2) * 20 + (int)top3_3di[s3 * 3];
                        process_list(d4_t, d4_p, d4_ind[ka], d4_ind[ka + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                    if (q_aa_w[pos + 12] < 20) {
                        int s4 = q_3d_w[pos + 12];
                        int32_t ksp = ((s0 * 20 + s1) * 20 + s3) * 20 + s4;
                        process_list(d5s_t, d5s_p, d5s_ind[ksp], d5s_ind[ksp + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                }
            }

            int32_t* bt = cand_t + (int64_t)wi * top_k_out;
            float* bs = cand_s + (int64_t)wi * top_k_out;
            int32_t nk = 0, mi = 0; float mv = 0.0f;
            for (int32_t ti_i = 0; ti_i < n_touched; ++ti_i) {
                int32_t tid = touched[ti_i];
                float sc = b1_sc[tid] + (b2_sc[tid] > 2.8f ? 0.65f * b2_sc[tid] : 0.0f);
                if (sc < min_u_score) continue;
                if (nk < top_k_out) {
                    bt[nk] = tid; bs[nk] = sc; ++nk;
                    if (nk == top_k_out) { mv = bs[0]; mi = 0; for (int32_t k = 1; k < top_k_out; ++k) if (bs[k] < mv) { mv = bs[k]; mi = k; } }
                } else if (sc > mv) {
                    bt[mi] = tid; bs[mi] = sc; mv = bs[0]; mi = 0;
                    for (int32_t k = 1; k < top_k_out; ++k) if (bs[k] < mv) { mv = bs[k]; mi = k; }
                }
            }
        }
    }
}

// =============================================================================
// 2B. LARGE-DB HIGH-SPECIFICITY PREFILTER (>50k targets, e.g. 571k Swiss-Prot):
//     6-AA Murphy-11 (`111111` + spaced `1101111`, 1,771,561 buckets)
//     + 5-3Di (`11111`, 3,200,000 buckets) -> 11x-20x shorter lists, ZERO family starvation!
// =============================================================================
void prefilter_v5_large_cpp(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat, const float* q_conf_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const uint8_t* aa2m11,
    const int64_t* m6_ind, const uint32_t* m6_t, const uint16_t* m6_p,
    const int64_t* m6s_ind, const uint32_t* m6s_t, const uint16_t* m6s_p,
    const int64_t* d5_ind, const uint32_t* d5_t, const uint16_t* d5_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, int32_t two_hit_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t* cand_t, float* cand_s
) {
    for (int64_t i = 0; i < (int64_t)W * top_k_out; ++i) { cand_t[i] = -1; cand_s[i] = 0.0f; }
    if (W <= 0 || n_targets <= 0) return;

    #pragma omp parallel
    {
        std::vector<float> b1_sc(n_targets, 0.0f), b2_sc(n_targets, 0.0f);
        std::vector<int32_t> b1_diag(n_targets, 0), b2_diag(n_targets, -999999);
        std::vector<int32_t> seen_stamp(n_targets, 0), last_diag(n_targets, -999999);
        std::vector<int32_t> hit_stamp(n_targets, 0), hit_diag(n_targets, -999999);
        std::vector<int32_t> touched(n_targets);
        int32_t stamp = 0;

        auto process_list = [&](const uint32_t* pt, const uint16_t* pp, int64_t ls, int64_t le,
                                const uint8_t* q_aa_w, const uint8_t* q_3d_w, const float* q_al_w, const float* q_bi_w,
                                int32_t q_len, int32_t pos, int32_t q_aa_pos, int32_t& n_touched) {
            int64_t df = le - ls;
            if (df <= 0 || df > max_df) return;
            bool need_two_hit = (df > two_hit_df);
            for (int64_t idx = ls; idx < le; ++idx) {
                int32_t tid = (int32_t)pt[idx], tpos = (int32_t)pp[idx], diag = q_aa_pos - tpos;
                if (need_two_hit) {
                    if (hit_stamp[tid] != stamp) { hit_stamp[tid] = stamp; hit_diag[tid] = diag; continue; }
                    int32_t ddh = std::abs(diag - hit_diag[tid]); hit_diag[tid] = diag;
                    if (ddh > 24) continue;
                }
                if (seen_stamp[tid] == stamp && std::abs(diag - last_diag[tid]) <= 2) continue;
                int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                float u = ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos,
                                             t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di);
                if (seen_stamp[tid] != stamp) {
                    seen_stamp[tid] = stamp; b1_sc[tid] = u; b1_diag[tid] = diag;
                    b2_sc[tid] = 0.0f; b2_diag[tid] = -999999; last_diag[tid] = diag;
                    touched[n_touched++] = tid;
                } else {
                    last_diag[tid] = diag;
                    int32_t dd1 = std::abs(diag - b1_diag[tid]);
                    if (dd1 <= 3) { if (u > b1_sc[tid]) { b1_sc[tid] = u; b1_diag[tid] = diag; } }
                    else if (dd1 <= 60) {
                        if (u > b1_sc[tid]) { b2_sc[tid] = b1_sc[tid]; b2_diag[tid] = b1_diag[tid]; b1_sc[tid] = u; b1_diag[tid] = diag; }
                        else if (u > b2_sc[tid]) { b2_sc[tid] = u; b2_diag[tid] = diag; }
                    } else if (u > b1_sc[tid]) { b1_sc[tid] = u; b1_diag[tid] = diag; b2_sc[tid] = 0.0f; b2_diag[tid] = -999999; }
                }
            }
        };

        #pragma omp for schedule(dynamic, 8)
        for (int32_t wi = 0; wi < W; ++wi) {
            ++stamp; int32_t n_touched = 0;
            int32_t qi = win_q_idx[wi], q_off = win_q_off[wi], q_len = win_q_len[wi];
            int64_t qs = q_offsets[qi] + q_off;
            const uint8_t* q_aa_w = q_aa_flat + qs; const uint8_t* q_3d_w = q_3di_flat + qs;
            const float* q_al_w = q_alpha_flat + qs; const float* q_bi_w = q_bias_flat + qs; const float* q_cf_w = q_conf_flat + qs;

            if (use_aa && q_len >= 21) {
                for (int32_t pos = 0; pos < q_len - 18; ++pos) {
                    int c0 = aa2m11[q_aa_w[pos]]; if (c0 >= 11) continue;
                    int c1 = aa2m11[q_aa_w[pos + 3]]; if (c1 >= 11) continue;
                    int c2 = aa2m11[q_aa_w[pos + 6]], c3 = aa2m11[q_aa_w[pos + 9]];
                    int c4 = aa2m11[q_aa_w[pos + 12]], c5 = aa2m11[q_aa_w[pos + 15]], c6 = aa2m11[q_aa_w[pos + 18]];
                    int32_t q_aa_pos = pos / 3;
                    if (c2 < 11 && c3 < 11 && c4 < 11 && c5 < 11) {
                        int32_t k1 = ((((c0 * 11 + c1) * 11 + c2) * 11 + c3) * 11 + c4) * 11 + c5;
                        process_list(m6_t, m6_p, m6_ind[k1], m6_ind[k1 + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                    if (c3 < 11 && c4 < 11 && c5 < 11 && c6 < 11) {
                        int32_t k2 = ((((c0 * 11 + c1) * 11 + c3) * 11 + c4) * 11 + c5) * 11 + c6;
                        process_list(m6s_t, m6s_p, m6s_ind[k2], m6s_ind[k2 + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, q_aa_pos, n_touched);
                    }
                }
            }
            if (use_3di && q_len >= 15) {
                for (int32_t pos = 0; pos < q_len - 12; ++pos) {
                    if (q_aa_w[pos] >= 20 || q_aa_w[pos + 3] >= 20 || q_aa_w[pos + 6] >= 20 || q_aa_w[pos + 9] >= 20 || q_aa_w[pos + 12] >= 20) continue;
                    float cm = 0.2f * (q_cf_w[pos] + q_cf_w[pos + 3] + q_cf_w[pos + 6] + q_cf_w[pos + 9] + q_cf_w[pos + 12]);
                    if (cm < 0.25f) continue;
                    int s0 = q_3d_w[pos], s1 = q_3d_w[pos + 3], s2 = q_3d_w[pos + 6], s3 = q_3d_w[pos + 9], s4 = q_3d_w[pos + 12];
                    int32_t k5 = (((s0 * 20 + s1) * 20 + s2) * 20 + s3) * 20 + s4;
                    process_list(d5_t, d5_p, d5_ind[k5], d5_ind[k5 + 1], q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos, pos / 3, n_touched);
                }
            }

            int32_t* bt = cand_t + (int64_t)wi * top_k_out;
            float* bs = cand_s + (int64_t)wi * top_k_out;
            int32_t nk = 0, mi = 0; float mv = 0.0f;
            for (int32_t ti_i = 0; ti_i < n_touched; ++ti_i) {
                int32_t tid = touched[ti_i];
                float sc = b1_sc[tid] + (b2_sc[tid] > 2.8f ? 0.65f * b2_sc[tid] : 0.0f);
                if (sc < min_u_score) continue;
                if (nk < top_k_out) {
                    bt[nk] = tid; bs[nk] = sc; ++nk;
                    if (nk == top_k_out) { mv = bs[0]; mi = 0; for (int32_t k = 1; k < top_k_out; ++k) if (bs[k] < mv) { mv = bs[k]; mi = k; } }
                } else if (sc > mv) {
                    bt[mi] = tid; bs[mi] = sc; mv = bs[0]; mi = 0;
                    for (int32_t k = 1; k < top_k_out; ++k) if (bs[k] < mv) { mv = bs[k]; mi = k; }
                }
            }
        }
    }
}

// =============================================================================
// 3. COMPILED C++ OPENMP EXACT 3-STATE GOTOH AFFINE-GAP TRACEBACK (BIDIRECTIONAL t_bias)
// =============================================================================
void fsw3_v2_traceback_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat,
    const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    const float* rvq_cb_T, const float* b62_T, const float* m3di,
    float go, float ge, float fs, float stop_pen,
    int32_t* out_tb
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    #pragma omp parallel
    {
        std::vector<float> H, E_mat, I_mat;
        std::vector<uint8_t> bt;

        #pragma omp for schedule(dynamic, 16)
        for (int32_t k = 0; k < P; ++k) {
            int32_t* row = out_tb + (int64_t)k * 9;
            for (int z = 0; z < 9; ++z) row[z] = 0;

            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti];
            int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < 3 || Lt < 1) continue;

            size_t stride = (size_t)(Lt + 1);
            size_t need = (size_t)Lq * stride;
            if (H.size() < need) { H.resize(need); E_mat.resize(need); I_mat.resize(need); bt.resize(need); }

            const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs; const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts; const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;

            float best = 0.0f; int32_t bi = 0, bj = 0;

            for (int32_t i = 0; i < Lq; ++i) {
                int aa = q_aa[i];
                float al = q_al[i], om = 1.0f - al, qbi = q_bi[i];
                const float* rr = (aa < 20) ? (rvq_cb_T + aa * 64) : nullptr;
                const float* br = (aa < 20) ? (b62_T + aa * 20) : nullptr;
                const float* mr = (al > 0.0f) ? (m3di + (int)q_3d[i] * 20) : nullptr;

                size_t row_off = (size_t)i * stride;
                H[row_off] = 0.0f; E_mat[row_off] = -1e9f; I_mat[row_off] = -1e9f; bt[row_off] = 0;

                for (int32_t j = 1; j <= Lt; ++j) {
                    int32_t jm1 = j - 1;
                    float s_ij;
                    if (aa < 20) {
                        int ta = t_aa[jm1]; float s_evo = 0.0f;
                        if (ta < 20) {
                            uint16_t rc = t_rvq[jm1];
                            s_evo = br[ta] + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                  + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                        }
                        if (al > 0.0f) {
                            float b_val = has_tb ? (0.5f * (qbi + (float)t_bi[jm1] * 0.02f)) : qbi;
                            s_ij = om * s_evo + al * (mr[t_3d[jm1]] - b_val);
                        } else s_ij = s_evo;
                    } else if (aa == 20) s_ij = stop_pen;
                    else s_ij = -0.25f;

                    float prev_m = 0.0f; uint8_t m_src = 1;
                    if (i >= 3) { float v = H[(size_t)(i - 3) * stride + jm1]; if (v > prev_m) { prev_m = v; m_src = 1; } }
                    if (i >= 2) { float v = H[(size_t)(i - 2) * stride + jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 2; } }
                    if (i >= 4) { float v = H[(size_t)(i - 4) * stride + jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 3; } }
                    float m_val = prev_m + s_ij;

                    float eo = H[row_off + jm1] - go, ee = E_mat[row_off + jm1] - ge;
                    uint8_t e_ext_bit = (ee > eo) ? 0x08 : 0x00;
                    float e_val = (ee > eo) ? ee : eo;
                    E_mat[row_off + j] = e_val;

                    float i_val = -1e9f; uint8_t i_ext_bit = 0x00;
                    if (i >= 3) {
                        float io = H[(size_t)(i - 3) * stride + j] - go, ie = I_mat[(size_t)(i - 3) * stride + j] - ge;
                        if (ie > io) { i_val = ie; i_ext_bit = 0x10; } else i_val = io;
                    }
                    I_mat[row_off + j] = i_val;

                    float h_val = 0.0f; uint8_t code = 0;
                    if (m_val > h_val) { h_val = m_val; code = m_src; }
                    if (e_val > h_val) { h_val = e_val; code = 4; }
                    if (i_val > h_val) { h_val = i_val; code = 5; }
                    H[row_off + j] = h_val;
                    bt[row_off + j] = code | e_ext_bit | i_ext_bit;
                    if (h_val > best) { best = h_val; bi = i; bj = j; }
                }
            }

            if (best <= 0.0f || bj == 0) continue;
            int32_t ci = bi, cj = bj, q_end = bi, t_end = bj - 1, q_start = bi, t_start = bj - 1;
            int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
            while (ci >= 0 && cj >= 1) {
                uint8_t packed = bt[(size_t)ci * stride + cj];
                if (state == 0) {
                    if (H[(size_t)ci * stride + cj] <= 0.0f) break;
                    uint8_t code = packed & 0x07;
                    if (code == 0) break;
                    if (code <= 3) {
                        q_start = ci; t_start = cj - 1; ++alen;
                        if (q_aa[ci] == t_aa[cj - 1] && q_aa[ci] < 20) ++n_id; else ++n_mm;
                        if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                        int32_t step_i = (code == 1) ? 3 : ((code == 2) ? 2 : 4);
                        if (ci < step_i || cj == 1) break;
                        int32_t ni = ci - step_i, nj = cj - 1;
                        if (H[(size_t)ni * stride + nj] <= 0.0f) break;
                        ci = ni; cj = nj;
                    } else if (code == 4) { ++n_go; state = 4; }
                    else { ++n_go; state = 5; }
                } else if (state == 4) {
                    q_start = ci; t_start = cj - 1; ++alen;
                    bool keep_e = (packed & 0x08) != 0;
                    if (cj <= 1) break;
                    --cj; state = keep_e ? 4 : 0;
                } else {
                    q_start = ci; t_start = cj - 1; ++alen;
                    bool keep_i = (packed & 0x10) != 0;
                    if (ci < 3) break;
                    ci -= 3; state = keep_i ? 5 : 0;
                }
            }
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;
        }
    }
}

} // extern "C"
