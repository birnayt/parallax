#include <cstdint>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <atomic>
#ifdef _OPENMP
#include <omp.h>
#else
#include <thread>
#endif

// Portable multi-core dynamic chunk runner: uses OpenMP when compiled with -fopenmp,
// otherwise C++17 std::thread (gives macOS wheels multi-core speed with zero libomp dependency).
template <typename WorkerFn>
static inline void _parallax_parallel_chunks(int32_t n_items, int32_t chunk, WorkerFn&& worker) {
    if (n_items <= 0) return;
    if (chunk < 1) chunk = 1;
    std::atomic<int32_t> cursor{0};
    auto next_range = [&](int32_t& b0, int32_t& b1) -> bool {
        b0 = cursor.fetch_add(chunk, std::memory_order_relaxed);
        if (b0 >= n_items) return false;
        b1 = std::min(n_items, b0 + chunk);
        return true;
    };
#ifdef _OPENMP
    #pragma omp parallel
    {
        worker(next_range);
    }
#else
    int n_thr = (int)std::thread::hardware_concurrency();
    if (const char* env = std::getenv("OMP_NUM_THREADS")) {
        int ev = std::atoi(env);
        if (ev > 0) n_thr = ev;
    }
    if (n_thr < 1) n_thr = 1;
    int32_t n_chunks = (n_items + chunk - 1) / chunk;
    if (n_thr > n_chunks) n_thr = n_chunks;
    if (n_thr <= 1) {
        worker(next_range);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t)(n_thr - 1));
    for (int t = 1; t < n_thr; ++t) pool.emplace_back([&]() { worker(next_range); });
    worker(next_range);
    for (auto& th : pool) th.join();
#endif
}

extern "C" {

int32_t parallax_native_abi_version() { return 7; }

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

    _parallax_parallel_chunks(n_groups, 4, [&](auto&& _next) {
        std::vector<int16_t> He_buf, Ie_buf, Hj_buf, Ij_buf;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t g = _b0; g < _b1; ++g) {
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
                        if (aa < 22 && jm1 < lt[lane]) {
                            int64_t tj = reverse_target ? (ts[lane] + lt[lane] - 1 - jm1) : (ts[lane] + jm1);
                            int ta = t_aa_flat[tj];
                            if (aa == 20 || ta == 20) {
                                se_arr[lane] = i_stop; if (compute_jnt) sj_arr[lane] = i_stop;
                            } else if (aa >= 20 || ta >= 20) {
                                se_arr[lane] = i_unk; if (compute_jnt) sj_arr[lane] = i_unk;
                            } else {
                                uint16_t rc = t_rvq_flat[tj];
                                const int16_t* rr = rvq_row_l[lane];
                                int32_t s_evo = (int32_t)b62_row_l[lane][ta]
                                    + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                    + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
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
                            }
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
    });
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

    _parallax_parallel_chunks(n_groups, 4, [&](auto&& _next) {
        std::vector<int16_t> He_buf, Ie_buf, Hj_buf, Ij_buf;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t g = _b0; g < _b1; ++g) {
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
                        if (aa < 22 && jm1 < lt[lane]) {
                            int64_t tj = reverse_target ? (ts[lane] + lt[lane] - 1 - jm1) : (ts[lane] + jm1);
                            int ta = t_aa_flat[tj];
                            if (aa == 20 || ta == 20) {
                                se_arr[lane] = i_stop; if (compute_jnt) sj_arr[lane] = i_stop;
                            } else if (aa >= 20 || ta >= 20) {
                                se_arr[lane] = i_unk; if (compute_jnt) sj_arr[lane] = i_unk;
                            } else {
                                uint16_t rc = t_rvq_flat[tj];
                                const int16_t* rr = rvq_row_l[lane];
                                int32_t s_evo = (int32_t)b62_row_l[lane][ta]
                                    + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                    + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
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
                            }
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
    });
#else
    const bool has_tb = (t_bias_flat != nullptr);
    _parallax_parallel_chunks(P, 8, [&](auto&& _next) {
        std::vector<float> He, Ie, Hj, Ij;
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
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
                    int ta = t_aa_flat[tj];
                    if (aa == 20 || ta == 20) { se = stop_pen; sj = stop_pen; }
                    else if (aa >= 20 || ta >= 20) { se = -0.25f; sj = -0.25f; }
                    else {
                        uint16_t rc = t_rvq_flat[tj];
                        se = br[ta] + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                           + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                        if (compute_jnt && al > 0.0f) {
                            float bi = has_tb ? (0.5f * (qbi + (float)t_bias_flat[tj] * 0.02f)) : qbi;
                            sj = om * se + al * (mr[t_3di_flat[tj]] - bi);
                        } else sj = se;
                    }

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
    });
#endif
}

// =============================================================================
// 2. UNGAPPED DIAGONAL EXTENSION (BIDIRECTIONAL compBias) + UNIFIED PREFILTER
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


// =============================================================================
// 2. UNIFIED 1-HIT DUAL-ALPHABET PREFILTER (EXACT ORDER-INDEPENDENT PARITY WITH GPU)
//    4 spaced 6-M11 shapes (111111, 1101111, 1110111, 11010111) + 2 5-3Di shapes
//    (11111, 110111), exact 2-pass order-independent (b1, b2) accumulation with
//    u >= 2.0f, smooth b1 + 0.65*b2^2/(b2+2.8), and deterministic (sc, -tid) top-K.
// =============================================================================
struct PrefSlot {
    int32_t tid;
    int32_t seen_stamp;
    int32_t b1_diag;
    float b1_sc;
    float b2_sc;
};

static inline uint32_t _hash_tid(int32_t tid) {
    uint32_t x = (uint32_t)tid;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

void prefilter_unified_cpp(
    int32_t W,
    const int32_t* win_q_idx, const int32_t* win_q_off, const int32_t* win_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const uint8_t* aa2m11,
    const int64_t* m6_ind, const uint32_t* m6_t, const uint16_t* m6_p,
    const int64_t* m6s_ind, const uint32_t* m6s_t, const uint16_t* m6s_p,
    const int64_t* m6a_ind, const uint32_t* m6a_t, const uint16_t* m6a_p,
    const int64_t* m6b_ind, const uint32_t* m6b_t, const uint16_t* m6b_p,
    const int64_t* d5_ind, const uint32_t* d5_t, const uint16_t* d5_p,
    const int64_t* d5s_ind, const uint32_t* d5s_t, const uint16_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df,
    float min_u_score, int32_t use_aa, int32_t use_3di,
    int32_t* cand_t, float* cand_s
) {
    if (W <= 0 || n_targets <= 0) return;

    const int64_t* tbl_ind[6] = {m6_ind, m6s_ind, m6a_ind, m6b_ind, d5_ind, d5s_ind};
    const uint32_t* tbl_t[6]  = {m6_t,   m6s_t,   m6a_t,   m6b_t,   d5_t,   d5s_t};
    const uint16_t* tbl_p[6]  = {m6_p,   m6s_p,   m6a_p,   m6b_p,   d5_p,   d5s_p};

    _parallax_parallel_chunks(W, 4, [&](auto&& _next) {
        uint32_t cap = 4096u;
        uint32_t mask = cap - 1u;
        std::vector<PrefSlot> tbl(cap);
        for (uint32_t i = 0; i < cap; ++i) { tbl[i].tid = -1; tbl[i].seen_stamp = 0; }
        std::vector<int32_t> touched_idx;
        touched_idx.reserve(4096);
        int32_t stamp = 0;
        uint32_t used_entries = 0;

        auto grow_table = [&]() {
            uint32_t new_cap = cap * 2u;
            uint32_t new_mask = new_cap - 1u;
            std::vector<PrefSlot> ntbl(new_cap);
            for (uint32_t i = 0; i < new_cap; ++i) { ntbl[i].tid = -1; ntbl[i].seen_stamp = 0; }
            touched_idx.clear();
            for (uint32_t i = 0; i < cap; ++i) {
                if (tbl[i].seen_stamp == stamp) {
                    uint32_t h = _hash_tid(tbl[i].tid) & new_mask;
                    while (ntbl[h].tid != -1) h = (h + 1u) & new_mask;
                    ntbl[h] = tbl[i];
                    touched_idx.push_back((int32_t)h);
                }
            }
            tbl.swap(ntbl);
            cap = new_cap;
            mask = new_mask;
        };

        auto find_or_insert = [&](int32_t tid) -> PrefSlot* {
            if (used_entries * 5u >= cap * 3u) grow_table();
            uint32_t h = _hash_tid(tid) & mask;
            while (true) {
                PrefSlot& sl = tbl[h];
                if (sl.seen_stamp != stamp) {
                    sl.tid = tid; sl.seen_stamp = 0;
                    ++used_entries;
                    return &sl;
                }
                if (sl.tid == tid) return &sl;
                h = (h + 1u) & mask;
            }
        };

        auto find_existing = [&](int32_t tid) -> PrefSlot* {
            uint32_t h = _hash_tid(tid) & mask;
            while (true) {
                PrefSlot& sl = tbl[h];
                if (sl.seen_stamp != stamp) return nullptr;
                if (sl.tid == tid) return &sl;
                h = (h + 1u) & mask;
            }
        };

        auto eval_key = [&](int t_i, int32_t pos, const uint8_t* q_aa_w, const uint8_t* q_3d_w) -> int32_t {
            if (t_i == 0) {
                int c0 = aa2m11[q_aa_w[pos]], c1 = aa2m11[q_aa_w[pos+3]], c2 = aa2m11[q_aa_w[pos+6]];
                int c3 = aa2m11[q_aa_w[pos+9]], c4 = aa2m11[q_aa_w[pos+12]], c5 = aa2m11[q_aa_w[pos+15]];
                if (c0<11 && c1<11 && c2<11 && c3<11 && c4<11 && c5<11)
                    return ((((c0*11 + c1)*11 + c2)*11 + c3)*11 + c4)*11 + c5;
            } else if (t_i == 1) {
                int c0 = aa2m11[q_aa_w[pos]], c1 = aa2m11[q_aa_w[pos+3]], c3 = aa2m11[q_aa_w[pos+9]];
                int c4 = aa2m11[q_aa_w[pos+12]], c5 = aa2m11[q_aa_w[pos+15]], c6 = aa2m11[q_aa_w[pos+18]];
                if (c0<11 && c1<11 && c3<11 && c4<11 && c5<11 && c6<11)
                    return ((((c0*11 + c1)*11 + c3)*11 + c4)*11 + c5)*11 + c6;
            } else if (t_i == 2) {
                int c0 = aa2m11[q_aa_w[pos]], c1 = aa2m11[q_aa_w[pos+3]], c2 = aa2m11[q_aa_w[pos+6]];
                int c4 = aa2m11[q_aa_w[pos+12]], c5 = aa2m11[q_aa_w[pos+15]], c6 = aa2m11[q_aa_w[pos+18]];
                if (c0<11 && c1<11 && c2<11 && c4<11 && c5<11 && c6<11)
                    return ((((c0*11 + c1)*11 + c2)*11 + c4)*11 + c5)*11 + c6;
            } else if (t_i == 3) {
                int c0 = aa2m11[q_aa_w[pos]], c1 = aa2m11[q_aa_w[pos+3]], c3 = aa2m11[q_aa_w[pos+9]];
                int c5 = aa2m11[q_aa_w[pos+15]], c6 = aa2m11[q_aa_w[pos+18]], c7 = aa2m11[q_aa_w[pos+21]];
                if (c0<11 && c1<11 && c3<11 && c5<11 && c6<11 && c7<11)
                    return ((((c0*11 + c1)*11 + c3)*11 + c5)*11 + c6)*11 + c7;
            } else if (t_i == 4) {
                if (q_aa_w[pos]<20 && q_aa_w[pos+3]<20 && q_aa_w[pos+6]<20 && q_aa_w[pos+9]<20 && q_aa_w[pos+12]<20)
                    return (((((int)q_3d_w[pos]*20 + q_3d_w[pos+3])*20 + q_3d_w[pos+6])*20 + q_3d_w[pos+9])*20 + q_3d_w[pos+12]);
            } else {
                if (q_aa_w[pos]<20 && q_aa_w[pos+3]<20 && q_aa_w[pos+9]<20 && q_aa_w[pos+12]<20 && q_aa_w[pos+15]<20)
                    return (((((int)q_3d_w[pos]*20 + q_3d_w[pos+3])*20 + q_3d_w[pos+9])*20 + q_3d_w[pos+12])*20 + q_3d_w[pos+15]);
            }
            return -1;
        };

        std::vector<std::pair<float, int32_t>> top_buf;
        top_buf.reserve(4096);

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t wi = _b0; wi < _b1; ++wi) {
            if (++stamp >= 2000000000) {
                for (uint32_t i = 0; i < cap; ++i) tbl[i].seen_stamp = 0;
                stamp = 1;
            }
            touched_idx.clear();
            used_entries = 0;

            int32_t qi = win_q_idx[wi], q_off = win_q_off[wi], q_len = win_q_len[wi];
            int64_t qs = q_offsets[qi] + q_off;
            const uint8_t* q_aa_w = q_aa_flat + qs;
            const uint8_t* q_3d_w = q_3di_flat + qs;
            const float* q_al_w = q_alpha_flat + qs;
            const float* q_bi_w = q_bias_flat + qs;

            for (int pass = 0; pass < 2; ++pass) {
                if (pass == 1 && touched_idx.empty()) break;
                for (int t_i = 0; t_i < 6; ++t_i) {
                    if (t_i < 4 && !use_aa) continue;
                    if (t_i >= 4 && !use_3di) continue;
                    int32_t max_pos = (t_i == 0) ? (q_len - 15)
                                    : ((t_i == 1 || t_i == 2) ? (q_len - 18)
                                    : ((t_i == 3) ? (q_len - 21)
                                    : ((t_i == 4) ? (q_len - 12) : (q_len - 15))));
                    if (max_pos <= 0) continue;
                    const int64_t* indp = tbl_ind[t_i];
                    const uint32_t* pt = tbl_t[t_i];
                    const uint16_t* pp = tbl_p[t_i];
                    for (int32_t pos = 0; pos < max_pos; ++pos) {
                        int32_t key = eval_key(t_i, pos, q_aa_w, q_3d_w);
                        if (key < 0) continue;
                        int64_t ls = indp[key], le = indp[key + 1];
                        int64_t df = le - ls;
                        if (df <= 0 || df > max_df) continue;
                        int32_t q_aa_pos = pos / 3;
                        for (int64_t idx = ls; idx < le; ++idx) {
                            int32_t tid = (int32_t)pt[idx];
                            int32_t tpos = (int32_t)pp[idx];
                            int32_t diag = q_aa_pos - tpos;
                            if (pass == 0) {
                                int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                                float u = ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos,
                                                             t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di);
                                if (u >= 2.0f) {
                                    PrefSlot* sl = find_or_insert(tid);
                                    if (sl->seen_stamp != stamp) {
                                        sl->seen_stamp = stamp;
                                        sl->b1_sc = u;
                                        sl->b1_diag = diag;
                                        sl->b2_sc = 0.0f;
                                        touched_idx.push_back((int32_t)(sl - tbl.data()));
                                    } else if (u > sl->b1_sc || (u == sl->b1_sc && diag > sl->b1_diag)) {
                                        sl->b1_sc = u;
                                        sl->b1_diag = diag;
                                    }
                                }
                            } else {
                                PrefSlot* sl = find_existing(tid);
                                if (sl == nullptr) continue;
                                int32_t dd = std::abs(diag - sl->b1_diag);
                                if (dd <= 3 || dd > 60) continue;
                                int64_t ts = t_offsets[tid], te = t_offsets[tid + 1];
                                const uint8_t* tb_ptr = (t_bias_flat != nullptr) ? (t_bias_flat + ts) : nullptr;
                                float u = ungapped_diag_dual(q_aa_w, q_3d_w, q_al_w, q_bi_w, q_len, pos,
                                                             t_aa_flat + ts, t_3di_flat + ts, tb_ptr, (int32_t)(te - ts), tpos, b62, m3di);
                                if (u >= 2.0f && u > sl->b2_sc) sl->b2_sc = u;
                            }
                        }
                    }
                }
            }

            top_buf.clear();
            for (int32_t idx_s : touched_idx) {
                const PrefSlot& sl = tbl[idx_s];
                float b2 = sl.b2_sc;
                float sc = sl.b1_sc + 0.65f * (b2 * b2) / (b2 + 2.8f);
                if (sc >= min_u_score) top_buf.push_back({sc, sl.tid});
            }
            int32_t* out_t = cand_t + (int64_t)wi * top_k_out;
            float* out_s = cand_s + (int64_t)wi * top_k_out;
            for (int32_t k = 0; k < top_k_out; ++k) { out_t[k] = -1; out_s[k] = 0.0f; }

            auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            int32_t nk = std::min((int32_t)top_buf.size(), top_k_out);
            if (nk > 0) {
                if ((int32_t)top_buf.size() > nk)
                    std::partial_sort(top_buf.begin(), top_buf.begin() + nk, top_buf.end(), cmp);
                else
                    std::sort(top_buf.begin(), top_buf.end(), cmp);
                for (int32_t k = 0; k < nk; ++k) { out_t[k] = top_buf[k].second; out_s[k] = top_buf[k].first; }
            }
        }
    });
}

// =============================================================================
// 3. FAST 1-BYTE/CELL L1-RING-BUFFER EXACT 3-STATE GOTOH AFFINE-GAP TRACEBACK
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
    _parallax_parallel_chunks(P, 16, [&](auto&& _next) {
        std::vector<float> H_ring, I_ring;
        std::vector<uint8_t> bt;

        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t* row = out_tb + (int64_t)k * 9;
            for (int z = 0; z < 9; ++z) row[z] = 0;

            int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[qi] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti];
            int32_t Lt = (int32_t)(t_offsets[ti + 1] - ts);
            if (Lq < 3 || Lt < 1) continue;

            size_t stride = (size_t)(Lt + 1);
            size_t ring_need = 8 * stride;
            if (H_ring.size() < ring_need) { H_ring.resize(ring_need); I_ring.resize(ring_need); }
            size_t bt_need = (size_t)Lq * stride;
            if (bt.size() < bt_need) bt.resize(bt_need);

            const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* q_3d = q_3di_flat + qs;
            const float* q_al = q_alpha_flat + qs; const float* q_bi = q_bias_flat + qs;
            const uint8_t* t_aa = t_aa_flat + ts; const uint8_t* t_3d = t_3di_flat + ts;
            const uint16_t* t_rvq = t_rvq_flat + ts;
            const uint8_t* t_bi = has_tb ? (t_bias_flat + ts) : nullptr;

            float best = 0.0f; int32_t bi = 0, bj = 0;

            for (int32_t i = 0; i < Lq; ++i) {
                int cur = i & 7, im2 = (i - 2) & 7, im3 = (i - 3) & 7, im4 = (i - 4) & 7;
                float* H_cur = H_ring.data() + cur * stride;
                float* I_cur = I_ring.data() + cur * stride;
                const float* H_m2 = H_ring.data() + im2 * stride;
                const float* H_m3 = H_ring.data() + im3 * stride;
                const float* H_m4 = H_ring.data() + im4 * stride;
                const float* I_m3 = I_ring.data() + im3 * stride;
                uint8_t* bt_row = bt.data() + (size_t)i * stride;

                H_cur[0] = 0.0f; I_cur[0] = -1e9f; bt_row[0] = 0;
                float E_prev = -1e9f;
                float H_prev = 0.0f;

                int aa = q_aa[i];
                float al = q_al[i], om = 1.0f - al, qbi = q_bi[i];
                const float* rr = (aa < 20) ? (rvq_cb_T + aa * 64) : nullptr;
                const float* br = (aa < 20) ? (b62_T + aa * 20) : nullptr;
                const float* mr = (al > 0.0f) ? (m3di + (int)q_3d[i] * 20) : nullptr;
                const bool has_m2 = (i >= 2), has_m3 = (i >= 3), has_m4 = (i >= 4);

                if (aa < 20 && !(al > 0.0f)) {
                    for (int32_t j = 1; j <= Lt; ++j) {
                        int32_t jm1 = j - 1;
                        int ta = t_aa[jm1];
                        float s_ij;
                        if (ta == 20) { s_ij = stop_pen; }
                        else if (ta >= 20) { s_ij = -0.25f; }
                        else {
                            uint16_t rc = t_rvq[jm1];
                            s_ij = br[ta] + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                 + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                        }
                        float prev_m = 0.0f; uint8_t m_src = 1;
                        if (has_m3) { float v = H_m3[jm1]; if (v > prev_m) { prev_m = v; m_src = 1; } }
                        if (has_m2) { float v = H_m2[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 2; } }
                        if (has_m4) { float v = H_m4[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 3; } }
                        float m_val = prev_m + s_ij;

                        float eo = H_prev - go, ee = E_prev - ge;
                        uint8_t e_ext_bit = (ee > eo) ? 0x08 : 0x00;
                        float e_val = (ee > eo) ? ee : eo;
                        E_prev = e_val;

                        float i_val = -1e9f; uint8_t i_ext_bit = 0x00;
                        if (has_m3) {
                            float io = H_m3[j] - go, ie = I_m3[j] - ge;
                            if (ie > io) { i_val = ie; i_ext_bit = 0x10; } else i_val = io;
                        }
                        I_cur[j] = i_val;

                        float h_val = 0.0f; uint8_t code = 0;
                        if (m_val > h_val) { h_val = m_val; code = m_src; }
                        if (e_val > h_val) { h_val = e_val; code = 4; }
                        if (i_val > h_val) { h_val = i_val; code = 5; }
                        H_cur[j] = h_val; H_prev = h_val;
                        bt_row[j] = code | e_ext_bit | i_ext_bit;
                        if (h_val > best) { best = h_val; bi = i; bj = j; }
                    }
                } else {
                    for (int32_t j = 1; j <= Lt; ++j) {
                        int32_t jm1 = j - 1;
                        float s_ij;
                        int ta = t_aa[jm1];
                        if (aa == 20 || ta == 20) s_ij = stop_pen;
                        else if (aa >= 20 || ta >= 20) s_ij = -0.25f;
                        else {
                            uint16_t rc = t_rvq[jm1];
                            float s_evo = br[ta] + rr[rc & 15] + rr[16 + ((rc >> 4) & 15)]
                                        + rr[32 + ((rc >> 8) & 15)] + rr[48 + ((rc >> 12) & 15)];
                            float b_val = has_tb ? (0.5f * (qbi + (float)t_bi[jm1] * 0.02f)) : qbi;
                            s_ij = om * s_evo + al * (mr[t_3d[jm1]] - b_val);
                        }

                        float prev_m = 0.0f; uint8_t m_src = 1;
                        if (has_m3) { float v = H_m3[jm1]; if (v > prev_m) { prev_m = v; m_src = 1; } }
                        if (has_m2) { float v = H_m2[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 2; } }
                        if (has_m4) { float v = H_m4[jm1] - fs; if (v > prev_m) { prev_m = v; m_src = 3; } }
                        float m_val = prev_m + s_ij;

                        float eo = H_prev - go, ee = E_prev - ge;
                        uint8_t e_ext_bit = (ee > eo) ? 0x08 : 0x00;
                        float e_val = (ee > eo) ? ee : eo;
                        E_prev = e_val;

                        float i_val = -1e9f; uint8_t i_ext_bit = 0x00;
                        if (has_m3) {
                            float io = H_m3[j] - go, ie = I_m3[j] - ge;
                            if (ie > io) { i_val = ie; i_ext_bit = 0x10; } else i_val = io;
                        }
                        I_cur[j] = i_val;

                        float h_val = 0.0f; uint8_t code = 0;
                        if (m_val > h_val) { h_val = m_val; code = m_src; }
                        if (e_val > h_val) { h_val = e_val; code = 4; }
                        if (i_val > h_val) { h_val = i_val; code = 5; }
                        H_cur[j] = h_val; H_prev = h_val;
                        bt_row[j] = code | e_ext_bit | i_ext_bit;
                        if (h_val > best) { best = h_val; bi = i; bj = j; }
                    }
                }
            }

            if (best <= 0.0f || bj == 0) continue;
            int32_t ci = bi, cj = bj, q_end = bi, t_end = bj - 1, q_start = bi, t_start = bj - 1;
            int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
            while (ci >= 0 && cj >= 1) {
                uint8_t packed = bt[(size_t)ci * stride + cj];
                if (state == 0) {
                    uint8_t code = packed & 0x07;
                    if (code == 0) break;
                    if (code <= 3) {
                        q_start = ci; t_start = cj - 1; ++alen;
                        if (q_aa[ci] == t_aa[cj - 1] && q_aa[ci] < 20) ++n_id; else ++n_mm;
                        if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                        int32_t step_i = (code == 1) ? 3 : ((code == 2) ? 2 : 4);
                        if (ci < step_i || cj == 1) break;
                        ci -= step_i; --cj;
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
    });
}

// =============================================================================
// 4. UNGATED CONTINUOUS C++ OPENMP NEWTON-RAPHSON YU-ALTSCHUL SOLVER
//    Zero KL gate: evaluates exact MGF convexity M_qt(lam_bg) <= 1.0 on every pair.
// =============================================================================
static inline double _mgf_root_newton_cpp(const double* pi_q, const float* t_pssm, int32_t Lt) {
    double exp_s = 0.0;
    for (int32_t j = 0; j < Lt; ++j) {
        const float* row = t_pssm + (size_t)j * 20;
        double re = 0.0;
        for (int a = 0; a < 20; ++a) re += pi_q[a] * (double)row[a];
        exp_s += re;
    }
    exp_s /= (double)Lt;
    // Exact Karlin-Altschul mathematical domain boundary: positive root exists iff E[S] < 0
    if (exp_s >= -1e-6) return 0.05;

    double lo = 0.02, hi = 3.0;
    double x = 0.90;
    const double inv_Lt = 1.0 / (double)Lt;
    for (int it = 0; it < 20; ++it) {
        double f = 0.0, df = 0.0;
        for (int32_t j = 0; j < Lt; ++j) {
            const float* row = t_pssm + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) {
                double s = (double)row[a];
                double v = x * s;
                if (v > 25.0) v = 25.0;
                double w = pi_q[a] * std::exp(v);
                f += w;
                df += w * s;
            }
        }
        f = f * inv_Lt - 1.0;
        df *= inv_Lt;
        if (std::fabs(f) < 1e-7) return x;
        if (f > 0.0) hi = x; else lo = x;
        if (hi - lo < 1e-6) return 0.5 * (lo + hi);
        double x_new = (std::fabs(df) > 1e-12) ? (x - f / df) : (0.5 * (lo + hi));
        if (x_new <= lo || x_new >= hi) x = 0.5 * (lo + hi);
        else x = x_new;
    }
    return x;
}

void solve_yu_altschul_batch_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint16_t* t_rvq_flat,
    const float* rvq_cb, const float* b62, const float* aa_bg_f32,
    float lam0, int32_t is_protein, float* out
) {
    if (P <= 0) return;
    double bg[20];
    for (int a = 0; a < 20; ++a) bg[a] = (double)aa_bg_f32[a];

    // Precompute unique target (lam_bg, avg_exp_at_bg[20]) ONCE per unique target!
    // Exact MGF identity: (1/Lt) sum_j sum_a pi_q[a] exp(lam_bg * s_{j,a}) == sum_a pi_q[a] * avg_exp[a] -> O(20) check!
    std::vector<int32_t> uniq_t(pair_t_idx, pair_t_idx + P);
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    int32_t U = (int32_t)uniq_t.size();
    std::vector<double> u_lam_bg(U, 0.0);
    std::vector<double> u_avg_exp((size_t)U * 20, 0.0);

    _parallax_parallel_chunks(U, 32, [&](auto&& _next) {
        std::vector<float> t_pssm;
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t ui = _b0; ui < _b1; ++ui) {
            int32_t ti = uniq_t[ui];
            int64_t ts = t_offsets[ti], te = t_offsets[ti + 1];
            int32_t Lt = (int32_t)(te - ts);
            if (Lt <= 0) continue;
            if (t_pssm.size() < (size_t)Lt * 20) t_pssm.resize((size_t)Lt * 20);
            int32_t nv = 0;
            for (int32_t j = 0; j < Lt; ++j) {
                int ta = t_aa_flat[ts + j]; if (ta >= 20) continue;
                uint16_t rc = t_rvq_flat[ts + j];
                const float* br = b62 + ta * 20;
                const float* c0 = rvq_cb + (rc & 15) * 20;
                const float* c1 = rvq_cb + (16 + ((rc >> 4) & 15)) * 20;
                const float* c2 = rvq_cb + (32 + ((rc >> 8) & 15)) * 20;
                const float* c3 = rvq_cb + (48 + ((rc >> 12) & 15)) * 20;
                float* dst = t_pssm.data() + (size_t)nv * 20;
                for (int a = 0; a < 20; ++a) dst[a] = br[a] + c0[a] + c1[a] + c2[a] + c3[a];
                ++nv;
            }
            if (nv <= 0) continue;
            double lb = _mgf_root_newton_cpp(bg, t_pssm.data(), nv);
            u_lam_bg[ui] = lb;
            if (lb > 1e-6) {
                double* ae = u_avg_exp.data() + (size_t)ui * 20;
                const double inv_Lt = 1.0 / (double)nv;
                for (int32_t j = 0; j < nv; ++j) {
                    const float* row = t_pssm.data() + (size_t)j * 20;
                    for (int a = 0; a < 20; ++a) {
                        double v = lb * (double)row[a];
                        if (v > 25.0) v = 25.0;
                        ae[a] += std::exp(v);
                    }
                }
                for (int a = 0; a < 20; ++a) ae[a] *= inv_Lt;
            }
        }
    });

    _parallax_parallel_chunks(P, 64, [&](auto&& _next) {
        std::vector<float> t_pssm;
        int32_t _b0, _b1;
        while (_next(_b0, _b1))
        for (int32_t k = _b0; k < _b1; ++k) {
            int32_t si = pair_q_idx[k], ti = pair_t_idx[k];
            int64_t qs = q_offsets[si] + pair_q_off[k];
            int32_t Lq = pair_q_len[k];
            int64_t ts = t_offsets[ti], te = t_offsets[ti + 1];
            int32_t Lt = (int32_t)(te - ts);
            if (Lq <= 0 || Lt <= 0) { out[k] = lam0; continue; }

            double q_cnt[20] = {0.0};
            double q_n = 0.0;
            const uint8_t* qa = q_aa_flat + qs;
            for (int32_t ii = 0; ii < Lq; ++ii) {
                int a = qa[ii];
                if (a < 20) { q_cnt[a] += 1.0; q_n += 1.0; }
            }
            if (q_n <= 0.0) { out[k] = lam0; continue; }

            double l_eff = is_protein ? q_n : (q_n / 3.0);
            double sq = std::sqrt(std::max(1.0, l_eff));
            double beta = sq / (l_eff + sq);
            double omb = 1.0 - beta;
            double pi_q[20];
            for (int a = 0; a < 20; ++a) pi_q[a] = omb * (q_cnt[a] / q_n) + beta * bg[a];

            // O(log U) lookup + O(20) exact convexity short-circuit (zero PSSM decode when M_qt(lam_bg) <= 1.0!)
            int32_t ui = (int32_t)(std::lower_bound(uniq_t.begin(), uniq_t.end(), ti) - uniq_t.begin());
            double lam_bg = u_lam_bg[ui];
            if (lam_bg <= 1e-6) { out[k] = lam0; continue; }
            const double* ae = u_avg_exp.data() + (size_t)ui * 20;
            double mgf_at_bg = 0.0;
            for (int a = 0; a < 20; ++a) mgf_at_bg += pi_q[a] * ae[a];
            if (mgf_at_bg <= 1.0) { out[k] = lam0; continue; }

            if (t_pssm.size() < (size_t)Lt * 20) t_pssm.resize((size_t)Lt * 20);
            int32_t nv = 0;
            for (int32_t j = 0; j < Lt; ++j) {
                int ta = t_aa_flat[ts + j]; if (ta >= 20) continue;
                uint16_t rc = t_rvq_flat[ts + j];
                const float* br = b62 + ta * 20;
                const float* c0 = rvq_cb + (rc & 15) * 20;
                const float* c1 = rvq_cb + (16 + ((rc >> 4) & 15)) * 20;
                const float* c2 = rvq_cb + (32 + ((rc >> 8) & 15)) * 20;
                const float* c3 = rvq_cb + (48 + ((rc >> 12) & 15)) * 20;
                float* dst = t_pssm.data() + (size_t)nv * 20;
                for (int a = 0; a < 20; ++a) dst[a] = br[a] + c0[a] + c1[a] + c2[a] + c3[a];
                ++nv;
            }
            if (nv <= 0) { out[k] = lam0; continue; }
            double lam_qt = _mgf_root_newton_cpp(pi_q, t_pssm.data(), nv);
            double ratio = lam_qt / lam_bg;
            if (ratio < 0.05) ratio = 0.05;
            if (ratio > 1.0) ratio = 1.0;
            out[k] = (float)((double)lam0 * ratio);
        }
    });
}

// =============================================================================
// 5. UNGATED CONTINUOUS C++ OPENMP PRODUCT-MGF JOINT COMPOSITIONAL SOLVER
//    Zero length cutoffs (no Lt < 30, Lq < 90, or q_n < 25 gates!): Dirichlet
//    empirical-Bayes shrinkage smoothly approaches background at small lengths.
// =============================================================================
static inline double _prod_mgf_root_cpp(
    const double* pi_qa, const double* pi_ta, const float* b62,
    const double* pi_q3, const double* pi_t3, const float* m3di, double bias_shift, double al
) {
    double om = 1.0 - al;
    double ea = 0.0, e3 = 0.0;
    for (int a = 0; a < 20; ++a) {
        double pqa = pi_qa[a], pq3 = pi_q3[a];
        const float* br = b62 + a * 20;
        const float* mr = m3di + a * 20;
        for (int b = 0; b < 20; ++b) {
            ea += pqa * pi_ta[b] * (double)br[b];
            e3 += pq3 * pi_t3[b] * ((double)mr[b] - bias_shift);
        }
    }
    if (om * ea + al * e3 >= -1e-6) return 0.05;
    double lo = 0.02, hi = 3.0;
    for (int it = 0; it < 36; ++it) {
        double mid = 0.5 * (lo + hi);
        double ma = 0.0, m3 = 0.0;
        for (int a = 0; a < 20; ++a) {
            double pqa = pi_qa[a], pq3 = pi_q3[a];
            const float* br = b62 + a * 20;
            const float* mr = m3di + a * 20;
            for (int b = 0; b < 20; ++b) {
                ma += pqa * pi_ta[b] * std::exp(mid * om * (double)br[b]);
                m3 += pq3 * pi_t3[b] * std::exp(mid * al * ((double)mr[b] - bias_shift));
            }
        }
        if (ma * m3 > 1.0) hi = mid; else lo = mid;
    }
    return 0.5 * (lo + hi);
}

void solve_joint_product_mgf_ya_cpp(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat, const uint8_t* t_3di_flat, const uint8_t* t_bias_flat,
    const float* b62, const float* m3di, const double* aa_bg_f64, const double* bg3_f64,
    float* out
) {
    if (P <= 0) return;
    const bool has_tb = (t_bias_flat != nullptr);
    constexpr int N_G = 59; // al in [0.00, 0.58] step 0.01
    double lam_bg_lut[N_G], exp_a_lut[N_G][400], exp3_lut[N_G][400];
    for (int gi = 0; gi < N_G; ++gi) {
        double al_g = 0.01 * gi;
        double lb = _prod_mgf_root_cpp(aa_bg_f64, aa_bg_f64, b62, bg3_f64, bg3_f64, m3di, 0.0, al_g);
        lam_bg_lut[gi] = lb;
        double om = 1.0 - al_g;
        for (int a = 0; a < 20; ++a) {
            for (int b = 0; b < 20; ++b) {
                double va = lb * om * (double)b62[a * 20 + b];
                if (va > 25.0) va = 25.0;
                exp_a_lut[gi][a * 20 + b] = std::exp(va);
                double v3 = lb * al_g * (double)m3di[a * 20 + b];
                if (v3 > 25.0) v3 = 25.0;
                exp3_lut[gi][a * 20 + b] = std::exp(v3);
            }
        }
    }

    // Precompute unique-target shrunk AA (u_pta) & 3Di (u_pt3) compositions and mean bias ONCE per target!
    std::vector<int32_t> uniq_t(pair_t_idx, pair_t_idx + P);
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    int32_t Ut = (int32_t)uniq_t.size();
    std::vector<double> u_pta((size_t)Ut * 20, 0.0);
    std::vector<double> u_pt3((size_t)Ut * 20, 0.0);
    std::vector<double> u_tbm(Ut, 0.0);
    std::vector<double> u_tn(Ut, 0.0);

    _parallax_parallel_chunks(Ut, 64, [&](auto&& _next) {
    int32_t _b0, _b1;
    while (_next(_b0, _b1))
    for (int32_t ui = _b0; ui < _b1; ++ui) {
        int32_t ti = uniq_t[ui];
        int64_t ts = t_offsets[ti], te = t_offsets[ti + 1];
        double ta_cnt[20] = {0.0}, t3_cnt[20] = {0.0}, t_n = 0.0, tb_sum = 0.0;
        for (int64_t j = ts; j < te; ++j) {
            int tai = t_aa_flat[j];
            if (tai < 20) {
                ta_cnt[tai] += 1.0;
                t3_cnt[t_3di_flat[j]] += 1.0;
                t_n += 1.0;
                if (has_tb) tb_sum += (double)t_bias_flat[j] * 0.02;
            }
        }
        u_tn[ui] = t_n;
        if (t_n <= 0.0) continue;
        double sq_t = std::sqrt(t_n), bt = sq_t / (t_n + sq_t), ombt = 1.0 - bt;
        double* da = u_pta.data() + (size_t)ui * 20;
        double* d3 = u_pt3.data() + (size_t)ui * 20;
        for (int a = 0; a < 20; ++a) {
            da[a] = ombt * (ta_cnt[a] / t_n) + bt * aa_bg_f64[a];
            d3[a] = ombt * (t3_cnt[a] / t_n) + bt * bg3_f64[a];
        }
        u_tbm[ui] = has_tb ? (tb_sum / t_n) : 0.0;
    }
    });

    // Precompute unique-query-window shrunk AA (u_pqa) & 3Di (u_pq3), al_mean, qb_mean ONCE per window!
    struct QWinKey {
        int32_t si, off, len;
        bool operator<(const QWinKey& o) const {
            if (si != o.si) return si < o.si;
            if (off != o.off) return off < o.off;
            return len < o.len;
        }
        bool operator==(const QWinKey& o) const { return si == o.si && off == o.off && len == o.len; }
    };
    std::vector<QWinKey> uniq_q(P);
    for (int32_t k = 0; k < P; ++k) uniq_q[k] = {pair_q_idx[k], pair_q_off[k], pair_q_len[k]};
    std::sort(uniq_q.begin(), uniq_q.end());
    uniq_q.erase(std::unique(uniq_q.begin(), uniq_q.end()), uniq_q.end());
    int32_t Uq = (int32_t)uniq_q.size();
    std::vector<double> u_pqa((size_t)Uq * 20, 0.0);
    std::vector<double> u_pq3((size_t)Uq * 20, 0.0);
    std::vector<double> u_alm(Uq, 0.0), u_qbm(Uq, 0.0), u_qn(Uq, 0.0);

    _parallax_parallel_chunks(Uq, 64, [&](auto&& _next) {
    int32_t _b0, _b1;
    while (_next(_b0, _b1))
    for (int32_t ui = _b0; ui < _b1; ++ui) {
        int32_t si = uniq_q[ui].si, Lq = uniq_q[ui].len;
        if (Lq <= 0) continue;
        int64_t qs = q_offsets[si] + uniq_q[ui].off;
        int best_ph = 0; double best_al = -1.0;
        for (int ph = 0; ph < 3; ++ph) {
            double s_al = 0.0;
            for (int32_t pos = ph; pos < Lq; pos += 3) s_al += (double)q_alpha_flat[qs + pos];
            if (s_al > best_al) { best_al = s_al; best_ph = ph; }
        }
        double qa_cnt[20] = {0.0}, q3_cnt[20] = {0.0}, q_n = 0.0, al_sum = 0.0, qb_sum = 0.0;
        for (int32_t pos = best_ph; pos < Lq; pos += 3) {
            int64_t p = qs + pos;
            int qai = q_aa_flat[p];
            if (qai < 20) {
                qa_cnt[qai] += 1.0;
                q3_cnt[q_3di_flat[p]] += 1.0;
                q_n += 1.0;
                al_sum += (double)q_alpha_flat[p];
                qb_sum += (double)q_bias_flat[p];
            }
        }
        u_qn[ui] = q_n;
        if (q_n <= 0.0) continue;
        double sq_q = std::sqrt(q_n), bq = sq_q / (q_n + sq_q), ombq = 1.0 - bq;
        double* da = u_pqa.data() + (size_t)ui * 20;
        double* d3 = u_pq3.data() + (size_t)ui * 20;
        for (int a = 0; a < 20; ++a) {
            da[a] = ombq * (qa_cnt[a] / q_n) + bq * aa_bg_f64[a];
            d3[a] = ombq * (q3_cnt[a] / q_n) + bq * bg3_f64[a];
        }
        u_alm[ui] = al_sum / q_n;
        u_qbm[ui] = qb_sum / q_n;
    }
    });

    _parallax_parallel_chunks(P, 128, [&](auto&& _next) {
    int32_t _b0, _b1;
    while (_next(_b0, _b1))
    for (int32_t k = _b0; k < _b1; ++k) {
        out[k] = 1.0f;
        QWinKey qk{pair_q_idx[k], pair_q_off[k], pair_q_len[k]};
        int32_t uqi = (int32_t)(std::lower_bound(uniq_q.begin(), uniq_q.end(), qk) - uniq_q.begin());
        int32_t uti = (int32_t)(std::lower_bound(uniq_t.begin(), uniq_t.end(), pair_t_idx[k]) - uniq_t.begin());
        if (u_qn[uqi] <= 0.0 || u_tn[uti] <= 0.0) continue;

        double al_bar = std::min(0.58, std::max(0.0, u_alm[uqi]));
        int gi = (int)std::llround(al_bar * 100.0);
        if (gi < 0) gi = 0;
        if (gi >= N_G) gi = N_G - 1;
        double al_g = 0.01 * gi;
        double lam_bg = lam_bg_lut[gi];
        if (lam_bg <= 1e-6) continue;

        // Exact DP compositional bias subtracted from m3di (no duplicate 0.5 scaling!)
        double b_mean = has_tb ? (0.5 * (u_qbm[uqi] + u_tbm[uti])) : u_qbm[uqi];
        const double* pqa = u_pqa.data() + (size_t)uqi * 20;
        const double* pta = u_pta.data() + (size_t)uti * 20;
        const double* pq3 = u_pq3.data() + (size_t)uqi * 20;
        const double* pt3 = u_pt3.data() + (size_t)uti * 20;
        const double* ea = exp_a_lut[gi];
        const double* e3 = exp3_lut[gi];

        double ma = 0.0, m3 = 0.0;
        for (int a = 0; a < 20; ++a) {
            double pqa_a = pqa[a], pq3_a = pq3[a];
            const double* ear = ea + a * 20;
            const double* e3r = e3 + a * 20;
            for (int b = 0; b < 20; ++b) {
                ma += pqa_a * pta[b] * ear[b];
                m3 += pq3_a * pt3[b] * e3r[b];
            }
        }
        double mgf_at_bg = ma * m3 * std::exp(-lam_bg * al_g * b_mean);
        if (mgf_at_bg <= 1.0) continue;

        double lam_qt = _prod_mgf_root_cpp(pqa, pta, b62, pq3, pt3, m3di, b_mean, al_g);
        double ratio = lam_qt / std::max(0.05, lam_bg);
        if (ratio < 0.30) ratio = 0.30;
        if (ratio > 1.0) ratio = 1.0;
        out[k] = (float)ratio;
    }
    });
}

} // extern "C"
