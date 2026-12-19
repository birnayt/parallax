"""Regression tests for fsw3_dual_fp32_scalar_cpp short-query guard parity with SIMD and Numba."""

from __future__ import annotations

import numpy as np
import pytest

from parallax.dp import (
    _DUAL_LIB,
    _HAS_CPP_FP32,
    _rescore_fp32_subset,
    fsw3_dual_score_batch_cpu,
    fsw3_score_batch_numba,
)
from parallax.tables import BLOSUM62_NATS, MAT3DI_NATS


@pytest.mark.parametrize("q_stride", [3, 1])
@pytest.mark.parametrize("Lq", [0, 1, 2, 3, 4])
def test_fp32_scalar_short_query_guard_matches_numba_and_simd(q_stride: int, Lq: int):
    """fsw3_dual_fp32_scalar_cpp must return 0.0 whenever Lq < qs_step (matching SIMD, CUDA,
    traceback, and Numba) and match Numba fp32 scores for all Lq >= qs_step."""
    Lt = 8
    qa = np.full(max(1, Lq), 17, dtype=np.uint8)  # Trp (high BLOSUM62 self-score)
    q3 = np.zeros(max(1, Lq), dtype=np.uint8)
    qal = np.full(max(1, Lq), 0.5, dtype=np.float32)
    qbi = np.zeros(max(1, Lq), dtype=np.float32)
    qo = np.array([0, Lq], dtype=np.int64)

    ta = np.full(Lt, 17, dtype=np.uint8)
    t3 = np.zeros(Lt, dtype=np.uint8)
    trvq = np.zeros(Lt, dtype=np.uint16)
    tbi = np.zeros(Lt, dtype=np.uint8)
    to = np.array([0, Lt], dtype=np.int64)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)

    pq = np.array([0], dtype=np.int32)
    pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32)
    pl = np.array([Lq], dtype=np.int32)
    sat_idx = np.array([0], dtype=np.int64)

    se_nb = fsw3_score_batch_numba(
        pq, pt, po, pl, qo, qa, q3, np.zeros_like(qal), qbi,
        to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        3.8, 0.55, 4.2, -1.8, False, q_stride=q_stride,
    )
    sj_nb = fsw3_score_batch_numba(
        pq, pt, po, pl, qo, qa, q3, qal, qbi,
        to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        3.8, 0.55, 4.2, -1.8, False, q_stride=q_stride,
    )
    se_cpu, sj_cpu = fsw3_dual_score_batch_cpu(
        pq, pt, po, pl, qo, qa, q3, qal, qbi,
        to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        3.8, 0.55, 4.2, -1.8, False, True, q_stride=q_stride,
    )
    se_fp32, sj_fp32 = _rescore_fp32_subset(
        sat_idx, pq, pt, po, pl, qo, qa, q3, qal, qbi,
        to, ta, t3, trvq, tbi, rvq_cb, BLOSUM62_NATS, MAT3DI_NATS,
        3.8, 0.55, 4.2, -1.8, False, True, q_stride=q_stride,
    )

    if Lq < q_stride:
        assert float(se_nb[0]) == 0.0 and float(sj_nb[0]) == 0.0
        assert float(se_cpu[0]) == 0.0 and float(sj_cpu[0]) == 0.0
        assert float(se_fp32[0]) == 0.0 and float(sj_fp32[0]) == 0.0, (
            f"fsw3_dual_fp32_scalar_cpp leaked non-zero score for Lq={Lq} < q_stride={q_stride}: "
            f"se={se_fp32[0]}, sj={sj_fp32[0]} (native={_DUAL_LIB is not None and _HAS_CPP_FP32})"
        )
    else:
        assert abs(float(se_fp32[0]) - float(se_nb[0])) < 1e-4
        assert abs(float(sj_fp32[0]) - float(sj_nb[0])) < 1e-4
        assert abs(float(se_cpu[0]) - float(se_nb[0])) < 0.25
        assert abs(float(sj_cpu[0]) - float(sj_nb[0])) < 0.25


@pytest.mark.parametrize("Lq", [0, 1, 2])
def test_fp32_scalar_cpp_direct_short_query_guard(Lq: int):
    """Directly invoke the C++ fsw3_dual_fp32_scalar_cpp entry point (skipping if the native
    extension is not built) so AVX/SIMD dispatch cannot mask the scalar guard."""
    if _DUAL_LIB is None or not _HAS_CPP_FP32:
        pytest.skip("Native C++ extension with fsw3_dual_fp32_scalar_cpp not loaded")
    Lt = 8
    qa = np.full(max(1, Lq), 17, dtype=np.uint8)
    q3 = np.zeros(max(1, Lq), dtype=np.uint8)
    qal = np.full(max(1, Lq), 0.5, dtype=np.float32)
    qbi = np.zeros(max(1, Lq), dtype=np.float32)
    qo = np.array([0, Lq], dtype=np.int64)
    ta = np.full(Lt, 17, dtype=np.uint8)
    t3 = np.zeros(Lt, dtype=np.uint8)
    trvq = np.zeros(Lt, dtype=np.uint16)
    tbi = np.zeros(Lt, dtype=np.uint8)
    to = np.array([0, Lt], dtype=np.int64)
    rvq_cb = np.zeros((4, 16, 20), dtype=np.float32)
    b62 = np.ascontiguousarray(BLOSUM62_NATS, dtype=np.float32)
    m3d = np.ascontiguousarray(MAT3DI_NATS, dtype=np.float32)
    pq = np.array([0], dtype=np.int32)
    pt = np.array([0], dtype=np.int32)
    po = np.array([0], dtype=np.int32)
    pl = np.array([Lq], dtype=np.int32)
    out_e = np.full(1, -1.0, dtype=np.float32)
    out_j = np.full(1, -1.0, dtype=np.float32)
    _DUAL_LIB.fsw3_dual_fp32_scalar_cpp(
        1, pq.ctypes.data, pt.ctypes.data, po.ctypes.data, pl.ctypes.data,
        qo.ctypes.data, qa.ctypes.data, q3.ctypes.data, qal.ctypes.data, qbi.ctypes.data,
        to.ctypes.data, ta.ctypes.data, t3.ctypes.data, trvq.ctypes.data, tbi.ctypes.data,
        rvq_cb.ctypes.data, b62.ctypes.data, m3d.ctypes.data,
        3.8, 0.55, 4.2, -1.8, 3.8, 0.55, 4.2, 0, 1, 3, 0, out_e.ctypes.data, out_j.ctypes.data,
    )
    assert float(out_e[0]) == 0.0 and float(out_j[0]) == 0.0
