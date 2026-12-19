"""Regression tests for CLI --threads lazy native initialization and argument validation."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def test_cli_import_does_not_eagerly_load_native_or_torch():
    """Importing parallax.cli (and parallax/__init__.py) must not load torch, numba, or
    parallax.engine before _apply_threads() configures OMP_NUM_THREADS."""
    code = (
        "import sys, parallax, parallax.cli; "
        "assert 'torch' not in sys.modules, 'torch loaded eagerly'; "
        "assert 'parallax.engine' not in sys.modules, 'parallax.engine loaded eagerly'; "
        "assert 'parallax.dp' not in sys.modules, 'parallax.dp loaded eagerly'; "
        "assert parallax.__version__ and 'search' in dir(parallax); "
        "print('OK')"
    )
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "OK"


def test_lazy_package_preserves_submodule_and_symbol_attribute_access():
    """Lazy parallax.__getattr__ must preserve direct attribute access to submodules
    (parallax.engine, parallax.modes, parallax.evalue) and top-level exports."""
    code = (
        "import parallax; "
        "assert hasattr(parallax.engine, 'DEFAULT_CHUNK_NT'); "
        "assert hasattr(parallax.modes, 'blastp'); "
        "assert hasattr(parallax.evalue, 'edge_corrected_area'); "
        "assert parallax.blastx is parallax.search; "
        "print('OK')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "OK"


def test_cli_apply_threads_sets_omp_before_engine_import():
    """Verify _apply_threads(1) sets OMP_NUM_THREADS and NUMBA_NUM_THREADS before engine loads."""
    code = (
        "import os, sys, parallax.cli; "
        "assert 'parallax.engine' not in sys.modules; "
        "parallax.cli._apply_threads(1); "
        "assert os.environ['OMP_NUM_THREADS'] == '1'; "
        "assert os.environ['NUMBA_NUM_THREADS'] == '1'; "
        "import torch; assert torch.get_num_threads() == 1; "
        "import parallax; assert callable(parallax.search); "
        "print('OK')"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "OK"


@pytest.mark.parametrize("bad_threads", ["0", "-2"])
def test_cli_rejects_non_positive_threads(bad_threads: str):
    """CLI must reject --threads <= 0 at argument parsing before Numba or OpenMP initialization."""
    from parallax.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["makedb", "-i", "in.faa", "-d", "out.pxdb", "--threads", bad_threads])
    assert exc.value.code == 2
