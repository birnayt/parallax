"""PARALLAX CLI: `makedb`, `blastx` (alias `search`), `blastp`, `tblastn`, `tblastx`, `build-native`."""

from __future__ import annotations
import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path
import torch
from . import __version__
from .engine import ParallaxIndex, ParallaxModels, index, search
from .modes import blastp, tblastn, tblastx


def _find_shared_libgomp(cxx_path: str) -> str | None:
    cxx_dir = Path(cxx_path).resolve().parent
    for p in [
        cxx_dir.parent / "lib" / "libgomp.so.1",
        Path("/usr/lib/x86_64-linux-gnu/libgomp.so.1"),
        Path("/usr/lib64/libgomp.so.1"),
    ]:
        if p.exists(): return str(p)
    return None


def _find_macos_libomp() -> tuple[Path, Path] | None:
    for prefix in (Path("/opt/homebrew/opt/libomp"), Path("/usr/local/opt/libomp")):
        inc, lib = prefix / "include", prefix / "lib"
        if (inc / "omp.h").exists() and (lib / "libomp.dylib").exists():
            return inc, lib
    return None


def build_native(cxx: str = "g++", nvcc: str = "nvcc", cuda_arch: str = "auto"):
    pkg_dir = Path(__file__).parent
    csrc = pkg_dir / "csrc"
    if cxx == "g++" and sys.platform == "darwin" and not shutil.which("g++") and shutil.which("clang++"):
        cxx = "clang++"
    cxx_bin = shutil.which(cxx) or (cxx if Path(cxx).exists() else None)
    if cxx_bin:
        try:
            obj = pkg_dir / "_parallax_fast.o"
            out_so = pkg_dir / ("libparallax_fast.dylib" if sys.platform == "darwin" else "libparallax_fast.so")
            is_macos = (sys.platform == "darwin")
            is_arm = platform.machine().lower() in ("arm64", "aarch64")
            arch_flags = ["-mcpu=native"] if (is_macos and is_arm) else ([] if is_arm else ["-march=native"])

            if is_macos:
                mac_omp = _find_macos_libomp()
                if mac_omp is not None:
                    omp_inc, omp_lib = mac_omp
                    ver_out = subprocess.run([cxx_bin, "--version"], capture_output=True, text=True).stdout.lower()
                    omp_flags = ["-Xpreprocessor", "-fopenmp"] if "clang" in ver_out else ["-fopenmp"]
                    c_cmd = [cxx_bin, "-O3", *arch_flags, *omp_flags, f"-I{omp_inc}", "-fPIC", "-c", str(csrc / "parallax_fast.cpp"), "-o", str(obj)]
                    l_cmd = [cxx_bin, "-shared", str(obj), f"-L{omp_lib}", "-lomp", f"-Wl,-rpath,{omp_lib}", "-o", str(out_so)]
                else:
                    print("[parallax] macOS libomp not found; building single-threaded native C++ (run `brew install libomp` for OpenMP).")
                    c_cmd = [cxx_bin, "-O3", *arch_flags, "-fPIC", "-c", str(csrc / "parallax_fast.cpp"), "-o", str(obj)]
                    l_cmd = [cxx_bin, "-shared", str(obj), "-o", str(out_so)]
            else:
                c_cmd = [cxx_bin, "-O3", *arch_flags, "-fopenmp", "-fPIC", "-c", str(csrc / "parallax_fast.cpp"), "-o", str(obj)]
                libgomp = _find_shared_libgomp(cxx_bin)
                if libgomp:
                    l_cmd = [cxx_bin, "-shared", str(obj), libgomp, f"-Wl,-rpath,{Path(libgomp).parent}", "-o", str(out_so)]
                else:
                    l_cmd = [cxx_bin, "-shared", "-fopenmp", str(obj), "-o", str(out_so)]

            subprocess.run(c_cmd, check=True)
            subprocess.run(l_cmd, check=True)
            obj.unlink(missing_ok=True)
            print(f"Built {out_so}")
        except subprocess.CalledProcessError as exc:
            print(f"Warning: CPU C++ build failed ({exc}); portable Numba CPU fallback remains active.")
    else:
        print(f"Skipping CPU C++ build: {cxx} not found (Numba fallback remains active).")

    nvcc_bin = shutil.which(nvcc) or (nvcc if Path(nvcc).exists() else None)
    if nvcc_bin:
        arch = cuda_arch
        if arch == "auto":
            if torch.cuda.is_available():
                maj, min_v = torch.cuda.get_device_capability(0)
                arch = f"sm_{maj}{min_v}"
            else:
                arch = "sm_80"
        try:
            obj = pkg_dir / "_fsw3_dual_cuda.o"
            out_so = pkg_dir / "libparallax_cuda.so"
            nv_cmd = [nvcc_bin, "-O3", f"-arch={arch}", "-Xcompiler", "-fPIC", "-c", str(csrc / "fsw3_dual_cuda.cu"), "-o", str(obj)]
            if cxx_bin: nv_cmd.extend(["-ccbin", cxx_bin])
            subprocess.run(nv_cmd, check=True)
            nv_root = Path(nvcc_bin).resolve().parent.parent
            cuda_lib = nv_root / "targets" / "x86_64-linux" / "lib"
            if not cuda_lib.exists(): cuda_lib = nv_root / "lib64"
            linker = cxx_bin or "g++"
            subprocess.run(
                [linker, "-shared", str(obj), f"-L{cuda_lib}", "-lcudart", f"-Wl,-rpath,{cuda_lib}", "-o", str(out_so)],
                check=True,
            )
            obj.unlink(missing_ok=True)
            print(f"Built {out_so} (arch={arch})")
        except subprocess.CalledProcessError as exc:
            print(f"Warning: CUDA build failed ({exc}); CPU backend remains active.")
    else:
        print(f"Skipping CUDA build: {nvcc} not found.")


def _add_common_search_args(p):
    p.add_argument("-q", "--query", required=True, help="Query FASTA or FASTQ (.fa/.fna/.fq/.gz)")
    p.add_argument("-o", "--out", required=True, help="Output BLAST outfmt-6 TSV path")
    p.add_argument("-e", "--evalue", type=float, default=10.0, help="Maximum E-value (default: 10.0)")
    p.add_argument("--max-target-seqs", type=int, default=500, help="Max hits per query (default: 500)")
    p.add_argument("--model-dir", default=None, help="Directory holding PARALLAX model weights")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="parallax",
        description="PARALLAX: Single-setting structural-evolutionary sequence aligner (blastx, blastp, tblastn, tblastx).",
    )
    parser.add_argument("--version", action="version", version=f"parallax {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_db = sub.add_parser("makedb", help="Build a PARALLAX protein database index from FASTA.")
    p_db.add_argument("-i", "--in", dest="fasta", required=True, help="Input protein FASTA (.fa/.faa/.gz)")
    p_db.add_argument("-d", "--db", required=True, help="Output index directory")
    p_db.add_argument("--model-dir", default=None)
    p_db.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    for cname, chelp in [("search", "Translated DNA/RNA -> Protein search (alias for blastx)."),
                         ("blastx", "Translated DNA/RNA -> Protein search (BLAST outfmt 6)."),
                         ("blastp", "Protein -> Protein search (BLAST outfmt 6).")]:
        p = sub.add_parser(cname, help=chelp)
        p.add_argument("-d", "--db", required=True, help="PARALLAX protein index directory")
        _add_common_search_args(p)

    p_tn = sub.add_parser("tblastn", help="Protein -> Translated DNA/RNA search (native frameshift DP, BLAST outfmt 6).")
    p_tn.add_argument("-s", "--subject", required=True, help="Subject DNA/RNA FASTA or FASTQ")
    _add_common_search_args(p_tn)

    p_tx = sub.add_parser("tblastx", help="Translated DNA/RNA -> Translated DNA/RNA search (BLAST outfmt 6).")
    p_tx.add_argument("-s", "--subject", required=True, help="Subject DNA/RNA FASTA or FASTQ")
    _add_common_search_args(p_tx)

    p_b = sub.add_parser("build-native", help="Compile native C++ OpenMP and CUDA shared libraries.")
    p_b.add_argument("--cxx", default="g++")
    p_b.add_argument("--nvcc", default="nvcc")
    p_b.add_argument("--cuda-arch", default="auto")

    args = parser.parse_args(argv)
    if args.cmd == "makedb":
        idx = index(args.fasta, args.db, model_dir=args.model_dir, device=args.device)
        print(f"Built PARALLAX index at {args.db}: {idx.n_targets:,} proteins, {idx.total_aa:,} AA in {idx.meta['build_s']:.2f}s")
    elif args.cmd in ("search", "blastx"):
        models = ParallaxModels(model_dir=args.model_dir, device=args.device)
        idx = ParallaxIndex(args.db)
        _, st = search(args.query, idx, out_tsv=args.out, models=models, evalue=args.evalue, max_target_seqs=args.max_target_seqs, return_stats=True)
        print(f"PARALLAX blastx complete: {st['n_queries']:,} queries -> {st['n_hits_out']:,} hits in {st['t_total_s']:.2f}s")
    elif args.cmd == "blastp":
        models = ParallaxModels(model_dir=args.model_dir, device=args.device)
        idx = ParallaxIndex(args.db)
        _, st = blastp(args.query, idx, out_tsv=args.out, models=models, evalue=args.evalue, max_target_seqs=args.max_target_seqs, return_stats=True)
        print(f"PARALLAX blastp complete: {st['n_queries']:,} queries -> {st['n_hits_out']:,} hits in {st['t_total_s']:.2f}s")
    elif args.cmd == "tblastn":
        models = ParallaxModels(model_dir=args.model_dir, device=args.device)
        _, st = tblastn(args.query, args.subject, out_tsv=args.out, models=models, evalue=args.evalue, max_target_seqs=args.max_target_seqs, return_stats=True)
        print(f"PARALLAX tblastn complete: {st['n_hits_out']:,} hits in {st['t_total_s']:.2f}s")
    elif args.cmd == "tblastx":
        models = ParallaxModels(model_dir=args.model_dir, device=args.device)
        _, st = tblastx(args.query, args.subject, out_tsv=args.out, models=models, evalue=args.evalue, max_target_seqs=args.max_target_seqs, return_stats=True)
        print(f"PARALLAX tblastx complete: {st['n_hits_out']:,} hits in {st['t_total_s']:.2f}s")
    elif args.cmd == "build-native":
        build_native(cxx=args.cxx, nvcc=args.nvcc, cuda_arch=args.cuda_arch)


if __name__ == "__main__":
    main()
