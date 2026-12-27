"""Skrip orkestrasi utama proyek MA4151 Kriptografi - Topik 11.

Menjalankan seluruh pipeline secara reprodusibel:
    1. tests      -> Unit test via pytest (folder tests/)
    2. las_vegas  -> W11.1 / Q11.6 : data/las_vegas_trials.csv    (Rian)
    3. rabin      -> W11.3 / Q11.3 : data/rabin_oracle_trials.csv (Mala)
    4. wiener     -> W11.5 / Q11.5 : data/wiener_sweep.csv        (Nabila)
    5. crt        -> P11.3         : data/crt_small_d.csv         (Amar)
    6. plots      -> Grafik laporan: data/figures/                (Nabila)

Lokasi simpan yang disarankan: scripts/run_all.py
(Tetap bekerja bila diletakkan di root repositori sebagai run_all.py.)

Contoh pemakaian (dari root repositori atau Google Colab):
    python scripts/run_all.py
    python scripts/run_all.py --quick
    python scripts/run_all.py --only las_vegas
    python scripts/run_all.py --skip tests plots
    python scripts/run_all.py --allow-missing
    python scripts/run_all.py --seed 42 --quick --allow-missing

Kontrak fungsi yang diharapkan pada tiap modul:
    - src/reduction_d.py       : run_las_vegas_experiment(num_keys, trials_per_key, key_bits, seed, out_csv)
    - src/rabin_oracle.py      : run_rabin_experiment(num_keys, trials_per_key, key_bits, seed, out_csv)
    - src/exp_wiener.py        : run_wiener_sweep(bit_ratios, keys_per_ratio, key_bits, seed, out_csv)
    - src/crt_small_d.py       : run_crt_small_d_experiment(num_keys, key_bits, seed, out_csv)
    - scripts/generate_plots.py: generate_all_plots(data_dir, out_dir)
      (fallback otomatis ke main(data_dir, out_dir) atau subproses skrip CLI
      agar argumen run_all.py tidak membentur argparse di generate_plots.py)
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import inspect
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional


# Resolusi root repositori (aman dipanggil dari direktori kerja mana pun, termasuk Colab)
_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR.parent if _THIS_DIR.name == "scripts" else _THIS_DIR
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STEP_ORDER = ("tests", "las_vegas", "rabin", "wiener", "crt", "plots")

# Rentang rasio bit d terhadap bit n sesuai W11.5 (15% hingga 35%, langkah 1%)
WIENER_FULL_RATIOS = [round(0.15 + 0.01 * i, 2) for i in range(21)]
WIENER_QUICK_RATIOS = [0.15, 0.20, 0.24, 0.26, 0.30, 0.35]


@dataclass
class StepResult:
    name: str
    owner: str
    status: str  # "OK", "SKIP", "FAIL"
    elapsed_s: float
    detail: str
    output_path: Optional[Path] = None


def _inspect_csv(csv_path: Path) -> tuple[list[str], int]:
    """Baca header dan hitung baris data non-kosong pada CSV."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header: list[str] = []
        data_rows = 0
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if not header:
                header = [cell.strip() for cell in row]
            else:
                data_rows += 1
    return header, data_rows


def _sha256_short(file_path: Path) -> str:
    """SHA-256 singkat (12 karakter hex pertama) untuk cek reprodusibilitas."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _import_target(
    module_name: str, func_name: str
) -> tuple[Optional[Callable], Optional[str]]:
    """Impor modul dan ambil fungsi target; kembalikan pesan diagnostik jika belum tersedia."""
    importlib.invalidate_caches()
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # Bedakan modul target yang memang belum ada vs dependensi internal yang hilang
        missing = exc.name or ""
        if missing == module_name or module_name.startswith(missing + "."):
            return None, f"Modul '{module_name}' belum ditemukan"
        raise
    func = getattr(mod, func_name, None)
    if not callable(func):
        return None, f"Fungsi '{func_name}' belum ditemukan di '{module_name}'"
    return func, None


def _filter_supported_kwargs(func: Callable, kwargs: dict) -> dict:
    """Kirim hanya argumen yang diterima signature fungsi (kecuali menerima **kwargs)."""
    sig = inspect.signature(func)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    supported = {k: v for k, v in kwargs.items() if k in sig.parameters}
    missing_req = [
        name
        for name, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty
        and p.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and name not in supported
    ]
    if missing_req:
        raise TypeError(
            f"Fungsi {func.__module__}.{func.__name__} memerlukan argumen yang belum "
            f"disediakan oleh run_all.py: {missing_req}. Signature saat ini: {sig}"
        )
    return supported


def _top_level_function_names(py_path: Path) -> set[str]:
    """Deteksi fungsi tingkat modul via AST tanpa mengeksekusi isi file."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _verify_csv(out_csv: Path, step_name: str, elapsed: float, owner: str) -> StepResult:
    """Validasi output CSV memiliki header dan minimal 1 baris data, lalu catat checksum."""
    if not out_csv.exists():
        return StepResult(
            name=step_name,
            owner=owner,
            status="FAIL",
            elapsed_s=elapsed,
            detail=f"File output tidak ditemukan: {out_csv}",
            output_path=out_csv,
        )
    try:
        header, rows = _inspect_csv(out_csv)
    except Exception as exc:
        return StepResult(
            name=step_name,
            owner=owner,
            status="FAIL",
            elapsed_s=elapsed,
            detail=f"Gagal membaca CSV ({type(exc).__name__}): {exc}",
            output_path=out_csv,
        )
    if not header or rows <= 0:
        return StepResult(
            name=step_name,
            owner=owner,
            status="FAIL",
            elapsed_s=elapsed,
            detail=f"File CSV kosong (header={len(header)} kolom, {rows} baris data): {out_csv}",
            output_path=out_csv,
        )
    digest = _sha256_short(out_csv)
    return StepResult(
        name=step_name,
        owner=owner,
        status="OK",
        elapsed_s=elapsed,
        detail=f"{rows:,} baris, {len(header)} kolom | sha256:{digest}",
        output_path=out_csv,
    )


def run_tests(allow_missing: bool) -> StepResult:
    owner = "Tim"
    tests_dir = ROOT / "tests"
    t0 = time.perf_counter()

    if not tests_dir.exists() or not any(tests_dir.glob("test_*.py")):
        elapsed = time.perf_counter() - t0
        msg = f"Tidak ada file test_*.py di {tests_dir}"
        return StepResult(
            "tests", owner, "SKIP" if allow_missing else "FAIL", elapsed, msg
        )

    cmd = [sys.executable, "-m", "pytest", "-v", str(tests_dir)]
    print(f"  Menjalankan: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.perf_counter() - t0
    if proc.returncode == 0:
        return StepResult("tests", owner, "OK", elapsed, "Seluruh unit test lulus")
    if proc.returncode == 5:
        return StepResult(
            "tests",
            owner,
            "SKIP" if allow_missing else "FAIL",
            elapsed,
            "pytest tidak menemukan test case untuk dijalankan",
        )
    return StepResult(
        "tests",
        owner,
        "FAIL",
        elapsed,
        f"pytest berhenti dengan exit code {proc.returncode}",
    )


def run_experiment_step(
    step_name: str,
    owner: str,
    module_name: str,
    func_name: str,
    kwargs: dict,
    out_csv: Path,
    allow_missing: bool,
) -> StepResult:
    t0 = time.perf_counter()
    try:
        func, err = _import_target(module_name, func_name)
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return StepResult(
            step_name,
            owner,
            "FAIL",
            elapsed,
            f"Gagal impor '{module_name}': {type(exc).__name__}: {exc}",
            out_csv,
        )

    if err is not None:
        elapsed = time.perf_counter() - t0
        status = "SKIP" if allow_missing else "FAIL"
        return StepResult(step_name, owner, status, elapsed, err, out_csv)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    try:
        call_kwargs = _filter_supported_kwargs(func, kwargs)
        formatted_args = ", ".join(f"{k}={v!r}" for k, v in call_kwargs.items())
        print(f"  Memanggil {module_name}.{func_name}({formatted_args})")
        func(**call_kwargs)
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return StepResult(
            step_name,
            owner,
            "FAIL",
            elapsed,
            f"{type(exc).__name__}: {exc}",
            out_csv,
        )

    elapsed = time.perf_counter() - t0
    return _verify_csv(out_csv, step_name, elapsed, owner)


def run_plots_step(data_dir: Path, figures_dir: Path, allow_missing: bool) -> StepResult:
    step_name = "plots"
    owner = "Nabila"
    script_path = ROOT / "scripts" / "generate_plots.py"
    t0 = time.perf_counter()

    if not script_path.exists():
        elapsed = time.perf_counter() - t0
        status = "SKIP" if allow_missing else "FAIL"
        return StepResult(
            step_name,
            owner,
            status,
            elapsed,
            f"File tidak ditemukan: {script_path}",
            figures_dir,
        )

    figures_dir.mkdir(parents=True, exist_ok=True)
    before_files = {
        p.name: p.stat().st_mtime_ns for p in figures_dir.iterdir() if p.is_file()
    }

    try:
        top_funcs = _top_level_function_names(script_path)
    except SyntaxError as exc:
        elapsed = time.perf_counter() - t0
        return StepResult(
            step_name, owner, "FAIL", elapsed, f"SyntaxError: {exc}", figures_dir
        )

    plot_kwargs = {"data_dir": str(data_dir), "out_dir": str(figures_dir)}
    try:
        ran_in_process = False
        if "generate_all_plots" in top_funcs or "main" in top_funcs:
            importlib.invalidate_caches()
            mod = importlib.import_module("scripts.generate_plots")
            if "generate_all_plots" in top_funcs:
                fn = getattr(mod, "generate_all_plots")
                call_kwargs = _filter_supported_kwargs(fn, plot_kwargs)
                formatted_args = ", ".join(f"{k}={v!r}" for k, v in call_kwargs.items())
                print(
                    f"  Memanggil scripts.generate_plots.generate_all_plots({formatted_args})"
                )
                fn(**call_kwargs)
                ran_in_process = True
            else:
                fn = getattr(mod, "main")
                sig = inspect.signature(fn)
                # Hanya panggil main() in-process bila memang menerima data_dir/out_dir;
                # jika tidak, jalankan via subproses agar argparse tidak membaca sys.argv milik run_all.py.
                if "data_dir" in sig.parameters or "out_dir" in sig.parameters:
                    call_kwargs = _filter_supported_kwargs(fn, plot_kwargs)
                    formatted_args = ", ".join(
                        f"{k}={v!r}" for k, v in call_kwargs.items()
                    )
                    print(f"  Memanggil scripts.generate_plots.main({formatted_args})")
                    fn(**call_kwargs)
                    ran_in_process = True

        if not ran_in_process:
            cmd = [sys.executable, str(script_path)]
            print(f"  Menjalankan: {' '.join(cmd)}")
            proc = subprocess.run(cmd, cwd=ROOT)
            if proc.returncode != 0:
                elapsed = time.perf_counter() - t0
                return StepResult(
                    step_name,
                    owner,
                    "FAIL",
                    elapsed,
                    f"generate_plots.py berhenti dengan exit code {proc.returncode}",
                    figures_dir,
                )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return StepResult(
            step_name,
            owner,
            "FAIL",
            elapsed,
            f"{type(exc).__name__}: {exc}",
            figures_dir,
        )

    elapsed = time.perf_counter() - t0
    img_exts = {".png", ".pdf", ".svg", ".jpg", ".jpeg"}
    out_images = [
        p
        for p in figures_dir.iterdir()
        if p.is_file() and p.suffix.lower() in img_exts
    ]
    new_or_updated = [
        p
        for p in out_images
        if p.name not in before_files or p.stat().st_mtime_ns != before_files[p.name]
    ]
    if not out_images:
        return StepResult(
            step_name,
            owner,
            "FAIL",
            elapsed,
            f"Tidak ada file gambar di {figures_dir}",
            figures_dir,
        )
    detail = f"{len(out_images)} gambar ({len(new_or_updated)} baru/diperbarui)"
    return StepResult(step_name, owner, "OK", elapsed, detail, figures_dir)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jalankan seluruh eksperimen, unit test, dan plot Topik 11 (MA4151)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed tetap untuk reprodusibilitas (default: 42).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Mode cepat (smoke test) dengan jumlah kunci/percobaan kecil.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=STEP_ORDER,
        help="Jalankan hanya langkah tertentu (mis. --only las_vegas plots).",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        choices=STEP_ORDER,
        default=[],
        help="Lewati langkah tertentu (mis. --skip tests).",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Lewati (SKIP) modul/fungsi yang belum selesai diimplementasikan tanpa gagal.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Folder output CSV eksperimen (default: <root>/data).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Folder output grafik (default: <data-dir>/figures).",
    )
    return parser.parse_args(argv)


def _print_summary(results: list[StepResult], total_elapsed: float) -> None:
    print("\n" + "=" * 82)
    print("RINGKASAN EKSEKUSI PIPELINE TOPIK 11")
    print("=" * 82)
    print(f"{'Langkah':<12} {'PJ':<8} {'Status':<8} {'Waktu':>8}  Keterangan")
    print("-" * 82)
    for r in results:
        print(f"{r.name:<12} {r.owner:<8} {r.status:<8} {r.elapsed_s:>7.2f}s  {r.detail}")
    print("-" * 82)
    n_ok = sum(1 for r in results if r.status == "OK")
    n_skip = sum(1 for r in results if r.status == "SKIP")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    print(
        f"Total: {n_ok} OK, {n_skip} SKIP, {n_fail} FAIL | Total waktu: {total_elapsed:.2f}s"
    )
    print("=" * 82)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()
    figures_dir = (args.figures_dir or (data_dir / "figures")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    selected = list(args.only) if args.only else list(STEP_ORDER)
    selected = [s for s in STEP_ORDER if s in selected and s not in set(args.skip)]

    if not selected:
        print("Tidak ada langkah yang dipilih setelah memproses --only / --skip.")
        return 1

    mode_label = "QUICK (smoke test)" if args.quick else "FULL (eksperimen laporan)"
    print("=" * 82)
    print("MA4151 KRIPTOGRAFI - TOPIK 11 | REPRODUCIBLE PIPELINE")
    print("=" * 82)
    print(f"Waktu mulai : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python      : {platform.python_version()} ({sys.executable})")
    print(f"Root repo   : {ROOT}")
    print(f"Data dir    : {data_dir}")
    print(f"Figures dir : {figures_dir}")
    print(f"Mode        : {mode_label}")
    print(f"Seed        : {args.seed}")
    print(f"Langkah     : {', '.join(selected)}")
    print("=" * 82)

    # Konfigurasi parameter eksperimen (disesuaikan antara mode quick vs full)
    if args.quick:
        lv_params = dict(num_keys=5, trials_per_key=20, key_bits=256)
        rabin_params = dict(num_keys=5, trials_per_key=20, key_bits=256)
        wiener_params = dict(
            bit_ratios=WIENER_QUICK_RATIOS, keys_per_ratio=3, key_bits=256
        )
        crt_params = dict(num_keys=5, key_bits=256)
    else:
        lv_params = dict(num_keys=50, trials_per_key=200, key_bits=512)
        rabin_params = dict(num_keys=50, trials_per_key=200, key_bits=512)
        wiener_params = dict(
            bit_ratios=WIENER_FULL_RATIOS, keys_per_ratio=30, key_bits=512
        )
        crt_params = dict(num_keys=50, key_bits=512)

    t_start = time.perf_counter()
    results: list[StepResult] = []

    for idx, step in enumerate(selected, start=1):
        print(f"\n[{idx}/{len(selected)}] Menjalankan langkah: {step}")
        if step == "tests":
            res = run_tests(allow_missing=args.allow_missing)
        elif step == "las_vegas":
            out_csv = data_dir / "las_vegas_trials.csv"
            res = run_experiment_step(
                step_name="las_vegas",
                owner="Rian",
                module_name="src.reduction_d",
                func_name="run_las_vegas_experiment",
                kwargs={**lv_params, "seed": args.seed, "out_csv": str(out_csv)},
                out_csv=out_csv,
                allow_missing=args.allow_missing,
            )
        elif step == "rabin":
            out_csv = data_dir / "rabin_oracle_trials.csv"
            res = run_experiment_step(
                step_name="rabin",
                owner="Mala",
                module_name="src.rabin_oracle",
                func_name="run_rabin_experiment",
                kwargs={**rabin_params, "seed": args.seed, "out_csv": str(out_csv)},
                out_csv=out_csv,
                allow_missing=args.allow_missing,
            )
        elif step == "wiener":
            out_csv = data_dir / "wiener_sweep.csv"
            res = run_experiment_step(
                step_name="wiener",
                owner="Nabila",
                module_name="src.exp_wiener",
                func_name="run_wiener_sweep",
                kwargs={**wiener_params, "seed": args.seed, "out_csv": str(out_csv)},
                out_csv=out_csv,
                allow_missing=args.allow_missing,
            )
        elif step == "crt":
            out_csv = data_dir / "crt_small_d.csv"
            res = run_experiment_step(
                step_name="crt",
                owner="Amar",
                module_name="src.crt_small_d",
                func_name="run_crt_small_d_experiment",
                kwargs={**crt_params, "seed": args.seed, "out_csv": str(out_csv)},
                out_csv=out_csv,
                allow_missing=args.allow_missing,
            )
        elif step == "plots":
            res = run_plots_step(
                data_dir=data_dir,
                figures_dir=figures_dir,
                allow_missing=args.allow_missing,
            )
        else:
            continue

        results.append(res)
        print(f"  -> [{res.status}] {res.elapsed_s:.2f}s | {res.detail}")

    total_elapsed = time.perf_counter() - t_start
    _print_summary(results, total_elapsed)

    has_failure = any(r.status == "FAIL" for r in results)
    return 1 if has_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())