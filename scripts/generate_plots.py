"""Skrip pembuatan seluruh grafik laporan MA4151 Kriptografi - Topik 11.

Membaca hasil eksperimen CSV dari direktori ``data/`` (secara default) dan
menyimpan grafik resolusi tinggi ke ``data/figures/``:
    1. data/las_vegas_trials.csv    -> fig_las_vegas_hist.png, fig_las_vegas_by_s.png
    2. data/rabin_oracle_trials.csv -> fig_rabin_oracle.png
    3. data/wiener_sweep.csv        -> fig_wiener_threshold.png, fig_wiener_cost.png
    4. data/crt_small_d.csv         -> fig_crt_small_d.png

Lokasi simpan yang disarankan: ``scripts/generate_plots.py``

Contoh pemakaian (dari root repositori atau Google Colab):
    python scripts/generate_plots.py
    python scripts/generate_plots.py --data-dir data --out-dir data/figures
    python scripts/generate_plots.py --formats png pdf --dpi 300

Kontrak yang dipenuhi untuk ``scripts/run_all.py``:
    generate_all_plots(data_dir, out_dir)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib

if "matplotlib.pyplot" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


# Resolusi root repositori (aman dipanggil dari direktori kerja mana pun)
_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR.parent if _THIS_DIR.name == "scripts" else _THIS_DIR

# Palet warna akademik ramah buta warna
COLORS = {
    "blue": "#2C6E91",
    "red": "#C44536",
    "green": "#1B4332",
    "amber": "#D97706",
    "slate": "#475569",
    "light_blue": "#94BDD2",
    "light_red": "#E8A59E",
    "gray": "#94A3B8",
}

Z_95 = 1.959963984540054


def _apply_style() -> None:
    """Terapkan gaya matplotlib konsisten dan bersih untuk laporan LaTeX."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.6,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.95,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _pick_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    """Cari nama kolom pertama yang tersedia (case-insensitive)."""
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _wilson_ci(successes: float, n: float, z: float = Z_95) -> tuple[float, float]:
    """Hitung interval kepercayaan Wilson 95% tanpa dependensi scipy."""
    if n <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, successes / n))
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _as_binary(series: pd.Series) -> pd.Series:
    """Konversi kolom bool/int/str ('True'/'1'/'0') ke array numerik 0/1."""
    if series.dtype == bool:
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0).astype(float) > 0).astype(int)
    truthy = {"1", "true", "ya", "yes", "ok", "success"}
    return series.astype(str).str.strip().str.lower().isin(truthy).astype(int)


def _save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Iterable[str],
    dpi: int,
) -> list[Path]:
    """Simpan figur ke satu atau lebih format dan tutup objek figur."""
    saved: list[Path] = []
    for fmt in formats:
        ext = fmt.lstrip(".").lower()
        target = out_dir / f"{stem}.{ext}"
        save_kwargs = {"dpi": dpi} if ext in {"png", "jpg", "jpeg"} else {}
        fig.savefig(target, **save_kwargs)
        saved.append(target)
    plt.close(fig)
    return saved


def _wiener_ratio_bound(n_bits: float) -> float:
    """Batas rasio bit Wiener d < n^(1/4) / 3 dalam skala log2(d) / n_bits."""
    if n_bits <= 0:
        return 0.25
    return (0.25 * n_bits - math.log2(3.0)) / n_bits


# ---------------------------------------------------------------------------
# 1. Las Vegas Reduction (n, e, d) -> Faktor (W11.1 / Q11.6)
# ---------------------------------------------------------------------------


def plot_las_vegas(
    csv_path: Path,
    out_dir: Path,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Buat histogram percobaan dan ringkasan per nilai s untuk las_vegas_trials.csv."""
    df = pd.read_csv(csv_path)
    trials_col = _pick_col(df, ("trials", "attempts", "w_trials"))
    success_col = _pick_col(df, ("success", "recovered", "factored"))
    if trials_col is None:
        raise ValueError(f"Kolom 'trials' tidak ditemukan di {csv_path}: {list(df.columns)}")

    trials = pd.to_numeric(df[trials_col], errors="coerce").dropna()
    if trials.empty:
        raise ValueError(f"Tidak ada data numerik valid pada '{trials_col}' di {csv_path}")

    success_rate = (
        _as_binary(df[success_col]).mean() * 100.0 if success_col is not None else float("nan")
    )
    n_obs = len(trials)
    mean_t = float(trials.mean())
    med_t = float(trials.median())
    std_t = float(trials.std(ddof=1)) if n_obs > 1 else 0.0
    max_t = int(trials.max())
    first_try_pct = float((trials == 1).mean() * 100.0)
    n_bits_info = ""
    n_bits_col = _pick_col(df, ("n_bits", "key_bits"))
    if n_bits_col is not None and not df[n_bits_col].dropna().empty:
        uniq_bits = sorted(df[n_bits_col].dropna().astype(int).unique().tolist())
        n_bits_info = (
            f"{uniq_bits[0]}-bit"
            if len(uniq_bits) == 1
            else f"{uniq_bits[0]}-{uniq_bits[-1]}-bit"
        )

    # --- Figur 1a: Histogram jumlah percobaan w ---
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    max_bin = int(min(max(max_t, 6), 12))
    data_clipped = np.clip(trials.to_numpy(dtype=float), 1, max_bin)
    bins = np.arange(0.5, max_bin + 1.5, 1.0)
    counts, _ = np.histogram(data_clipped, bins=bins)

    k_vals = np.arange(1, max_bin + 1)
    ax.bar(
        k_vals,
        counts,
        width=0.78,
        color=COLORS["blue"],
        edgecolor="white",
        linewidth=0.8,
        alpha=0.92,
        label="Frekuensi empiris",
        zorder=3,
    )

    # Distribusi Geometrik p = 0.5 sebagai batas terburuk teoretis
    geo_probs = 0.5**k_vals
    if max_t > max_bin:
        geo_probs[-1] = 0.5 ** (max_bin - 1)  # massa ekor P(X >= max_bin)
    geo_expected = n_obs * geo_probs
    ax.plot(
        k_vals,
        geo_expected,
        "o--",
        color=COLORS["red"],
        linewidth=1.9,
        markersize=5.5,
        label=r"Batas Geometrik teoretis ($p = 0.5$)",
        zorder=4,
    )

    ax.axvline(
        mean_t,
        color=COLORS["green"],
        linestyle="-",
        linewidth=2.0,
        label=f"Rata-rata empiris ({mean_t:.4f})",
        zorder=4,
    )
    ax.axvline(
        2.0,
        color=COLORS["amber"],
        linestyle=":",
        linewidth=2.2,
        label=r"Batas atas teori $\mathbb{E}[X] = 2.0$",
        zorder=4,
    )

    ymax = max(float(counts.max()), float(geo_expected.max()))
    for k, c in zip(k_vals, counts):
        if c > 0 and (c >= 0.02 * ymax or k <= 5):
            ax.text(
                k,
                c + 0.015 * ymax,
                f"{int(c):,}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=COLORS["slate"],
            )

    x_labels = [
        f"{k}+" if (k == max_bin and max_t > max_bin) else str(k) for k in k_vals
    ]
    ax.set_xticks(k_vals)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, ymax * 1.18)
    ax.set_xlabel(r"Jumlah percobaan acak $w$ hingga faktor nontrivial ditemukan")
    ax.set_ylabel("Frekuensi")
    title_suffix = f" ({n_bits_info}, N = {n_obs:,})" if n_bits_info else f" (N = {n_obs:,})"
    ax.set_title(f"Distribusi Percobaan Algoritma Las Vegas W11.1{title_suffix}")
    ax.grid(axis="x", visible=False)

    stat_lines = [
        f"N = {n_obs:,}",
        f"Rata-rata = {mean_t:.4f} (std = {std_t:.4f})",
        f"Median = {med_t:.1f} | Maks = {max_t}",
        f"Trial = 1: {first_try_pct:.2f}% (teori " + r"$\geq$" + " 50%)",
    ]
    if not math.isnan(success_rate):
        stat_lines.insert(1, f"Sukses = {success_rate:.2f}%")
    ax.text(
        0.975,
        0.56,
        "\n".join(stat_lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#1E293B",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=0.8,
        ),
    )
    ax.legend(loc="upper right")

    saved = _save_figure(fig, out_dir, "fig_las_vegas_hist", formats, dpi)

    # --- Figur 1b: Breakdown rata-rata percobaan dan P(trial=1) per nilai s ---
    s_col = _pick_col(df, ("s", "two_adic_s"))
    if s_col is not None:
        key_col = _pick_col(df, ("key_id", "key_idx"))
        df_s = df[[s_col, trials_col]].copy()
        df_s[trials_col] = pd.to_numeric(df_s[trials_col], errors="coerce")
        df_s[s_col] = pd.to_numeric(df_s[s_col], errors="coerce")
        if key_col is not None:
            df_s[key_col] = df[key_col]
        df_s = df_s.dropna(subset=[s_col, trials_col])
        df_s[s_col] = df_s[s_col].astype(int)

        if df_s[s_col].nunique() >= 2:
            agg_dict = {
                "n_obs": (trials_col, "count"),
                "mean_t": (trials_col, "mean"),
                "std_t": (trials_col, "std"),
                "first_hits": (trials_col, lambda x: int((x == 1).sum())),
            }
            if key_col is not None:
                agg_dict["n_keys"] = (key_col, "nunique")
            grp = df_s.groupby(s_col, as_index=False).agg(**agg_dict).sort_values(s_col)
            grp["ci_half"] = (grp["std_t"].fillna(0.0) / np.sqrt(grp["n_obs"])) * Z_95
            grp["p_first"] = grp["first_hits"] / grp["n_obs"]
            cis = [_wilson_ci(r.first_hits, r.n_obs) for r in grp.itertuples()]
            grp["ci_lo"] = [max(0.0, r.p_first - ci[0]) for r, ci in zip(grp.itertuples(), cis)]
            grp["ci_hi"] = [max(0.0, ci[1] - r.p_first) for r, ci in zip(grp.itertuples(), cis)]

            fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
            x = np.arange(len(grp))
            x_lbls = [
                f"{int(r[s_col])}\n(k={int(r.n_keys)})" if "n_keys" in grp.columns else f"{int(r[s_col])}"
                for _, r in grp.iterrows()
            ]
            xlabel_s = (
                r"Nilai $s$ pada $ed - 1 = 2^s \cdot r$ ($k$ = jumlah kunci)"
                if "n_keys" in grp.columns
                else r"Nilai $s$ pada $ed - 1 = 2^s \cdot r$"
            )

            ax1.bar(
                x,
                grp["mean_t"],
                yerr=grp["ci_half"],
                capsize=3.5,
                width=0.68,
                color=COLORS["blue"],
                edgecolor="white",
                error_kw=dict(ecolor="#1E293B", elinewidth=1.0),
                zorder=3,
            )
            ax1.axhline(
                2.0,
                color=COLORS["red"],
                linestyle="--",
                linewidth=1.6,
                label="Batas atas terburuk teori (2.0)",
            )
            ax1.axhline(
                mean_t,
                color=COLORS["green"],
                linestyle=":",
                linewidth=1.6,
                label=f"Rata-rata global ({mean_t:.4f})",
            )
            ax1.set_xticks(x)
            ax1.set_xticklabels(x_lbls)
            ax1.set_ylim(0, max(2.45, float((grp["mean_t"] + grp["ci_half"]).max()) * 1.15))
            ax1.set_xlabel(xlabel_s)
            ax1.set_ylabel("Rata-rata jumlah percobaan (±95% CI)")
            ax1.set_title(r"(a) Rata-rata Percobaan per Nilai $s$")
            ax1.grid(axis="x", visible=False)
            ax1.legend(loc="upper right")

            ax2.bar(
                x,
                grp["p_first"] * 100.0,
                yerr=[grp["ci_lo"] * 100.0, grp["ci_hi"] * 100.0],
                capsize=3.5,
                width=0.68,
                color=COLORS["green"],
                alpha=0.86,
                edgecolor="white",
                error_kw=dict(ecolor="#1E293B", elinewidth=1.0),
                zorder=3,
            )
            ax2.axhline(
                50.0,
                color=COLORS["red"],
                linestyle="--",
                linewidth=1.6,
                label="Batas bawah teori (50%)",
            )
            ax2.axhline(
                first_try_pct,
                color=COLORS["amber"],
                linestyle=":",
                linewidth=1.6,
                label=f"Global ({first_try_pct:.2f}%)",
            )
            ax2.set_xticks(x)
            ax2.set_xticklabels(x_lbls)
            ax2.set_ylim(0, 109)
            ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
            ax2.set_xlabel(xlabel_s)
            ax2.set_ylabel("Keberhasilan pada percobaan pertama")
            ax2.set_title("(b) Peluang Sukses Trial ke-1 (95% Wilson CI)")
            ax2.grid(axis="x", visible=False)
            ax2.legend(loc="lower right")

            fig2.suptitle(
                r"Pengaruh Valuasi 2-Adik $s$ pada Kinerja Las Vegas W11.1" + title_suffix,
                fontsize=12.5,
                fontweight="bold",
                y=1.02,
            )
            fig2.tight_layout()
            saved.extend(_save_figure(fig2, out_dir, "fig_las_vegas_by_s", formats, dpi))

    return saved


# ---------------------------------------------------------------------------
# 2. Rabin & Oracle Akar Kuadrat (W11.3 / Q11.3)
# ---------------------------------------------------------------------------


def plot_rabin_oracle(
    csv_path: Path,
    out_dir: Path,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Buat visualisasi 2-panel untuk rabin_oracle_trials.csv."""
    df = pd.read_csv(csv_path)
    trials_col = _pick_col(df, ("trials_to_factor", "trials", "attempts"))
    single_col = _pick_col(df, ("single_try_success", "success", "recovered", "factored"))
    nbits_col = _pick_col(df, ("n_bits", "key_bits"))

    if trials_col is None and single_col is None:
        raise ValueError(
            f"Kolom 'trials_to_factor' atau 'single_try_success' tidak ditemukan di {csv_path}: {list(df.columns)}"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))

    # Panel (a): Histogram trials_to_factor
    if trials_col is not None:
        trials = pd.to_numeric(df[trials_col], errors="coerce").dropna()
        if not trials.empty:
            n_obs = len(trials)
            mean_t = float(trials.mean())
            max_t = int(trials.max())
            max_bin = int(min(max(max_t, 6), 12))
            data_clipped = np.clip(trials.to_numpy(dtype=float), 1, max_bin)
            bins = np.arange(0.5, max_bin + 1.5, 1.0)
            counts, _ = np.histogram(data_clipped, bins=bins)
            k_vals = np.arange(1, max_bin + 1)

            ax1.bar(
                k_vals,
                counts,
                width=0.76,
                color=COLORS["blue"],
                edgecolor="white",
                alpha=0.92,
                label="Frekuensi empiris",
                zorder=3,
            )
            geo_probs = 0.5**k_vals
            if max_t > max_bin:
                geo_probs[-1] = 0.5 ** (max_bin - 1)
            ax1.plot(
                k_vals,
                n_obs * geo_probs,
                "o--",
                color=COLORS["red"],
                linewidth=1.9,
                markersize=5,
                label=r"Geometrik teori ($p = 0.5$)",
                zorder=4,
            )
            ax1.axvline(
                mean_t,
                color=COLORS["green"],
                linestyle="-",
                linewidth=2.0,
                label=f"Rata-rata empiris ({mean_t:.3f})",
            )
            ax1.axvline(
                2.0,
                color=COLORS["amber"],
                linestyle=":",
                linewidth=2.0,
                label=r"Teori $\mathbb{E}[X] = 2.0$",
            )
            ax1.set_xticks(k_vals)
            ax1.set_xticklabels(
                [f"{k}+" if (k == max_bin and max_t > max_bin) else str(k) for k in k_vals]
            )
            ax1.set_xlabel("Jumlah panggilan oracle hingga faktor ditemukan")
            ax1.set_ylabel("Frekuensi")
            ax1.set_title("(a) Distribusi Jumlah Percobaan Faktorisasi")
            ax1.grid(axis="x", visible=False)
            ax1.legend(loc="upper right")
    else:
        ax1.text(0.5, 0.5, "Kolom jumlah percobaan tidak tersedia", ha="center", va="center")
        ax1.set_axis_off()

    # Panel (b): Probabilitas sukses percobaan tunggal vs 50% (per n_bits bila >1)
    if single_col is not None:
        succ_bin = _as_binary(df[single_col])
    else:
        succ_bin = (pd.to_numeric(df[trials_col], errors="coerce") == 1).astype(int)

    df_rate = pd.DataFrame({"succ": succ_bin})
    if nbits_col is not None and df[nbits_col].dropna().nunique() >= 2:
        df_rate["group"] = df[nbits_col].astype(int).astype(str) + "-bit"
        grp = (
            df_rate.groupby("group", as_index=False)
            .agg(n=("succ", "count"), hits=("succ", "sum"))
        )
        grp["_sort"] = grp["group"].str.replace("-bit", "", regex=False).astype(int)
        grp = grp.sort_values("_sort").drop(columns="_sort")
    else:
        label = (
            f"{int(df[nbits_col].dropna().iloc[0])}-bit\n(N={len(df_rate):,})"
            if (nbits_col is not None and not df[nbits_col].dropna().empty)
            else f"Semua\n(N={len(df_rate):,})"
        )
        grp = pd.DataFrame(
            {"group": [label], "n": [len(df_rate)], "hits": [int(df_rate["succ"].sum())]}
        )

    grp["rate"] = grp["hits"] / grp["n"]
    cis = [_wilson_ci(r.hits, r.n) for r in grp.itertuples()]
    err_lo = [max(0.0, (r.rate - ci[0]) * 100.0) for r, ci in zip(grp.itertuples(), cis)]
    err_hi = [max(0.0, (ci[1] - r.rate) * 100.0) for r, ci in zip(grp.itertuples(), cis)]

    x = np.arange(len(grp))
    bars = ax2.bar(
        x,
        grp["rate"] * 100.0,
        yerr=[err_lo, err_hi],
        capsize=5,
        width=0.52,
        color=COLORS["green"],
        alpha=0.88,
        edgecolor="white",
        error_kw=dict(ecolor="#1E293B", elinewidth=1.2),
        zorder=3,
    )
    ax2.axhline(
        50.0,
        color=COLORS["red"],
        linestyle="--",
        linewidth=1.9,
        label=r"Prediksi teori: 50.0% ($p = 1/2$)",
        zorder=4,
    )
    for rect, row, hi in zip(bars, grp.itertuples(), err_hi):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            row.rate * 100.0 + hi + 2.2,
            f"{row.rate * 100.0:.2f}%\n({int(row.hits):,}/{int(row.n):,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1E293B",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(grp["group"])
    ymax_b = max(82.0, float((grp["rate"] * 100.0 + np.array(err_hi)).max()) + 18.0)
    ax2.set_ylim(0, min(112.0, ymax_b))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("Ukuran modulus RSA/Rabin")
    ax2.set_ylabel("Tingkat keberhasilan per percobaan")
    ax2.set_title("(b) Peluang Sukses 1 Percobaan (95% Wilson CI)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right")

    fig.suptitle(
        f"Evaluasi Empiris Reduksi Oracle Akar Kuadrat Rabin W11.3 (N = {len(df):,})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig_rabin_oracle", formats, dpi)


# ---------------------------------------------------------------------------
# 3. Eksperimen Ambang Serangan Wiener (W11.5 / Q11.5)
# ---------------------------------------------------------------------------


def plot_wiener_sweep(
    csv_path: Path,
    out_dir: Path,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Buat grafik ambang keberhasilan dan biaya komputasi dari wiener_sweep.csv."""
    df = pd.read_csv(csv_path)
    ratio_col = _pick_col(df, ("d_ratio_target", "d_ratio", "d_ratio_actual", "ratio"))
    actual_ratio_col = _pick_col(df, ("d_ratio_actual", "d_ratio_target", "ratio"))
    succ_col = _pick_col(df, ("success", "recovered", "attack_success"))
    nbits_col = _pick_col(df, ("n_bits", "n_bit_len", "key_bits"))
    conv_col = _pick_col(df, ("convergents_checked", "convergents", "n_convergents"))
    time_col = _pick_col(df, ("elapsed_ms", "time_ms", "runtime_ms"))
    bound_col = _pick_col(df, ("below_theoretical_bound", "below_bound"))

    if ratio_col is None or succ_col is None:
        raise ValueError(
            f"Kolom rasio atau sukses tidak ditemukan di {csv_path}: {list(df.columns)}"
        )

    df = df.copy()
    df["_ratio"] = pd.to_numeric(df[ratio_col], errors="coerce")
    df["_ratio_actual"] = (
        pd.to_numeric(df[actual_ratio_col], errors="coerce")
        if actual_ratio_col is not None
        else df["_ratio"]
    )
    df["_succ"] = _as_binary(df[succ_col])
    df = df.dropna(subset=["_ratio"])

    if nbits_col is not None and not df[nbits_col].dropna().empty:
        n_bits_values = sorted(df[nbits_col].dropna().astype(int).unique().tolist())
        n_bits_ref = float(n_bits_values[len(n_bits_values) // 2])
        n_bits_label = (
            f"{n_bits_values[0]}-bit"
            if len(n_bits_values) == 1
            else f"{n_bits_values[0]}-{n_bits_values[-1]}-bit"
        )
    else:
        n_bits_ref = 512.0
        n_bits_label = "n-bit"

    wiener_bound = _wiener_ratio_bound(n_bits_ref)

    # Agregasi per target rasio bit d/n
    grp = (
        df.groupby("_ratio", as_index=False)
        .agg(
            n=("_succ", "count"),
            hits=("_succ", "sum"),
            ratio_actual_mean=("_ratio_actual", "mean"),
        )
        .sort_values("_ratio")
    )
    grp["rate"] = grp["hits"] / grp["n"]
    cis = [_wilson_ci(r.hits, r.n) for r in grp.itertuples()]
    err_lo = [max(0.0, (r.rate - ci[0]) * 100.0) for r, ci in zip(grp.itertuples(), cis)]
    err_hi = [max(0.0, (ci[1] - r.rate) * 100.0) for r, ci in zip(grp.itertuples(), cis)]

    # --- Figur 3a: Kurva keberhasilan vs rasio panjang bit d / n ---
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    xmin = min(float(grp["_ratio"].min()) - 0.01, wiener_bound - 0.02)
    xmax = max(float(grp["_ratio"].max()) + 0.01, 0.305)

    # Arsiran zona teoretis
    ax.axvspan(xmin, wiener_bound, color=COLORS["light_red"], alpha=0.28, zorder=0)
    ax.axvspan(wiener_bound, xmax, color=COLORS["light_blue"], alpha=0.14, zorder=0)

    # Sebaran titik aktual bila kolom below_theoretical_bound tersedia
    if bound_col is not None:
        df["_below"] = _as_binary(df[bound_col])
        below_df = df[df["_below"] == 1]
        above_df = df[df["_below"] == 0]
        if not below_df.empty:
            rng_jitter = np.random.default_rng(42)
            y_j = below_df["_succ"].to_numpy() * 100.0 + rng_jitter.uniform(-2.0, 2.0, len(below_df))
            ax.scatter(
                below_df["_ratio_actual"],
                y_j,
                s=14,
                alpha=0.18,
                color=COLORS["red"],
                linewidths=0,
                label=r"Sampel individu ($d < n^{1/4}/3$)",
                zorder=1,
            )
        if not above_df.empty:
            rng_jitter = np.random.default_rng(43)
            y_j = above_df["_succ"].to_numpy() * 100.0 + rng_jitter.uniform(-2.0, 2.0, len(above_df))
            ax.scatter(
                above_df["_ratio_actual"],
                y_j,
                s=14,
                alpha=0.18,
                color=COLORS["slate"],
                linewidths=0,
                label=r"Sampel individu ($d \geq n^{1/4}/3$)",
                zorder=1,
            )

    ax.errorbar(
        grp["_ratio"],
        grp["rate"] * 100.0,
        yerr=[err_lo, err_hi],
        fmt="o-",
        color=COLORS["blue"],
        linewidth=2.2,
        markersize=6.2,
        capsize=3.5,
        ecolor="#1E293B",
        elinewidth=1.0,
        label="Tingkat sukses per rasio (95% Wilson CI)",
        zorder=4,
    )

    ax.axvline(
        wiener_bound,
        color=COLORS["red"],
        linestyle="--",
        linewidth=2.0,
        label=rf"Batas Wiener $n^{{1/4}}/3$ ({wiener_bound:.4f}, {int(n_bits_ref)}-bit)",
        zorder=3,
    )
    ax.axvline(
        0.25,
        color=COLORS["amber"],
        linestyle=":",
        linewidth=1.9,
        label=r"Referensi $n^{1/4}$ (0.2500)",
        zorder=3,
    )
    ax.axvline(
        0.292,
        color=COLORS["gray"],
        linestyle="-.",
        linewidth=1.5,
        label="Batas Boneh-Durfee (0.2920, referensi)",
        zorder=2,
    )

    ax.text(
        0.5 * (xmin + wiener_bound),
        52.0,
        "Zona rentan\n(dijamin teori\nWiener 100%)",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#7F1D1D",
        fontweight="bold",
    )
    safe_x = 0.5 * (max(0.292, wiener_bound) + xmax)
    ax.text(
        safe_x,
        52.0,
        "Zona aman dari\nserangan Wiener\n" + r"($d \gg n^{1/4}/3$)",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#1E3A5F",
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-6, 108)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlabel(r"Rasio panjang bit eksponen privat terhadap modulus ($\log_2 d / \log_2 n$)")
    ax.set_ylabel("Tingkat keberhasilan serangan Wiener")
    ax.set_title(
        f"Ambang Keberhasilan Serangan Wiener W11.5 ({n_bits_label}, N = {len(df):,} kunci)"
    )
    ax.legend(loc="lower left", fontsize=8.0)

    saved = _save_figure(fig, out_dir, "fig_wiener_threshold", formats, dpi)

    # --- Figur 3b: Biaya serangan (jumlah konvergen & waktu eksekusi) ---
    if conv_col is not None or time_col is not None:
        fig2, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(11.2, 4.5))

        if conv_col is not None:
            df["_conv"] = pd.to_numeric(df[conv_col], errors="coerce")
            for succ_val, lbl, clr, mrk in (
                (1, "Serangan berhasil", COLORS["red"], "o"),
                (0, "Serangan gagal", COLORS["blue"], "s"),
            ):
                sub = df[(df["_succ"] == succ_val) & df["_conv"].notna()]
                if sub.empty:
                    continue
                sg = (
                    sub.groupby("_ratio", as_index=False)
                    .agg(
                        med=("_conv", "median"),
                        q25=("_conv", lambda s: s.quantile(0.25)),
                        q75=("_conv", lambda s: s.quantile(0.75)),
                    )
                    .sort_values("_ratio")
                )
                ax_c.plot(
                    sg["_ratio"],
                    sg["med"],
                    f"{mrk}-",
                    color=clr,
                    linewidth=1.8,
                    markersize=5,
                    label=f"{lbl} (median & IQR)",
                )
                ax_c.fill_between(sg["_ratio"], sg["q25"], sg["q75"], color=clr, alpha=0.16)
            ax_c.axvline(wiener_bound, color=COLORS["red"], linestyle="--", linewidth=1.4, alpha=0.8)
            ax_c.set_xlabel(r"Rasio target bit $d / n$")
            ax_c.set_ylabel("Jumlah konvergen pecahan lanjutan diperiksa")
            ax_c.set_title("(a) Konvergen yang Diperiksa per Kunci")
            ax_c.legend(loc="best")
        else:
            ax_c.text(0.5, 0.5, "Kolom 'convergents_checked' tidak tersedia", ha="center", va="center")
            ax_c.set_axis_off()

        if time_col is not None:
            df["_time"] = pd.to_numeric(df[time_col], errors="coerce")
            tg = (
                df[df["_time"].notna()]
                .groupby("_ratio", as_index=False)
                .agg(
                    mean=("_time", "mean"),
                    med=("_time", "median"),
                    q25=("_time", lambda s: s.quantile(0.25)),
                    q75=("_time", lambda s: s.quantile(0.75)),
                )
                .sort_values("_ratio")
            )
            ax_t.plot(
                tg["_ratio"],
                tg["med"],
                "o-",
                color=COLORS["green"],
                linewidth=2.0,
                markersize=5,
                label="Median waktu (dengan IQR)",
            )
            ax_t.fill_between(tg["_ratio"], tg["q25"], tg["q75"], color=COLORS["green"], alpha=0.18)
            ax_t.plot(
                tg["_ratio"],
                tg["mean"],
                "^--",
                color=COLORS["amber"],
                linewidth=1.5,
                markersize=4.5,
                label="Rata-rata waktu",
            )
            ax_t.axvline(
                wiener_bound,
                color=COLORS["red"],
                linestyle="--",
                linewidth=1.4,
                alpha=0.8,
                label=rf"$n^{{1/4}}/3$ ({wiener_bound:.4f})",
            )
            ax_t.set_xlabel(r"Rasio target bit $d / n$")
            ax_t.set_ylabel("Waktu eksekusi (ms)")
            ax_t.set_title("(b) Waktu Eksekusi Serangan Wiener")
            ax_t.set_ylim(bottom=0)
            ax_t.legend(loc="best")
        else:
            ax_t.text(0.5, 0.5, "Kolom 'elapsed_ms' tidak tersedia", ha="center", va="center")
            ax_t.set_axis_off()

        fig2.suptitle(
            f"Profil Biaya Komputasi Serangan Wiener ({n_bits_label}, N = {len(df):,} kunci)",
            fontsize=12.5,
            fontweight="bold",
            y=1.02,
        )
        fig2.tight_layout()
        saved.extend(_save_figure(fig2, out_dir, "fig_wiener_cost", formats, dpi))

    return saved


# ---------------------------------------------------------------------------
# 4. Pengembangan P11.3: RSA-CRT dengan d_p, d_q Kecil (Q11.7)
# ---------------------------------------------------------------------------


def plot_crt_small_d(
    csv_path: Path,
    out_dir: Path,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Buat visualisasi 2-panel untuk crt_small_d.csv (P11.3 / Q11.7)."""
    df = pd.read_csv(csv_path)
    dp_bits_col = _pick_col(df, ("dp_bits", "d_p_bits"))
    dq_bits_col = _pick_col(df, ("dq_bits", "d_q_bits"))
    full_d_col = _pick_col(df, ("full_d_bits", "d_bits"))
    nbits_col = _pick_col(df, ("n_bits", "key_bits"))
    wiener_col = _pick_col(df, ("wiener_success", "wiener_ok"))
    dp_att_col = _pick_col(df, ("dp_attack_success", "crt_attack_success", "attack_success"))
    attempts_col = _pick_col(df, ("dp_attempts", "attempts", "trials"))
    time_col = _pick_col(df, ("elapsed_ms", "time_ms"))

    if wiener_col is None and dp_att_col is None:
        raise ValueError(
            f"Kolom hasil serangan tidak ditemukan di {csv_path}: {list(df.columns)}"
        )

    df = df.copy()
    if wiener_col is not None:
        df["_wiener"] = _as_binary(df[wiener_col])
    if dp_att_col is not None:
        df["_dp_att"] = _as_binary(df[dp_att_col])

    n_bits_info = ""
    n_bits_ref = 512.0
    if nbits_col is not None and not df[nbits_col].dropna().empty:
        uniq_b = sorted(df[nbits_col].dropna().astype(int).unique().tolist())
        n_bits_ref = float(uniq_b[len(uniq_b) // 2])
        n_bits_info = f"{uniq_b[0]}-bit" if len(uniq_b) == 1 else f"{uniq_b[0]}-{uniq_b[-1]}-bit"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7))

    # Panel (a): Perbandingan tingkat keberhasilan Wiener vs Serangan d_p kecil
    has_multi_dp = dp_bits_col is not None and df[dp_bits_col].dropna().nunique() >= 2
    if has_multi_dp:
        df["_dpb"] = pd.to_numeric(df[dp_bits_col], errors="coerce").astype("Int64")
        groups = sorted(df["_dpb"].dropna().unique().tolist())
        x = np.arange(len(groups))
        x_labels = [f"{int(g)}-bit" for g in groups]
        series_defs = []
        if wiener_col is not None:
            series_defs.append(("_wiener", r"Serangan Wiener ($d$ penuh)", COLORS["blue"]))
        if dp_att_col is not None:
            series_defs.append(("_dp_att", r"Serangan langsung $d_p$ kecil", COLORS["red"]))
        width = 0.36 if len(series_defs) == 2 else 0.52
        offsets = [-width / 2, width / 2] if len(series_defs) == 2 else [0.0]

        for (col, lbl, clr), off in zip(series_defs, offsets):
            rates, lo_err, hi_err = [], [], []
            for g in groups:
                sub = df[df["_dpb"] == g][col]
                hits = float(sub.sum())
                n = float(len(sub))
                r = hits / n if n > 0 else 0.0
                lo, hi = _wilson_ci(hits, n)
                rates.append(r * 100.0)
                lo_err.append(max(0.0, (r - lo) * 100.0))
                hi_err.append(max(0.0, (hi - r) * 100.0))
            bars = ax1.bar(
                x + off,
                rates,
                width=width,
                yerr=[lo_err, hi_err],
                capsize=3.5,
                color=clr,
                alpha=0.9,
                edgecolor="white",
                error_kw=dict(ecolor="#1E293B", elinewidth=1.0),
                label=lbl,
                zorder=3,
            )
            for rect, val, hi in zip(bars, rates, hi_err):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    val + hi + 2.0,
                    f"{val:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#1E293B",
                )
        ax1.set_xticks(x)
        ax1.set_xticklabels(x_labels)
        ax1.set_xlabel(r"Ukuran bit eksponen CRT ($d_p$)")
    else:
        labels, rates, lo_err, hi_err, clrs = [], [], [], [], []
        if wiener_col is not None:
            hits, n = float(df["_wiener"].sum()), float(len(df))
            r = hits / n
            lo, hi = _wilson_ci(hits, n)
            labels.append("Serangan Wiener\n" + r"($d$ penuh)")
            rates.append(r * 100.0)
            lo_err.append(max(0.0, (r - lo) * 100.0))
            hi_err.append(max(0.0, (hi - r) * 100.0))
            clrs.append(COLORS["blue"])
        if dp_att_col is not None:
            hits, n = float(df["_dp_att"].sum()), float(len(df))
            r = hits / n
            lo, hi = _wilson_ci(hits, n)
            labels.append("Serangan langsung\n" + r"($d_p$ kecil)")
            rates.append(r * 100.0)
            lo_err.append(max(0.0, (r - lo) * 100.0))
            hi_err.append(max(0.0, (hi - r) * 100.0))
            clrs.append(COLORS["red"])
        x = np.arange(len(labels))
        bars = ax1.bar(
            x,
            rates,
            width=0.5,
            yerr=[lo_err, hi_err],
            capsize=5,
            color=clrs,
            alpha=0.9,
            edgecolor="white",
            error_kw=dict(ecolor="#1E293B", elinewidth=1.2),
            zorder=3,
        )
        for rect, val, hi in zip(bars, rates, hi_err):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + hi + 2.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        dp_note = (
            rf"Ukuran $d_p = {int(df[dp_bits_col].dropna().iloc[0])}$-bit"
            if (dp_bits_col is not None and not df[dp_bits_col].dropna().empty)
            else "Metode serangan"
        )
        ax1.set_xlabel(dp_note)

    ax1.set_ylim(0, 118)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_ylabel("Tingkat keberhasilan (95% Wilson CI)")
    ax1.set_title(r"(a) Wiener Klasik vs Serangan $d_p$ Kecil")
    ax1.grid(axis="x", visible=False)
    if has_multi_dp:
        ax1.legend(loc="best")

    # Panel (b): Biaya serangan (jika multi dp_bits) atau perbandingan panjang bit
    if has_multi_dp and (time_col is not None or attempts_col is not None):
        metric_col = time_col if time_col is not None else attempts_col
        metric_label = (
            r"Waktu eksekusi serangan $d_p$ (ms)"
            if metric_col == time_col
            else r"Jumlah percobaan pada serangan $d_p$"
        )
        df["_metric"] = pd.to_numeric(df[metric_col], errors="coerce")
        mg = (
            df[df["_metric"].notna()]
            .groupby("_dpb", as_index=False)
            .agg(
                med=("_metric", "median"),
                q25=("_metric", lambda s: s.quantile(0.25)),
                q75=("_metric", lambda s: s.quantile(0.75)),
            )
            .sort_values("_dpb")
        )
        ax2.plot(
            mg["_dpb"].astype(float),
            mg["med"],
            "o-",
            color=COLORS["green"],
            linewidth=2.0,
            markersize=6,
            label="Median (dengan IQR)",
        )
        ax2.fill_between(mg["_dpb"].astype(float), mg["q25"], mg["q75"], color=COLORS["green"], alpha=0.18)
        if mg["med"].min() > 0 and mg["med"].max() / max(mg["med"].min(), 1e-12) >= 20:
            ax2.set_yscale("log")
        ax2.set_xlabel(r"Ukuran bit eksponen CRT ($d_p$)")
        ax2.set_ylabel(metric_label)
        ax2.set_title(r"(b) Skalabilitas Biaya Serangan $d_p$ Kecil")
        ax2.legend(loc="best")
    elif full_d_col is not None and dp_bits_col is not None:
        bit_series, bit_labels, bit_colors = [], [], []
        for col, lbl, clr in (
            (dp_bits_col, r"$d_p$", COLORS["red"]),
            (dq_bits_col, r"$d_q$", COLORS["amber"]),
            (full_d_col, r"$d$ penuh", COLORS["blue"]),
        ):
            if col is not None and col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if not vals.empty:
                    bit_series.append(vals.to_numpy())
                    bit_labels.append(lbl)
                    bit_colors.append(clr)
        x_b = np.arange(len(bit_series))
        means = [float(np.mean(v)) for v in bit_series]
        stds = [float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for v in bit_series]
        bars = ax2.bar(
            x_b,
            means,
            yerr=stds,
            capsize=4,
            width=0.52,
            color=bit_colors,
            alpha=0.9,
            edgecolor="white",
            error_kw=dict(ecolor="#1E293B", elinewidth=1.1),
            zorder=3,
        )
        wiener_bits = 0.25 * n_bits_ref - math.log2(3.0)
        ax2.axhline(
            wiener_bits,
            color=COLORS["red"],
            linestyle="--",
            linewidth=1.7,
            label=rf"Batas Wiener $n^{{1/4}}/3$ ($\approx$ {wiener_bits:.1f} bit)",
            zorder=4,
        )
        for rect, m, s in zip(bars, means, stds):
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                m + s + max(means) * 0.025,
                f"{m:.1f} bit",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )
        ax2.set_xticks(x_b)
        ax2.set_xticklabels(bit_labels)
        ax2.set_ylim(0, max(max(means) + max(stds), wiener_bits) * 1.24)
        ax2.set_ylabel("Panjang bit (rata-rata ± simpangan baku)")
        ax2.set_title(r"(b) Mengapa $d$ Penuh Terlihat Aman dari Wiener")
        ax2.grid(axis="x", visible=False)
        ax2.legend(loc="upper left")
    else:
        ax2.text(0.5, 0.5, "Data ukuran bit / biaya tidak tersedia", ha="center", va="center")
        ax2.set_axis_off()

    suffix = f" ({n_bits_info}, N = {len(df):,})" if n_bits_info else f" (N = {len(df):,})"
    fig.suptitle(
        r"Analisis Keamanan RSA-CRT dengan $d_p, d_q$ Kecil - P11.3" + suffix,
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig_crt_small_d", formats, dpi)


# ---------------------------------------------------------------------------
# Entrypoint Utama (Kompatibel dengan scripts/run_all.py & CLI)
# ---------------------------------------------------------------------------


def generate_all_plots(
    data_dir: str | Path = ROOT / "data",
    out_dir: str | Path | None = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 200,
) -> list[Path]:
    """Hasilkan seluruh grafik dari CSV yang tersedia di ``data_dir``.

    File CSV yang belum tersedia dilewati secara aman agar kompatibel dengan
    eksekusi ``run_all.py --allow-missing`` maupun demo parsial di Colab.
    """
    _apply_style()
    data_path = Path(data_dir)
    out_path = Path(out_dir) if out_dir is not None else (data_path / "figures")
    out_path.mkdir(parents=True, exist_ok=True)

    jobs = [
        ("las_vegas_trials.csv", plot_las_vegas, "W11.1 / Q11.6 (Rian)"),
        ("rabin_oracle_trials.csv", plot_rabin_oracle, "W11.3 / Q11.3 (Mala)"),
        ("wiener_sweep.csv", plot_wiener_sweep, "W11.5 / Q11.5 (Nabila)"),
        ("crt_small_d.csv", plot_crt_small_d, "P11.3 / Q11.7 (Amar)"),
    ]

    generated: list[Path] = []
    for filename, plot_fn, desc in jobs:
        csv_file = data_path / filename
        if not csv_file.exists() or csv_file.stat().st_size == 0:
            print(f"  [SKIP] {filename} belum ditemukan di {data_path} ({desc})")
            continue
        paths = plot_fn(csv_file, out_path, formats=formats, dpi=dpi)
        names = ", ".join(p.name for p in paths)
        print(f"  [OK]   {filename} -> {names}")
        generated.extend(paths)

    if not generated:
        print(f"  [PERINGATAN] Tidak ada file CSV eksperimen yang dapat diplot di {data_path}.")
    return generated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Buat seluruh grafik laporan MA4151 Topik 11 dari file CSV eksperimen."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Folder sumber CSV eksperimen (default: <root>/data).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder output grafik (default: <data-dir>/figures).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png"],
        choices=["png", "pdf", "svg"],
        help="Format output gambar (default: png; contoh LaTeX: --formats png pdf).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Resolusi DPI untuk format raster seperti PNG (default: 200).",
    )
    return parser.parse_args(argv)


def main(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    argv: Optional[Sequence[str]] = None,
) -> int:
    if data_dir is not None or out_dir is not None:
        paths = generate_all_plots(
            data_dir=data_dir or (ROOT / "data"),
            out_dir=out_dir,
        )
        return 0 if paths else 1

    args = parse_args(argv)
    paths = generate_all_plots(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        formats=args.formats,
        dpi=args.dpi,
    )
    return 0 if paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
