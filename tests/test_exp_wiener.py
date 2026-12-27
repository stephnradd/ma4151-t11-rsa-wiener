"""Unit tests untuk src/exp_wiener.py (W11.5 & Q11.5 - MA4151 Topik 11).

Menguji eksperimen sapuan ambang serangan Wiener pada RSA:
    1. Pembangkitan kunci RSA dengan eksponen privat d berasio bit tertentu
       melalui generate_weak_d_rsa_key (termasuk kendala seimbang q < p < 2q).
    2. Integrasi dengan src/wiener_attack.py terhadap batas teoretis Wiener
       d < n^(1/4) / 3 (ekuivalen bilangan bulat: 81 * d^4 < n).
    3. Skema CSV, invarian tiap baris, reprodusibilitas kolom deterministik,
       dan tren ambang keberhasilan pada run_wiener_sweep (data/wiener_sweep.csv).

Catatan penyesuaian kontrak (sebelum menjalankan pytest):
    1. Signature fungsi eksperimen mengikuti kontrak scripts/run_all.py dan
       Sel 5A colab_demo_topik11.ipynb:
           run_wiener_sweep(bit_ratios, keys_per_ratio, key_bits, seed, out_csv)
       Bila implementasi di src/exp_wiener.py memakai signature rancangan awal
       (n_bits_list, d_ratios, trials_per_key, seed, out_csv), sesuaikan
       argumen pemanggilan pada bagian 3.
    2. Skema kolom CSV `data/wiener_sweep.csv` diuji terhadap:
           ["n_bits", "d_ratio_target", "n_bit_len", "d_bit_len",
            "d_ratio_actual", "below_theoretical_bound", "success",
            "convergents_checked", "elapsed_ms", "seed"]
    3. Kolom `below_theoretical_bound` harus memakai batas Wiener sebenarnya
       d < n^(1/4) / 3 (81 * d^4 < n atau isqrt(isqrt(n)) // 3), bukan
       sqrt(n) / 3.

Jalankan dari root repositori dengan:
    pytest -v tests/test_exp_wiener.py
"""

from __future__ import annotations

import csv
import math
import random
import sys
from pathlib import Path

import pytest

# Pastikan import `src.*` bekerja baik lewat `python -m pytest` maupun `pytest` langsung.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp_wiener import (
    generate_weak_d_rsa_key,
    run_wiener_sweep,
)
from src.utils import is_probable_prime
from src.wiener_attack import wiener_attack


EXPECTED_CSV_COLUMNS = [
    "n_bits",
    "d_ratio_target",
    "n_bit_len",
    "d_bit_len",
    "d_ratio_actual",
    "below_theoretical_bound",
    "success",
    "convergents_checked",
    "elapsed_ms",
    "seed",
]

DETERMINISTIC_CSV_COLUMNS = [
    col for col in EXPECTED_CSV_COLUMNS if col != "elapsed_ms"
]

# Selaras dengan WIENER_QUICK_RATIOS di scripts/run_all.py
QUICK_BIT_RATIOS = [0.15, 0.20, 0.24, 0.26, 0.30, 0.35]


def _assert_valid_rsa_key_dict(
    kp: dict,
    n_bits: int,
    d_ratio: float,
    enforce_balanced: bool = True,
) -> None:
    required_keys = {"n", "e", "d", "p", "q", "phi", "d_ratio_actual"}
    assert set(kp.keys()) >= required_keys

    n, e, d, p, q, phi = kp["n"], kp["e"], kp["d"], kp["p"], kp["q"], kp["phi"]
    d_ratio_actual = kp["d_ratio_actual"]

    for field_val in (n, e, d, p, q, phi):
        assert type(field_val) is int

    assert p != q
    assert is_probable_prime(p, rounds=40, rng=random.Random(42)) is True
    assert is_probable_prime(q, rounds=40, rng=random.Random(42)) is True
    assert p * q == n
    assert phi == (p - 1) * (q - 1)
    assert 0 < d < phi
    assert 0 < e < phi
    assert math.gcd(d, phi) == 1
    assert math.gcd(e, phi) == 1
    assert (e * d) % phi == 1

    if enforce_balanced:
        assert n.bit_length() == n_bits
        lo, hi = min(p, q), max(p, q)
        assert lo < hi < 2 * lo
    else:
        assert n_bits - 1 <= n.bit_length() <= n_bits

    expected_ratio = d.bit_length() / n.bit_length()
    assert math.isfinite(d_ratio_actual)
    assert math.isclose(d_ratio_actual, expected_ratio, rel_tol=1e-6, abs_tol=1e-6)
    assert abs(d_ratio_actual - d_ratio) <= 0.05


# ---------------------------------------------------------------------------
# 1. generate_weak_d_rsa_key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_bits, d_ratio",
    [
        (128, 0.20),
        (256, 0.20),
        (256, 0.28),
        (512, 0.20),
        (512, 0.35),
    ],
)
def test_generate_weak_d_rsa_key_properties(n_bits: int, d_ratio: float) -> None:
    rng = random.Random(1000 + n_bits + int(round(d_ratio * 100)))
    kp = generate_weak_d_rsa_key(n_bits, d_ratio, rng, enforce_balanced=True)
    _assert_valid_rsa_key_dict(kp, n_bits, d_ratio, enforce_balanced=True)


def test_generate_weak_d_rsa_key_unbalanced_mode() -> None:
    kp = generate_weak_d_rsa_key(256, 0.20, random.Random(404), enforce_balanced=False)
    _assert_valid_rsa_key_dict(kp, 256, 0.20, enforce_balanced=False)


def test_generate_weak_d_rsa_key_reproducible() -> None:
    kp1 = generate_weak_d_rsa_key(256, 0.20, random.Random(42))
    kp2 = generate_weak_d_rsa_key(256, 0.20, random.Random(42))
    kp3 = generate_weak_d_rsa_key(256, 0.20, random.Random(43))
    assert kp1 == kp2
    assert kp1 != kp3


# ---------------------------------------------------------------------------
# 2. Integrasi generate_weak_d_rsa_key + wiener_attack (Q11.4 & Q11.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_ratio", [0.15, 0.20])
def test_generated_key_below_wiener_bound_is_broken(d_ratio: float) -> None:
    kp = generate_weak_d_rsa_key(
        512, d_ratio, random.Random(500 + int(round(d_ratio * 100))), enforce_balanced=True
    )
    # Cek syarat teorema Wiener secara bulat: d < n^(1/4)/3 <=> 81 * d^4 < n
    assert 81 * (kp["d"] ** 4) < kp["n"]

    res = wiener_attack(kp["n"], kp["e"])
    expected_factors = (min(kp["p"], kp["q"]), max(kp["p"], kp["q"]))
    assert res["success"] is True
    assert res["factors"] == expected_factors
    assert res["d"] == kp["d"]


def test_generated_key_well_above_wiener_bound_resists_attack() -> None:
    kp = generate_weak_d_rsa_key(512, 0.35, random.Random(606), enforce_balanced=True)
    # Pada rasio 0.35 (512-bit), d ~ 2^179 >> n^(1/4)/3 ~ 2^126.4
    assert 81 * (kp["d"] ** 4) >= kp["n"]

    res = wiener_attack(kp["n"], kp["e"])
    assert res["success"] is False
    assert res["factors"] is None
    assert res["d"] is None


# ---------------------------------------------------------------------------
# 3. run_wiener_sweep (kontrak run_all.py & skema CSV W11.5)
# ---------------------------------------------------------------------------


def test_run_wiener_sweep_csv_schema_invariants_and_reproducibility(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "wiener_run1.csv"
    out2 = tmp_path / "wiener_run2.csv"

    bit_ratios = list(QUICK_BIT_RATIOS)
    keys_per_ratio = 2
    key_bits = 256
    seed = 42

    run_wiener_sweep(
        bit_ratios=bit_ratios,
        keys_per_ratio=keys_per_ratio,
        key_bits=key_bits,
        seed=seed,
        out_csv=str(out1),
    )
    run_wiener_sweep(
        bit_ratios=bit_ratios,
        keys_per_ratio=keys_per_ratio,
        key_bits=key_bits,
        seed=seed,
        out_csv=str(out2),
    )

    assert out1.exists()
    assert out2.exists()

    with out1.open("r", encoding="utf-8", newline="") as f1:
        reader1 = csv.DictReader(f1)
        assert reader1.fieldnames == EXPECTED_CSV_COLUMNS
        rows1 = list(reader1)

    with out2.open("r", encoding="utf-8", newline="") as f2:
        reader2 = csv.DictReader(f2)
        assert reader2.fieldnames == EXPECTED_CSV_COLUMNS
        rows2 = list(reader2)

    expected_total = len(bit_ratios) * keys_per_ratio
    assert len(rows1) == expected_total
    assert len(rows2) == expected_total

    # Reprodusibilitas penuh pada kolom deterministik (elapsed_ms wajar berbeda antar run)
    for r1, r2 in zip(rows1, rows2):
        for col in DETERMINISTIC_CSV_COLUMNS:
            assert r1[col] == r2[col], (
                f"Kolom {col} tidak reprodusibel: {r1[col]} vs {r2[col]}"
            )

    counts_by_ratio = {r: 0 for r in bit_ratios}
    for row in rows1:
        n_bits = int(row["n_bits"])
        d_ratio_target = float(row["d_ratio_target"])
        n_bit_len = int(row["n_bit_len"])
        d_bit_len = int(row["d_bit_len"])
        d_ratio_actual = float(row["d_ratio_actual"])
        below_bound = int(row["below_theoretical_bound"])
        success = int(row["success"])
        convergents_checked = int(row["convergents_checked"])
        elapsed_ms = float(row["elapsed_ms"])
        row_seed = int(row["seed"])

        assert n_bits == key_bits
        assert n_bit_len == key_bits
        assert 1 <= d_bit_len < n_bit_len
        assert math.isclose(
            d_ratio_actual, d_bit_len / n_bit_len, rel_tol=1e-3, abs_tol=1e-3
        )
        assert abs(d_ratio_actual - d_ratio_target) <= 0.05
        assert below_bound in (0, 1)
        assert success in (0, 1)
        assert convergents_checked >= 1
        assert math.isfinite(elapsed_ms) and elapsed_ms >= 0.0
        assert row_seed == seed

        matched = [r for r in bit_ratios if math.isclose(d_ratio_target, r, abs_tol=1e-6)]
        assert len(matched) == 1, f"d_ratio_target tidak dikenal: {d_ratio_target}"
        ratio_key = matched[0]
        counts_by_ratio[ratio_key] += 1

        # Teorema Wiener pada kunci seimbang: bila d < n^(1/4)/3 maka serangan wajib berhasil
        if below_bound == 1:
            assert success == 1, (
                f"Kunci dengan below_theoretical_bound=1 gagal dipecahkan (r={ratio_key})"
            )

        # Titik jauh di bawah ambang (256-bit: d_bits <= ~51 < 62.4)
        if ratio_key in (0.15, 0.20):
            assert below_bound == 1
            assert success == 1

        # Titik jauh di atas ambang (256-bit: d_bits ~ 90 >> 62.4).
        # Sekaligus mendeteksi bug bila batas memakai sqrt(n)/3 alih-alih n^(1/4)/3.
        if ratio_key == 0.35:
            assert below_bound == 0
            assert success == 0

    for r, cnt in counts_by_ratio.items():
        assert cnt == keys_per_ratio, (
            f"Jumlah baris untuk rasio {r} adalah {cnt}, seharusnya {keys_per_ratio}"
        )