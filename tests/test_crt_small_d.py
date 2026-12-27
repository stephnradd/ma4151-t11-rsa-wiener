"""Unit tests untuk src/crt_small_d.py (P11.3 - MA4151 Topik 11).

Menguji analisis RSA-CRT dengan eksponen privat lokal (d_p, d_q) kecil:
    1. Keruntuhan keamanan terhadap serangan pemulihan langsung d_p
       melalui gcd(m^(e * d_p) - m, n) meski eksponen penuh d besar
       dan serangan Wiener gagal.
    2. Penanganan batas pencarian (dp_max_bits) dan reprodusibilitas RNG.
    3. Skema CSV, invarian nilai, serta reprodusibilitas kolom deterministik
       pada run_crt_small_d_experiment (data/crt_small_d.csv).

Catatan penyesuaian kontrak internal:
    - Bila nama key dict kembalian demo_small_dp_collapse berbeda dari
      {"success", "dp", "factors", "attempts", "elapsed_ms"} di implementasi
      src/crt_small_d.py (mis. "trials" alih-alih "attempts"), sesuaikan
      pemeriksaan key pada bagian 2.

Jalankan dari root repositori dengan:
    pytest -v tests/test_crt_small_d.py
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

from src.crt_small_d import (
    demo_small_dp_collapse,
    run_crt_small_d_experiment,
)


EXPECTED_CSV_COLUMNS = [
    "trial_id",
    "n_bits",
    "dp_bits",
    "dq_bits",
    "full_d_bits",
    "wiener_success",
    "dp_attack_success",
    "dp_attempts",
    "elapsed_ms",
    "seed",
]

DETERMINISTIC_CSV_COLUMNS = [
    col for col in EXPECTED_CSV_COLUMNS if col != "elapsed_ms"
]


# ---------------------------------------------------------------------------
# Data kunci referensi terverifikasi (d_p, d_q kecil; d penuh besar; Wiener gagal)
# ---------------------------------------------------------------------------

# Contoh kecil: n=21 bit, d=20 bit, d_p=5, d_q=7, d > n^(1/4)/3
SMALL_KEY = {
    "p": 1009,
    "q": 1223,
    "n": 1234007,
    "e": 252605,
    "d": 1013045,
    "dp": 5,
    "dq": 7,
}

# Contoh 128-bit: d_p=103 (7 bit), d_q=101 (7 bit), d=127 bit, Wiener gagal
MED_128_KEY = {
    "p": 15797991274639915631,
    "q": 16319523657909543377,
    "n": 257815692353934645630341105889014825887,
    "e": 61992720723104440290884041205790725837,
    "dp": 103,  # sesuai p = 15797991274639915631
    "dq": 101,  # sesuai q = 16319523657909543377
}

# Contoh 128-bit dengan d_p=257, d_q=263 (keduanya > 2^8 - 1 = 255)
OUT_OF_BUDGET_128_KEY = {
    "p": 16231793829986840849,
    "q": 17070454183419799271,
    "n": 277084092889506553422618095095003221079,
    "e": 89567550188590989749034769415136751777,
    "dp": 257,
    "dq": 263,
}


def _wiener_attack_succeeds(e: int, n: int) -> bool:
    """Pengecekan cepat apakah serangan Wiener pecahan lanjutan e/n berhasil."""
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    num, den = e, n

    while den:
        a, r = divmod(num, den)
        num, den = den, r
        p_prev, p_curr = p_curr, a * p_curr + p_prev
        q_prev, q_curr = q_curr, a * q_curr + q_prev
        k, d = p_curr, q_curr
        if k == 0 or (e * d - 1) % k != 0:
            continue
        phi = (e * d - 1) // k
        b = n - phi + 1
        disc = b * b - 4 * n
        if disc >= 0:
            s = math.isqrt(disc)
            if s * s == disc and (b - s) % 2 == 0:
                p, q = (b - s) // 2, (b + s) // 2
                if 1 < p < n and 1 < q < n and p * q == n:
                    return True
    return False


# ---------------------------------------------------------------------------
# 1. Validasi matematis kunci referensi P11.3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [SMALL_KEY, MED_128_KEY, OUT_OF_BUDGET_128_KEY],
)
def test_reference_crt_keys_defeat_wiener_but_have_small_dp_dq(key: dict) -> None:
    p, q, n, e, dp, dq = (
        key["p"],
        key["q"],
        key["n"],
        key["e"],
        key["dp"],
        key["dq"],
    )
    assert p * q == n
    assert (e * dp) % (p - 1) == 1
    assert (e * dq) % (q - 1) == 1
    # Eksponen penuh d besar dan serangan Wiener gagal
    phi = (p - 1) * (q - 1)
    full_d = pow(e, -1, phi)
    assert full_d > n ** 0.25 / 3
    assert _wiener_attack_succeeds(e, n) is False


# ---------------------------------------------------------------------------
# 2. demo_small_dp_collapse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key, dp_max_bits",
    [
        (SMALL_KEY, 4),    # batas 2^4 = 16, d_p = 5
        (MED_128_KEY, 8),  # batas 2^8 = 256, min(d_p, d_q) = 101
    ],
)
def test_demo_small_dp_collapse_recovers_factors(
    key: dict, dp_max_bits: int
) -> None:
    p, q, n, e, dp, dq = (
        key["p"],
        key["q"],
        key["n"],
        key["e"],
        key["dp"],
        key["dq"],
    )
    res = demo_small_dp_collapse(n, e, dp_max_bits=dp_max_bits, rng=random.Random(42))

    assert set(res.keys()) >= {"success", "dp", "factors", "attempts", "elapsed_ms"}
    assert res["success"] is True
    assert res["factors"] == (min(p, q), max(p, q))
    assert res["factors"][0] * res["factors"][1] == n
    assert isinstance(res["dp"], int)
    assert 1 <= res["dp"] < (1 << dp_max_bits)
    assert res["dp"] in (dp, dq)
    assert isinstance(res["attempts"], int) and res["attempts"] >= 1
    assert math.isfinite(res["elapsed_ms"]) and res["elapsed_ms"] >= 0.0


def test_demo_small_dp_collapse_exceeds_budget_returns_failure() -> None:
    # d_p = 257 dan d_q = 263 berada di atas batas 2^6 = 64 (maupun 2^8 = 256).
    key = OUT_OF_BUDGET_128_KEY
    res = demo_small_dp_collapse(
        key["n"], key["e"], dp_max_bits=6, rng=random.Random(42)
    )

    assert set(res.keys()) >= {"success", "dp", "factors", "attempts", "elapsed_ms"}
    assert res["success"] is False
    assert res["dp"] is None
    assert res["factors"] is None
    assert isinstance(res["attempts"], int) and res["attempts"] >= 1
    assert math.isfinite(res["elapsed_ms"]) and res["elapsed_ms"] >= 0.0


def test_demo_small_dp_collapse_reproducible_and_default_rng() -> None:
    n, e = MED_128_KEY["n"], MED_128_KEY["e"]
    res1 = demo_small_dp_collapse(n, e, dp_max_bits=8, rng=random.Random(99))
    res2 = demo_small_dp_collapse(n, e, dp_max_bits=8, rng=random.Random(99))

    # Bandingkan seluruh field deterministik (kecuali waktu eksekusi elapsed_ms)
    for field in ("success", "dp", "factors", "attempts"):
        assert res1[field] == res2[field]

    res_default = demo_small_dp_collapse(n, e, dp_max_bits=8)
    assert res_default["success"] is True
    assert res_default["factors"] == (MED_128_KEY["p"], MED_128_KEY["q"])


# ---------------------------------------------------------------------------
# 3. run_crt_small_d_experiment (kontrak run_all.py & skema CSV P11.3)
# ---------------------------------------------------------------------------


def test_run_crt_small_d_experiment_csv_schema_and_reproducibility(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "crt_run1.csv"
    out2 = tmp_path / "crt_run2.csv"

    num_keys = 3
    key_bits = 256
    seed = 42

    run_crt_small_d_experiment(
        num_keys=num_keys,
        key_bits=key_bits,
        seed=seed,
        out_csv=str(out1),
    )
    run_crt_small_d_experiment(
        num_keys=num_keys,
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

    assert len(rows1) == num_keys
    assert len(rows2) == num_keys

    # Reprodusibilitas penuh pada kolom deterministik (elapsed_ms wajar berbeda antar run)
    for r1, r2 in zip(rows1, rows2):
        for col in DETERMINISTIC_CSV_COLUMNS:
            assert r1[col] == r2[col], f"Kolom {col} tidak reprodusibel: {r1[col]} vs {r2[col]}"

    trial_ids = set()
    for row in rows1:
        trial_id = int(row["trial_id"])
        n_bits = int(row["n_bits"])
        dp_bits = int(row["dp_bits"])
        dq_bits = int(row["dq_bits"])
        full_d_bits = int(row["full_d_bits"])
        wiener_success = int(row["wiener_success"])
        dp_attack_success = int(row["dp_attack_success"])
        dp_attempts = int(row["dp_attempts"])
        elapsed_ms = float(row["elapsed_ms"])
        row_seed = int(row["seed"])

        trial_ids.add(trial_id)
        assert n_bits == key_bits
        assert 1 <= dp_bits <= key_bits // 2
        assert 1 <= dq_bits <= key_bits // 2
        assert 1 <= full_d_bits <= key_bits
        assert wiener_success in (0, 1)
        assert dp_attack_success in (0, 1)
        assert dp_attempts >= 1
        assert math.isfinite(elapsed_ms) and elapsed_ms >= 0.0
        assert row_seed == seed

    assert trial_ids == set(range(num_keys))