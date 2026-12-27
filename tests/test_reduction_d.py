"""Unit tests untuk src/reduction_d.py (W11.1 & Q11.6 - MA4151 Topik 11).

Jalankan dari root repositori dengan:
    pytest -v tests/test_reduction_d.py
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import pytest

# Pastikan import `src.*` bekerja baik lewat `python -m pytest` maupun `pytest` langsung.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reduction_d import (
    decompose_ed_minus_1,
    factor_from_d,
    run_las_vegas_experiment,
)
from src.utils import generate_rsa_keypair


EXPECTED_CSV_COLUMNS = [
    "key_id",
    "run_id",
    "n_bits",
    "s",
    "trials",
    "success",
    "seed",
]


# ---------------------------------------------------------------------------
# 1. decompose_ed_minus_1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "e, d, expected_s, expected_r",
    [
        (17, 2753, 4, 2925),    # 17*2753 - 1 = 46800 = 2^4 * 2925
        (79, 1019, 2, 20125),   # 79*1019 - 1 = 80500 = 2^2 * 20125
        (17, 13, 2, 55),        # 17*13 - 1 = 220 = 2^2 * 55
        (3, 3, 3, 1),           # 8 = 2^3 * 1
        (3, 7, 2, 5),           # 20 = 2^2 * 5
        (5, 5, 3, 3),           # 24 = 2^3 * 3
    ],
)
def test_decompose_ed_minus_1_reference(
    e: int, d: int, expected_s: int, expected_r: int
) -> None:
    s, r = decompose_ed_minus_1(e, d)
    assert (s, r) == (expected_s, expected_r)
    assert r % 2 == 1
    assert (1 << s) * r == e * d - 1


def test_decompose_ed_minus_1_large_rsa_key() -> None:
    kp = generate_rsa_keypair(bits=512, e=65537, rng=random.Random(42))
    s, r = decompose_ed_minus_1(kp["e"], kp["d"])
    assert s >= 2  # karena p-1 dan q-1 genap, sehingga 4 | phi(n) | (ed - 1)
    assert r % 2 == 1
    assert (1 << s) * r == kp["e"] * kp["d"] - 1


# ---------------------------------------------------------------------------
# 2. factor_from_d (W11.1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, e, d, expected_factors, expected_s, expected_r",
    [
        (3233, 17, 2753, (53, 61), 4, 2925),   # contoh RSA klasik (s=4)
        (3337, 79, 1019, (47, 71), 2, 20125),  # contoh Stinson (kasus terburuk s=2)
        (253, 17, 13, (11, 23), 2, 55),        # kunci kecil (kasus terburuk s=2)
    ],
)
def test_factor_from_d_reference_keys(
    n: int,
    e: int,
    d: int,
    expected_factors: tuple[int, int],
    expected_s: int,
    expected_r: int,
) -> None:
    res = factor_from_d(n, e, d, max_trials=100, rng=random.Random(42))

    assert set(res.keys()) >= {"success", "factors", "trials", "s", "r"}
    assert res["success"] is True
    assert res["factors"] == expected_factors
    assert 1 <= res["trials"] <= 100
    assert res["s"] == expected_s
    assert res["r"] == expected_r
    assert (1 << res["s"]) * res["r"] == e * d - 1


@pytest.mark.parametrize("bits", [128, 256, 512])
@pytest.mark.parametrize("balanced", [True, False])
def test_factor_from_d_random_rsa_keys(bits: int, balanced: bool) -> None:
    kp = generate_rsa_keypair(
        bits=bits, e=65537, rng=random.Random(100 + bits + int(balanced)), balanced=balanced
    )
    expected = (min(kp["p"], kp["q"]), max(kp["p"], kp["q"]))
    res = factor_from_d(kp["n"], kp["e"], kp["d"], max_trials=100, rng=random.Random(42))

    assert res["success"] is True
    assert res["factors"] is not None
    p_found, q_found = res["factors"]
    assert p_found <= q_found
    assert (p_found, q_found) == expected
    assert p_found * q_found == kp["n"]
    assert 1 < p_found < kp["n"]
    assert 1 <= res["trials"] <= 100
    assert (res["s"], res["r"]) == decompose_ed_minus_1(kp["e"], kp["d"])


def test_factor_from_d_small_n_hits_non_coprime_branch() -> None:
    # Pada n = 15 (p=3, q=5), peluang gcd(w, 15) > 1 cukup tinggi untuk w in [2, 13].
    # Jalankan beberapa kali dengan seed tetap untuk memastikan hasil tetap tepat.
    n, p, q = 15, 3, 5
    e, d = 3, 3  # phi = 8, 3*3 = 9 ≡ 1 (mod 8)
    rng = random.Random(7)
    for _ in range(30):
        res = factor_from_d(n, e, d, max_trials=50, rng=rng)
        assert res["success"] is True
        assert res["factors"] == (p, q)
        assert 1 <= res["trials"] <= 50


def test_factor_from_d_reproducible_and_default_rng() -> None:
    n, e, d = 3233, 17, 2753
    res1 = factor_from_d(n, e, d, max_trials=100, rng=random.Random(42))
    res2 = factor_from_d(n, e, d, max_trials=100, rng=random.Random(42))
    assert res1 == res2

    res_default = factor_from_d(n, e, d)
    assert res_default["success"] is True
    assert res_default["factors"] == (53, 61)


def test_factor_from_d_max_trials_one_contract() -> None:
    # Dengan max_trials=1 dan kasus s=2 (peluang sukses per w tepat ~1/2),
    # sebagian percobaan harus gagal dan sebagian berhasil sesuai kontrak return dict.
    n, e, d = 3337, 79, 1019  # p=47, q=71, s=2
    rng = random.Random(2026)
    successes = 0
    failures = 0

    for _ in range(200):
        res = factor_from_d(n, e, d, max_trials=1, rng=rng)
        assert res["trials"] == 1
        if res["success"]:
            successes += 1
            assert res["factors"] == (47, 71)
        else:
            failures += 1
            assert res["factors"] is None

    assert successes > 0
    assert failures > 0


def test_factor_from_d_empirical_success_rate_matches_bound() -> None:
    # Teori (Q11.1): peluang sukses per percobaan w >= 1/2 sehingga E[trials] <= 2.
    # Uji pada kunci 256-bit dengan 300 ulangan dan seed tetap agar tidak flaky.
    kp = generate_rsa_keypair(bits=256, e=65537, rng=random.Random(55))
    rng = random.Random(99)
    runs = 300
    trials_list = []

    for _ in range(runs):
        res = factor_from_d(kp["n"], kp["e"], kp["d"], max_trials=100, rng=rng)
        assert res["success"] is True
        trials_list.append(res["trials"])

    single_try_rate = sum(1 for t in trials_list if t == 1) / runs
    mean_trials = sum(trials_list) / runs
    assert single_try_rate >= 0.40
    assert mean_trials <= 2.5


# ---------------------------------------------------------------------------
# 3. run_las_vegas_experiment (Q11.6)
# ---------------------------------------------------------------------------


def test_run_las_vegas_experiment_csv_schema_and_reproducibility(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "lv_run1.csv"
    out2 = tmp_path / "lv_run2.csv"

    num_keys = 3
    trials_per_key = 10
    key_bits = 128
    seed = 42

    run_las_vegas_experiment(
        num_keys=num_keys,
        trials_per_key=trials_per_key,
        key_bits=key_bits,
        seed=seed,
        out_csv=str(out1),
    )
    run_las_vegas_experiment(
        num_keys=num_keys,
        trials_per_key=trials_per_key,
        key_bits=key_bits,
        seed=seed,
        out_csv=str(out2),
    )

    assert out1.exists()
    assert out2.exists()

    # Reprodusibilitas penuh untuk seed yang sama
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")

    with out1.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == EXPECTED_CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == num_keys * trials_per_key

    key_ids = set()
    run_ids_by_key: dict[int, set[int]] = {}
    for row in rows:
        key_id = int(row["key_id"])
        run_id = int(row["run_id"])
        n_bits = int(row["n_bits"])
        s = int(row["s"])
        trials = int(row["trials"])
        success = int(row["success"])
        row_seed = int(row["seed"])

        key_ids.add(key_id)
        run_ids_by_key.setdefault(key_id, set()).add(run_id)

        assert n_bits == key_bits
        assert s >= 2
        assert trials >= 1
        assert success in (0, 1)
        assert row_seed == seed

    assert key_ids == set(range(num_keys))
    for key_id in range(num_keys):
        assert run_ids_by_key[key_id] == set(range(trials_per_key))
