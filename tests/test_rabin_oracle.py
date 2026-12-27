"""Unit tests untuk src/rabin_oracle.py (W11.3 & Q11.3 - MA4151 Topik 11).

Catatan penyesuaian kontrak (sebelum menjalankan pytest):
    1. Nama fungsi eksperimen mengikuti kontrak scripts/run_all.py dan
       colab_demo_topik11.ipynb:
           run_rabin_experiment(num_keys, trials_per_key, key_bits, seed, out_csv)
       Bila implementasi di src/rabin_oracle.py masih memakai nama
       `run_rabin_oracle_experiment`, sesuaikan import pada file ini.
    2. Skema kolom CSV `data/rabin_oracle_trials.csv` diuji terhadap:
           ["trial_id", "n_bits", "single_try_success", "trials_to_factor", "seed"]
       Bila implementasi final diselaraskan ke kolom lain (mis. `trials` / `success`
       yang juga didukung Sel 1B colab_demo_topik11.ipynb), sesuaikan
       konstanta EXPECTED_CSV_COLUMNS beserta validasi barisnya.

Jalankan dari root repositori dengan:
    pytest -v tests/test_rabin_oracle.py
"""

from __future__ import annotations

import csv
import math
import random
import sys
from pathlib import Path
from typing import Callable

import pytest

# Pastikan import `src.*` bekerja baik lewat `python -m pytest` maupun `pytest` langsung.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rabin_oracle import (
    factor_with_sqrt_oracle,
    generate_rabin_keypair,
    make_sqrt_oracle,
    rabin_decrypt_all_roots,
    rabin_encrypt,
    run_rabin_experiment,
)
from src.utils import is_probable_prime


EXPECTED_CSV_COLUMNS = [
    "trial_id",
    "n_bits",
    "single_try_success",
    "trials_to_factor",
    "seed",
]


def _wrap_counting_oracle(
    oracle: Callable[[int], int],
) -> tuple[Callable[[int], int], dict[str, int]]:
    """Pembungkus spy untuk memastikan jumlah kueri oracle akurat."""
    stats = {"count": 0}

    def wrapped(c: int) -> int:
        stats["count"] += 1
        return oracle(c)

    return wrapped, stats


# ---------------------------------------------------------------------------
# 1. generate_rabin_keypair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [64, 128, 256])
def test_generate_rabin_keypair_properties(bits: int) -> None:
    rng = random.Random(300 + bits)
    kp = generate_rabin_keypair(bits, rng)

    assert set(kp.keys()) >= {"n", "p", "q"}
    n, p, q = kp["n"], kp["p"], kp["q"]

    assert p != q
    assert p % 4 == 3
    assert q % 4 == 3
    assert is_probable_prime(p, rounds=40, rng=random.Random(42)) is True
    assert is_probable_prime(q, rounds=40, rng=random.Random(42)) is True
    assert p * q == n
    assert n.bit_length() == bits


def test_generate_rabin_keypair_reproducible() -> None:
    kp1 = generate_rabin_keypair(128, random.Random(42))
    kp2 = generate_rabin_keypair(128, random.Random(42))
    kp3 = generate_rabin_keypair(128, random.Random(43))
    assert kp1 == kp2
    assert kp1 != kp3


# ---------------------------------------------------------------------------
# 2. rabin_encrypt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m, n, expected",
    [
        (2, 77, 4),
        (15, 77, 71),
        (25, 437, 188),
        (42, 3337, 1764),
        (100, 3337, 3326),
        (123, 11021, 4108),
        (0, 77, 0),
        (1, 77, 1),
        (79, 77, 4),  # m >= n: 79 ≡ 2 (mod 77)
    ],
)
def test_rabin_encrypt_reference_and_edge_cases(m: int, n: int, expected: int) -> None:
    c = rabin_encrypt(m, n)
    assert type(c) is int
    assert c == expected
    assert 0 <= c < n


# ---------------------------------------------------------------------------
# 3. rabin_decrypt_all_roots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "p, q, m, expected_roots",
    [
        (7, 11, 2, {2, 9, 68, 75}),
        (7, 11, 15, {15, 29, 48, 62}),
        (19, 23, 25, {25, 44, 393, 412}),
        (47, 71, 42, {42, 1462, 1875, 3295}),
        (47, 71, 100, {100, 1604, 1733, 3237}),
        (103, 107, 123, {123, 947, 10074, 10898}),
    ],
)
def test_rabin_decrypt_all_roots_reference_vectors(
    p: int, q: int, m: int, expected_roots: set[int]
) -> None:
    n = p * q
    c = rabin_encrypt(m, n)
    roots = rabin_decrypt_all_roots(c, p, q)

    assert len(roots) == 4
    assert len(set(roots)) == 4
    assert all(type(r) is int and 0 <= r < n for r in roots)
    assert all(pow(r, 2, n) == c for r in roots)
    assert m in roots
    assert set(roots) == expected_roots


@pytest.mark.parametrize("bits", [128, 256])
def test_rabin_decrypt_all_roots_random_key_roundtrip(bits: int) -> None:
    rng = random.Random(400 + bits)
    kp = generate_rabin_keypair(bits, rng)
    n, p, q = kp["n"], kp["p"], kp["q"]

    for _ in range(5):
        m = rng.randrange(2, n - 1)
        while math.gcd(m, n) != 1:
            m = rng.randrange(2, n - 1)
        c = rabin_encrypt(m, n)
        roots = rabin_decrypt_all_roots(c, p, q)

        assert len(roots) == 4
        assert len(set(roots)) == 4
        assert all(0 <= r < n and pow(r, 2, n) == c for r in roots)
        assert m in roots
        assert (n - m) in roots

        # Dua akar nontrivial harus membocorkan faktor p atau q
        nontrivial = [r for r in roots if r != m and r != n - m]
        assert len(nontrivial) == 2
        for r in nontrivial:
            g = math.gcd(r - m, n)
            assert g in (p, q)


# ---------------------------------------------------------------------------
# 4. make_sqrt_oracle
# ---------------------------------------------------------------------------


def test_make_sqrt_oracle_returns_valid_root_and_is_reproducible() -> None:
    p, q = 47, 71
    n = p * q
    m = 42
    c = rabin_encrypt(m, n)
    expected_roots = set(rabin_decrypt_all_roots(c, p, q))

    oracle1 = make_sqrt_oracle(p, q, random.Random(42))
    oracle2 = make_sqrt_oracle(p, q, random.Random(42))

    seq1 = [oracle1(c) for _ in range(40)]
    seq2 = [oracle2(c) for _ in range(40)]

    assert seq1 == seq2
    assert all(type(r) is int and 0 <= r < n and r in expected_roots for r in seq1)
    assert all(pow(r, 2, n) == c for r in seq1)
    # Pastikan oracle memakai RNG untuk memilih akar (bukan selalu mengembalikan 1 akar tetap)
    assert len(set(seq1)) >= 2


# ---------------------------------------------------------------------------
# 5. factor_with_sqrt_oracle (W11.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "p, q",
    [
        (7, 11),
        (19, 23),
        (47, 71),
        (103, 107),
    ],
)
def test_factor_with_sqrt_oracle_reference_keys(p: int, q: int) -> None:
    n = p * q
    oracle_raw = make_sqrt_oracle(p, q, random.Random(123))
    oracle, calls = _wrap_counting_oracle(oracle_raw)

    res = factor_with_sqrt_oracle(n, oracle, max_trials=100, rng=random.Random(42))

    assert set(res.keys()) >= {"success", "factors", "trials", "oracle_queries"}
    assert res["success"] is True
    assert res["factors"] == (min(p, q), max(p, q))
    assert 1 <= res["trials"] <= 100
    assert res["oracle_queries"] == calls["count"]
    assert 0 <= res["oracle_queries"] <= res["trials"]


@pytest.mark.parametrize("bits", [128, 256, 512])
def test_factor_with_sqrt_oracle_random_keys(bits: int) -> None:
    kp = generate_rabin_keypair(bits, random.Random(500 + bits))
    n, p, q = kp["n"], kp["p"], kp["q"]
    expected = (min(p, q), max(p, q))

    oracle_raw = make_sqrt_oracle(p, q, random.Random(600 + bits))
    oracle, calls = _wrap_counting_oracle(oracle_raw)

    res = factor_with_sqrt_oracle(n, oracle, max_trials=100, rng=random.Random(42))

    assert res["success"] is True
    assert res["factors"] is not None
    p_found, q_found = res["factors"]
    assert p_found <= q_found
    assert (p_found, q_found) == expected
    assert p_found * q_found == n
    assert 1 < p_found < n
    assert 1 <= res["trials"] <= 100
    assert 1 <= res["oracle_queries"] <= res["trials"]
    assert res["oracle_queries"] == calls["count"]


def test_factor_with_sqrt_oracle_works_with_deterministic_oracle() -> None:
    # Oracle black-box deterministik yang selalu mengembalikan akar terkecil.
    # Karena penyerang memilih x acak secara independen, peluang sukses tetap 1/2.
    kp = generate_rabin_keypair(256, random.Random(777))
    n, p, q = kp["n"], kp["p"], kp["q"]
    expected = (min(p, q), max(p, q))

    def deterministic_oracle(c: int) -> int:
        return min(rabin_decrypt_all_roots(c, p, q))

    rng = random.Random(888)
    runs = 100
    single_try_hits = 0

    for _ in range(runs):
        res = factor_with_sqrt_oracle(n, deterministic_oracle, max_trials=100, rng=rng)
        assert res["success"] is True
        assert res["factors"] == expected
        if res["trials"] == 1:
            single_try_hits += 1

    assert single_try_hits / runs >= 0.35


def test_factor_with_sqrt_oracle_small_n_non_coprime_branch() -> None:
    # Pada n = 77 (7 * 11), peluang gcd(x, 77) > 1 cukup tinggi (~21%).
    # Jalankan 30 kali dengan seed tetap untuk memastikan cabang non-koprima aman.
    p, q = 7, 11
    n = p * q
    oracle = make_sqrt_oracle(p, q, random.Random(17))
    rng = random.Random(7)

    for _ in range(30):
        res = factor_with_sqrt_oracle(n, oracle, max_trials=50, rng=rng)
        assert res["success"] is True
        assert res["factors"] == (p, q)
        assert 1 <= res["trials"] <= 50


def test_factor_with_sqrt_oracle_reproducible_and_default_rng() -> None:
    p, q = 47, 71
    n = p * q

    oracle1 = make_sqrt_oracle(p, q, random.Random(99))
    oracle2 = make_sqrt_oracle(p, q, random.Random(99))
    res1 = factor_with_sqrt_oracle(n, oracle1, max_trials=100, rng=random.Random(42))
    res2 = factor_with_sqrt_oracle(n, oracle2, max_trials=100, rng=random.Random(42))
    assert res1 == res2

    oracle_default = make_sqrt_oracle(p, q, random.Random(101))
    res_default = factor_with_sqrt_oracle(n, oracle_default)
    assert res_default["success"] is True
    assert res_default["factors"] == (p, q)


def test_factor_with_sqrt_oracle_max_trials_one_contract() -> None:
    kp = generate_rabin_keypair(256, random.Random(909))
    n, p, q = kp["n"], kp["p"], kp["q"]
    expected = (min(p, q), max(p, q))
    oracle = make_sqrt_oracle(p, q, random.Random(2026))
    rng = random.Random(2027)

    successes = 0
    failures = 0
    for _ in range(200):
        res = factor_with_sqrt_oracle(n, oracle, max_trials=1, rng=rng)
        assert res["trials"] == 1
        assert res["oracle_queries"] == 1
        if res["success"]:
            successes += 1
            assert res["factors"] == expected
        else:
            failures += 1
            assert res["factors"] is None

    assert successes > 0
    assert failures > 0


def test_factor_with_sqrt_oracle_empirical_success_rate_matches_bound() -> None:
    # Teori (W11.3 / Q11.3): peluang sukses per kueri oracle = 1/2, E[trials] = 2.0.
    kp = generate_rabin_keypair(256, random.Random(55))
    n, p, q = kp["n"], kp["p"], kp["q"]
    oracle = make_sqrt_oracle(p, q, random.Random(111))
    rng = random.Random(222)

    runs = 400
    trials_list = []
    for _ in range(runs):
        res = factor_with_sqrt_oracle(n, oracle, max_trials=100, rng=rng)
        assert res["success"] is True
        trials_list.append(res["trials"])

    single_try_rate = sum(1 for t in trials_list if t == 1) / runs
    mean_trials = sum(trials_list) / runs
    assert 0.40 <= single_try_rate <= 0.60
    assert 1.6 <= mean_trials <= 2.4


# ---------------------------------------------------------------------------
# 6. run_rabin_experiment (kontrak run_all.py & data/rabin_oracle_trials.csv)
# ---------------------------------------------------------------------------


def test_run_rabin_experiment_csv_schema_and_reproducibility(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "rabin_run1.csv"
    out2 = tmp_path / "rabin_run2.csv"

    num_keys = 3
    trials_per_key = 10
    key_bits = 128
    seed = 42

    run_rabin_experiment(
        num_keys=num_keys,
        trials_per_key=trials_per_key,
        key_bits=key_bits,
        seed=seed,
        out_csv=str(out1),
    )
    run_rabin_experiment(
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

    trial_ids = set()
    for row in rows:
        trial_id = int(row["trial_id"])
        n_bits = int(row["n_bits"])
        single_try_success = int(row["single_try_success"])
        trials_to_factor = int(row["trials_to_factor"])
        row_seed = int(row["seed"])

        trial_ids.add(trial_id)
        assert n_bits == key_bits
        assert single_try_success in (0, 1)
        assert trials_to_factor >= 1
        if single_try_success == 1:
            assert trials_to_factor == 1
        else:
            assert trials_to_factor >= 2
        assert row_seed == seed

    assert trial_ids == set(range(num_keys * trials_per_key))