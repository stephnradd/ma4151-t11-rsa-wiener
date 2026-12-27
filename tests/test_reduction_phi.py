"""Unit tests untuk src/reduction_phi.py (W11.2 & Q11.2 - MA4151 Topik 11).

Jalankan dari root repositori dengan:
    pytest -v tests/test_reduction_phi.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

# Pastikan import `src.*` bekerja baik lewat `python -m pytest` maupun `pytest` langsung.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reduction_phi import factor_from_phi
from src.utils import generate_rsa_keypair


def _continued_fraction_convergents(num: int, den: int) -> list[tuple[int, int]]:
    """Hitung seluruh konvergen k/d pecahan lanjutan num/den dengan aritmetika bulat."""
    p_prev, p_curr = 0, 1
    q_prev, q_curr = 1, 0
    convergents: list[tuple[int, int]] = []

    while den:
        a, r = divmod(num, den)
        num, den = den, r
        p_prev, p_curr = p_curr, a * p_curr + p_prev
        q_prev, q_curr = q_curr, a * q_curr + q_prev
        convergents.append((p_curr, q_curr))

    return convergents


def _assert_valid_factor_pair(
    res: tuple[int, int] | None,
    n: int,
    phi: int,
    expected: tuple[int, int],
) -> None:
    assert isinstance(res, tuple)
    assert len(res) == 2
    p, q = res
    assert type(p) is int
    assert type(q) is int
    assert p <= q
    assert 1 < p < n
    assert 1 < q < n
    assert p * q == n
    assert (p - 1) * (q - 1) == phi
    assert p + q == n - phi + 1
    assert res == expected


# ---------------------------------------------------------------------------
# 1. Kasus referensi & kontrak keluaran (W11.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, phi, expected",
    [
        (15, 8, (3, 5)),                                     # kunci kecil: p=3, q=5
        (253, 220, (11, 23)),                                # kunci kecil: p=11, q=23
        (3233, 3120, (53, 61)),                              # contoh RSA klasik
        (3337, 3220, (47, 71)),                              # contoh Stinson
        (10403, 10200, (101, 103)),                          # prima kembar (diskriminan D=4)
        (90581, 89964, (239, 379)),                          # contoh kunci lemah Wiener (buku)
        (14999749979, 14999499984, (100003, 149993)),        # kunci lemah Wiener seimbang
        (1000036000099, 1000034000064, (1000003, 1000033)),  # prima berdekatan (D=900)
    ],
)
def test_factor_from_phi_reference_keys(
    n: int, phi: int, expected: tuple[int, int]
) -> None:
    res = factor_from_phi(n, phi)
    _assert_valid_factor_pair(res, n, phi, expected)


def test_factor_from_phi_is_deterministic() -> None:
    res1 = factor_from_phi(3233, 3120)
    res2 = factor_from_phi(3233, 3120)
    assert res1 == res2 == (53, 61)


# ---------------------------------------------------------------------------
# 2. Kunci RSA acak & presisi integer besar (deteksi bug float / math.sqrt)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [128, 256, 512])
@pytest.mark.parametrize("balanced", [True, False])
def test_factor_from_phi_random_rsa_keys(bits: int, balanced: bool) -> None:
    kp = generate_rsa_keypair(
        bits=bits,
        e=65537,
        rng=random.Random(200 + bits + int(balanced)),
        balanced=balanced,
    )
    expected = (min(kp["p"], kp["q"]), max(kp["p"], kp["q"]))
    res = factor_from_phi(kp["n"], kp["phi"])
    _assert_valid_factor_pair(res, kp["n"], kp["phi"], expected)


@pytest.mark.parametrize(
    "p, q",
    [
        ((1 << 521) - 1, (1 << 607) - 1),   # n = 1128-bit, D > 2^1200 (overflow float64)
        ((1 << 521) - 1, (1 << 1279) - 1),  # n = 1800-bit, D > 2^2500 (tak seimbang)
    ],
)
def test_factor_from_phi_large_exact_integer_arithmetic(p: int, q: int) -> None:
    n = p * q
    phi = (p - 1) * (q - 1)
    expected = (min(p, q), max(p, q))
    res = factor_from_phi(n, phi)
    _assert_valid_factor_pair(res, n, phi, expected)


# ---------------------------------------------------------------------------
# 3. Nilai phi tidak valid & kasus batas (wajib kembalikan None, tanpa crash)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_phi",
    [
        3100,   # D > 0, bukan kuadrat sempurna (D=5024)
        3118,   # phi asli - 2: D > 0, bukan kuadrat sempurna
        3119,   # phi asli - 1: D > 0, bukan kuadrat sempurna
        3121,   # phi asli + 1: D < 0
        3122,   # phi asli + 2: D < 0
        3150,   # D < 0
        3232,   # phi = n - 1: D < 0
        3233,   # phi = n: D < 0
        4000,   # phi > n: D > 0 bukan kuadrat sempurna
        6468,   # phi = 2n + 2: D = (n - 1)^2 sempurna, tapi akar negatif (-3233, -1)
        0,      # phi = 0: D = (n - 1)^2 sempurna, tapi akar trivial (1, 3233)
        -10,    # phi negatif
    ],
)
def test_factor_from_phi_invalid_phi_returns_none(bad_phi: int) -> None:
    assert factor_from_phi(3233, bad_phi) is None


@pytest.mark.parametrize(
    "n, phi",
    [
        (97, 96),         # bilangan prima
        (65537, 65536),   # bilangan prima
        (49, 42),         # kuadrat prima (7^2), totien sejati
        (121, 110),       # kuadrat prima (11^2), totien sejati
        (30, 8),          # komposit 3 prima (2*3*5), totien sejati
        (105, 48),        # komposit 3 prima (3*5*7), totien sejati
        (1, 1),           # n degenerat
        (1, 0),           # n degenerat
        (0, 0),           # n degenerat
        (-15, 8),         # n negatif
    ],
)
def test_factor_from_phi_non_semiprime_and_degenerate_inputs(
    n: int, phi: int
) -> None:
    assert factor_from_phi(n, phi) is None


# ---------------------------------------------------------------------------
# 4. Keunikan solusi pada sekitar phi(n) sejati (Q11.2)
# ---------------------------------------------------------------------------


def test_factor_from_phi_no_false_positives_around_true_phi() -> None:
    # Untuk semiprima n = p*q, satu-satunya pasangan faktor nontrivial adalah {p, q},
    # sehingga tidak boleh ada nilai phi != phi(n) yang mengembalikan faktor valid.
    n, true_phi = 3233, 3120
    for delta in range(-100, 101):
        res = factor_from_phi(n, true_phi + delta)
        if delta == 0:
            assert res == (53, 61)
        else:
            assert res is None, f"False positive pada delta={delta}: {res}"


# ---------------------------------------------------------------------------
# 5. Simulasi penyaringan kandidat serangan Wiener (integrasi wiener_attack.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, e, expected_factors, expected_d",
    [
        (90581, 17993, (239, 379), 5),
        (14999749979, 1764647057, (100003, 149993), 17),
    ],
)
def test_factor_from_phi_filters_wiener_convergents(
    n: int,
    e: int,
    expected_factors: tuple[int, int],
    expected_d: int,
) -> None:
    matches: list[tuple[int, tuple[int, int]]] = []
    for k, d in _continued_fraction_convergents(e, n):
        if k == 0 or (e * d - 1) % k != 0:
            continue
        phi_candidate = (e * d - 1) // k
        res = factor_from_phi(n, phi_candidate)
        if res is not None:
            matches.append((d, res))

    assert matches == [(expected_d, expected_factors)]