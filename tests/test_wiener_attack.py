"""Unit tests untuk src/wiener_attack.py (W11.4 & Q11.4 - MA4151 Topik 11).

Jalankan dari root repositori dengan:
    pytest -v tests/test_wiener_attack.py
"""

from __future__ import annotations

import math
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

# Pastikan import `src.*` bekerja baik lewat `python -m pytest` maupun `pytest` langsung.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import generate_prime, generate_rsa_keypair, isqrt, mod_inv
from src.wiener_attack import (
    continued_fraction,
    convergents,
    wiener_attack,
)


# Kunci RSA lemah 512-bit terverifikasi (seimbang q < p < 2q, d 110-bit < n^(1/4)/3)
WEAK_512_KEY = {
    "p": 99636429235669340238330064601327213666586293980662790945244758397396692686271,
    "q": 104618889389031091741697867029934545270541378915302818511401062929801834355683,
    "n": 10423852569324514389893953164631787242835597462462681220744958025329794115057491743309591848748848733312360798885624353795176295288459306092410265744928093,
    "e": 1664324676400491909935753205485987575313150351338235079517934414035716418098808544110839396391463489601555790282452817328202227131561021780201333587079457,
    "d": 709010597518903121931087454161293,
    "k": 113204194459998550709524897272485,
    "phi": 10423852569324514389893953164631787242835597462462681220744958025329794115057287487990967148316868705380729537126687226122280329679002660271083067217886140,
}


def _generate_weak_rsa_key(
    bits: int, d_bits: int, rng: random.Random
) -> dict[str, int]:
    """Bangkitkan kunci RSA seimbang dengan eksponen privat kecil d < n^(1/4)/3."""
    half = bits // 2
    while True:
        p = generate_prime(half, rng=rng, high_bits_set=True)
        q = generate_prime(bits - half, rng=rng, high_bits_set=True)
        if p == q:
            continue
        n = p * q
        if n.bit_length() != bits:
            continue
        phi = (p - 1) * (q - 1)
        bound = isqrt(isqrt(n)) // 3
        for _ in range(50):
            d = rng.getrandbits(d_bits) | 1 | (1 << (d_bits - 1))
            if 3 <= d < bound and math.gcd(d, phi) == 1:
                e = mod_inv(d, phi)
                lo, hi = min(p, q), max(p, q)
                k = (e * d - 1) // phi
                return {
                    "n": n,
                    "e": e,
                    "d": d,
                    "p": lo,
                    "q": hi,
                    "phi": phi,
                    "k": k,
                }


def _assert_valid_wiener_success(
    res: dict,
    n: int,
    e: int,
    expected_factors: tuple[int, int],
    expected_d: int,
    expected_k: int,
    expected_phi: int,
) -> None:
    expected_keys = {"success", "factors", "d", "k", "phi", "convergents_checked"}
    assert set(res.keys()) >= expected_keys
    assert res["success"] is True
    assert res["factors"] == expected_factors
    p, q = res["factors"]
    assert type(p) is int and type(q) is int
    assert p <= q
    assert p * q == n
    assert res["d"] == expected_d
    assert res["k"] == expected_k
    assert res["phi"] == expected_phi
    assert (p - 1) * (q - 1) == expected_phi
    assert (e * res["d"] - 1) == res["k"] * res["phi"]
    assert (e * res["d"]) % res["phi"] == 1
    total_convs = len(convergents(continued_fraction(e, n)))
    assert isinstance(res["convergents_checked"], int)
    assert 1 <= res["convergents_checked"] <= total_convs


# ---------------------------------------------------------------------------
# 1. continued_fraction (aritmetika bulat murni)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num, den, expected",
    [
        (415, 93, [4, 2, 6, 7]),
        (649, 200, [3, 4, 12, 4]),
        (355, 113, [3, 7, 16]),
        (12, 18, [0, 1, 2]),
        (0, 5, [0]),
        (1, 1, [1]),
        (6, 2, [3]),
        (17993, 90581, [0, 5, 29, 4, 1, 3, 2, 4, 3]),
        (
            1764647057,
            14999749979,
            [0, 8, 1, 1, 1764, 5, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 4, 2, 1, 9, 3],
        ),
    ],
)
def test_continued_fraction_reference_and_edge_cases(
    num: int, den: int, expected: list[int]
) -> None:
    cf = continued_fraction(num, den)
    assert cf == expected
    assert all(type(a) is int for a in cf)


def test_continued_fraction_zero_denominator_raises() -> None:
    with pytest.raises((ValueError, ZeroDivisionError)):
        continued_fraction(17, 0)


def test_continued_fraction_large_exact_integers() -> None:
    # Pada modulus 512-bit, pembagian float64 kehilangan presisi (> 53 bit).
    cf = continued_fraction(WEAK_512_KEY["e"], WEAK_512_KEY["n"])
    convs = convergents(cf)
    k_last, d_last = convs[-1]
    assert k_last * WEAK_512_KEY["n"] == d_last * WEAK_512_KEY["e"]
    assert math.gcd(k_last, d_last) == 1


# ---------------------------------------------------------------------------
# 2. convergents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cf, expected",
    [
        ([], []),
        ([3], [(3, 1)]),
        ([0, 1, 2], [(0, 1), (1, 1), (2, 3)]),
        ([3, 4, 12, 4], [(3, 1), (13, 4), (159, 49), (649, 200)]),
        ([4, 2, 6, 7], [(4, 1), (9, 2), (58, 13), (415, 93)]),
        (
            [0, 5, 29, 4, 1, 3, 2, 4, 3],
            [
                (0, 1),
                (1, 5),
                (29, 146),
                (117, 589),
                (146, 735),
                (555, 2794),
                (1256, 6323),
                (5579, 28086),
                (17993, 90581),
            ],
        ),
    ],
)
def test_convergents_reference_values(
    cf: list[int], expected: list[tuple[int, int]]
) -> None:
    convs = convergents(cf)
    assert convs == expected
    assert all(type(k) is int and type(d) is int for k, d in convs)


@pytest.mark.parametrize(
    "num, den",
    [
        (415, 93),
        (17993, 90581),
        (1764647057, 14999749979),
        (WEAK_512_KEY["e"], WEAK_512_KEY["n"]),
    ],
)
def test_convergents_algebraic_identities_and_reconstruct(num: int, den: int) -> None:
    cf = continued_fraction(num, den)
    convs = convergents(cf)
    assert len(convs) == len(cf)

    # Identitas determinan konvergen: k_i * d_(i-1) - k_(i-1) * d_i = (-1)^(i-1)
    for i in range(len(convs)):
        k_i, d_i = convs[i]
        assert d_i > 0
        assert math.gcd(k_i, d_i) == 1
        if i >= 1:
            k_prev, d_prev = convs[i - 1]
            assert k_i * d_prev - k_prev * d_i == (-1) ** (i - 1)

    # Konvergen terakhir merekonstruksi pecahan asli num/den secara eksak
    k_last, d_last = convs[-1]
    assert Fraction(k_last, d_last) == Fraction(num, den)


# ---------------------------------------------------------------------------
# 3. wiener_attack — kunci lemah referensi & skala besar (W11.4 & Q11.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, e, expected_factors, expected_d, expected_k, expected_phi",
    [
        (90581, 17993, (239, 379), 5, 1, 89964),  # contoh buku (Wiener)
        (
            14999749979,
            1764647057,
            (100003, 149993),
            17,
            2,
            14999499984,
        ),  # contoh notebook demo (seimbang, d=17)
        (
            15541796981699906531,
            5171856839749042427,
            (3797265611, 4092891721),
            2963,
            986,
            15541796973809749200,
        ),  # kunci 64-bit seimbang, d/n = 18.75%
        (
            WEAK_512_KEY["n"],
            WEAK_512_KEY["e"],
            (WEAK_512_KEY["p"], WEAK_512_KEY["q"]),
            WEAK_512_KEY["d"],
            WEAK_512_KEY["k"],
            WEAK_512_KEY["phi"],
        ),  # kunci 512-bit (deteksi bug float64)
    ],
)
def test_wiener_attack_reference_weak_keys(
    n: int,
    e: int,
    expected_factors: tuple[int, int],
    expected_d: int,
    expected_k: int,
    expected_phi: int,
) -> None:
    # Verifikasi prasyarat teorema Wiener secara bulat: d < n^(1/4)/3 <=> 81*d^4 < n
    assert 81 * (expected_d ** 4) < n

    res = wiener_attack(n, e)
    _assert_valid_wiener_success(
        res, n, e, expected_factors, expected_d, expected_k, expected_phi
    )


@pytest.mark.parametrize("bits, d_bits", [(128, 24), (256, 56), (512, 110)])
def test_wiener_attack_random_weak_keys(bits: int, d_bits: int) -> None:
    rng = random.Random(700 + bits)
    wk = _generate_weak_rsa_key(bits=bits, d_bits=d_bits, rng=rng)

    res = wiener_attack(wk["n"], wk["e"])
    _assert_valid_wiener_success(
        res,
        wk["n"],
        wk["e"],
        (wk["p"], wk["q"]),
        wk["d"],
        wk["k"],
        wk["phi"],
    )


def test_wiener_attack_finds_non_first_convergent_and_is_deterministic() -> None:
    # Pada kunci (14999749979, 1764647057), k/d = 2/17 berada pada konvergen ke-4
    # (konvergen ke-3 dengan k > 0), bukan kandidat pertama.
    n, e = 14999749979, 1764647057
    res1 = wiener_attack(n, e)
    res2 = wiener_attack(n, e)
    assert res1 == res2
    assert res1["success"] is True
    assert res1["k"] == 2 and res1["d"] == 17
    assert res1["convergents_checked"] >= 3


# ---------------------------------------------------------------------------
# 4. wiener_attack — kunci RSA kuat (wajib gagal bersih)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, e",
    [
        (3233, 17),  # contoh RSA klasik (d = 2753)
        (3337, 79),  # contoh Stinson (d = 1019)
    ],
)
def test_wiener_attack_small_strong_keys_fail(n: int, e: int) -> None:
    res = wiener_attack(n, e)
    total_convs = len(convergents(continued_fraction(e, n)))

    assert set(res.keys()) >= {"success", "factors", "d", "k", "phi", "convergents_checked"}
    assert res["success"] is False
    assert res["factors"] is None
    assert res["d"] is None
    assert res["k"] is None
    assert res["phi"] is None
    assert total_convs - 1 <= res["convergents_checked"] <= total_convs


@pytest.mark.parametrize("bits", [256, 512])
def test_wiener_attack_standard_rsa_e65537_fails(bits: int) -> None:
    kp = generate_rsa_keypair(bits=bits, e=65537, rng=random.Random(800 + bits))
    res = wiener_attack(kp["n"], kp["e"])
    total_convs = len(convergents(continued_fraction(kp["e"], kp["n"])))

    assert res["success"] is False
    assert res["factors"] is None
    assert res["d"] is None
    assert res["k"] is None
    assert res["phi"] is None
    assert total_convs - 1 <= res["convergents_checked"] <= total_convs