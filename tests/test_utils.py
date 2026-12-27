"""Unit tests untuk src/utils.py (MA4151 Kriptografi - Topik 11).

Jalankan dari root repositori dengan:
    pytest -v tests/test_utils.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

# Pastikan import `src.*` bekerja baik lewat `python -m pytest` maupun `pytest` langsung.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (
    egcd,
    gcd,
    generate_prime,
    generate_rsa_keypair,
    is_perfect_square,
    is_probable_prime,
    isqrt,
    mod_exp,
    mod_inv,
)


# ---------------------------------------------------------------------------
# 1. gcd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (48, 18, 6),
        (18, 48, 6),
        (1071, 462, 21),
        (17, 31, 1),
        (0, 0, 0),
        (0, 15, 15),
        (15, 0, 15),
        (12, 12, 12),
        (-48, 18, 6),
        (48, -18, 6),
        (-48, -18, 6),
        (-21, 0, 21),
    ],
)
def test_gcd_reference_and_edge_cases(a: int, b: int, expected: int) -> None:
    result = gcd(a, b)
    assert result == expected
    assert result >= 0


def test_gcd_large_integers_matches_stdlib() -> None:
    rng = random.Random(101)
    for _ in range(50):
        a = rng.getrandbits(512) - (1 << 511)
        b = rng.getrandbits(512) - (1 << 511)
        assert gcd(a, b) == math.gcd(a, b)


# ---------------------------------------------------------------------------
# 2. egcd
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a, b",
    [
        (240, 46),
        (48, 18),
        (17, 31),
        (0, 0),
        (0, 9),
        (9, 0),
        (-240, 46),
        (240, -46),
        (-240, -46),
        (35, 15),
    ],
)
def test_egcd_bezout_identity(a: int, b: int) -> None:
    g, x, y = egcd(a, b)
    assert g == math.gcd(a, b)
    assert g >= 0
    assert a * x + b * y == g


def test_egcd_large_integers() -> None:
    rng = random.Random(202)
    for _ in range(50):
        a = rng.getrandbits(256)
        b = rng.getrandbits(256)
        g, x, y = egcd(a, b)
        assert g == math.gcd(a, b)
        assert a * x + b * y == g


# ---------------------------------------------------------------------------
# 3. mod_inv
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a, m, expected",
    [
        (3, 11, 4),
        (17, 3120, 2753),   # contoh RSA klasik: p=53, q=61, e=17, d=2753
        (79, 3220, 1019),   # contoh RSA: p=47, q=71, e=79, d=1019
        (1, 7, 1),
        (-3, 11, 7),
        (14, 11, 4),
    ],
)
def test_mod_inv_reference_values(a: int, m: int, expected: int) -> None:
    inv = mod_inv(a, m)
    assert inv == expected
    assert 0 <= inv < m
    assert (a * inv) % m == 1


@pytest.mark.parametrize("a, m", [(6, 9), (0, 5), (12, 18), (4, 8), (15, 25)])
def test_mod_inv_non_invertible_raises(a: int, m: int) -> None:
    with pytest.raises(ValueError):
        mod_inv(a, m)


def test_mod_inv_large_values_matches_stdlib() -> None:
    rng = random.Random(303)
    for _ in range(40):
        m = rng.getrandbits(512) | 1
        a = rng.randrange(1, m)
        if math.gcd(a, m) == 1:
            inv = mod_inv(a, m)
            assert inv == pow(a, -1, m)
            assert (a * inv) % m == 1
        else:
            with pytest.raises(ValueError):
                mod_inv(a, m)


# ---------------------------------------------------------------------------
# 4. mod_exp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "base, exp, mod, expected",
    [
        (2, 10, 1000, 24),
        (4, 13, 497, 445),
        (5, 11, 19, 6),
        (5, 117, 19, 1),
        (65, 17, 3233, 2790),    # enkripsi RSA klasik
        (2790, 2753, 3233, 65),  # dekripsi RSA klasik
        (7, 0, 13, 1),
        (0, 0, 13, 1),
        (0, 5, 13, 0),
        (5, 10, 1, 0),
        (5, 0, 1, 0),
        (-2, 3, 5, 2),
        (25, 3, 10, 5),
    ],
)
def test_mod_exp_reference_and_edge_cases(
    base: int, exp: int, mod: int, expected: int
) -> None:
    assert mod_exp(base, exp, mod) == expected


@pytest.mark.parametrize("base, exp, mod", [(2, -1, 5), (2, 3, 0), (2, 3, -7)])
def test_mod_exp_invalid_args_raise(base: int, exp: int, mod: int) -> None:
    with pytest.raises(ValueError):
        mod_exp(base, exp, mod)


def test_mod_exp_large_matches_pow() -> None:
    rng = random.Random(404)
    for bits in (128, 512, 1024):
        base = rng.getrandbits(bits)
        exp = rng.getrandbits(bits)
        mod = rng.getrandbits(bits) | 1
        assert mod_exp(base, exp, mod) == pow(base, exp, mod)


def test_mod_exp_fermat_little_theorem() -> None:
    for p in (17, 97, 65537):
        for a in (2, 3, 5, 12):
            assert mod_exp(a, p - 1, p) == 1


# ---------------------------------------------------------------------------
# 5. isqrt dan is_perfect_square
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, expected",
    [
        (0, 0),
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 2),
        (8, 2),
        (9, 3),
        (15, 3),
        (16, 4),
        (17, 4),
        (99, 9),
        (100, 10),
    ],
)
def test_isqrt_small_values(n: int, expected: int) -> None:
    assert isqrt(n) == expected


def test_isqrt_large_boundaries() -> None:
    rng = random.Random(505)
    for bits in (128, 512, 1024):
        r = rng.getrandbits(bits // 2) | (1 << (bits // 2 - 1))
        sq = r * r
        assert isqrt(sq) == r
        assert isqrt(sq - 1) == r - 1
        assert isqrt(sq + 1) == r
        assert isqrt(sq) == math.isqrt(sq)


def test_isqrt_negative_raises() -> None:
    with pytest.raises(ValueError):
        isqrt(-1)


@pytest.mark.parametrize(
    "n, expected_flag, expected_root",
    [
        (0, True, 0),
        (1, True, 1),
        (2, False, 1),
        (3, False, 1),
        (15, False, 3),
        (49, True, 7),
        (50, False, 7),
    ],
)
def test_is_perfect_square_small(
    n: int, expected_flag: bool, expected_root: int
) -> None:
    flag, root = is_perfect_square(n)
    assert flag is expected_flag
    assert root == expected_root


def test_is_perfect_square_large() -> None:
    r = 10**60 + 1234567
    sq = r * r
    assert is_perfect_square(sq) == (True, r)
    assert is_perfect_square(sq - 1) == (False, r - 1)
    assert is_perfect_square(sq + 1) == (False, r)


# ---------------------------------------------------------------------------
# 6. is_probable_prime
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p", [2, 3, 5, 7, 11, 13, 17, 97, 65537, (1 << 61) - 1, (1 << 89) - 1, (1 << 127) - 1])
def test_is_probable_prime_true(p: int) -> None:
    assert is_probable_prime(p, rounds=40, rng=random.Random(42)) is True


@pytest.mark.parametrize(
    "n",
    [
        -7,
        0,
        1,
        4,
        6,
        9,
        15,
        21,
        25,
        100,
        341,          # pseudoprima Fermat basis 2 (11 * 31)
        561,          # bilangan Carmichael (3 * 11 * 17)
        1105,         # bilangan Carmichael (5 * 13 * 17)
        1729,         # bilangan Carmichael (7 * 13 * 19)
        2047,         # pseudoprima kuat basis 2 (23 * 89)
        2465,         # bilangan Carmichael (5 * 17 * 29)
        2821,         # bilangan Carmichael (7 * 13 * 31)
        6601,         # bilangan Carmichael (7 * 23 * 41)
        3215031751,   # pseudoprima kuat basis {2, 3, 5, 7} (151 * 751 * 28351)
        ((1 << 61) - 1) * ((1 << 89) - 1),
    ],
)
def test_is_probable_prime_false_including_pseudoprimes(n: int) -> None:
    assert is_probable_prime(n, rounds=40, rng=random.Random(42)) is False


def test_is_probable_prime_default_rng_works() -> None:
    assert is_probable_prime(101) is True
    assert is_probable_prime(102) is False


# ---------------------------------------------------------------------------
# 7. generate_prime
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [32, 64, 128, 256])
def test_generate_prime_properties_high_bits(bits: int) -> None:
    rng = random.Random(606 + bits)
    p = generate_prime(bits, rng=rng, mod4_eq_3=False, high_bits_set=True)
    assert p.bit_length() == bits
    assert (p >> (bits - 2)) == 0b11
    assert p % 2 == 1
    assert is_probable_prime(p, rounds=40, rng=random.Random(42)) is True


def test_generate_prime_mod4_eq_3() -> None:
    rng = random.Random(707)
    for _ in range(10):
        p = generate_prime(64, rng=rng, mod4_eq_3=True, high_bits_set=True)
        assert p.bit_length() == 64
        assert p % 4 == 3
        assert is_probable_prime(p, rounds=40, rng=random.Random(42)) is True


def test_generate_prime_balanced_ratio_and_low_flag() -> None:
    rng = random.Random(808)
    p = generate_prime(128, rng=rng, high_bits_set=True)
    q = generate_prime(128, rng=rng, high_bits_set=True)
    lo, hi = min(p, q), max(p, q)
    assert lo != hi
    assert lo < hi < 2 * lo

    r = generate_prime(64, rng=rng, high_bits_set=False)
    assert r.bit_length() == 64
    assert is_probable_prime(r, rounds=40, rng=random.Random(42)) is True


def test_generate_prime_reproducible() -> None:
    p1 = generate_prime(128, rng=random.Random(42))
    p2 = generate_prime(128, rng=random.Random(42))
    p3 = generate_prime(128, rng=random.Random(43))
    assert p1 == p2
    assert p1 != p3


# ---------------------------------------------------------------------------
# 8. generate_rsa_keypair
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [128, 256, 512])
def test_generate_rsa_keypair_invariants_and_roundtrip(bits: int) -> None:
    rng = random.Random(909 + bits)
    kp = generate_rsa_keypair(bits=bits, e=65537, rng=rng, balanced=True)

    assert set(kp.keys()) >= {"n", "e", "d", "p", "q", "phi"}
    n, e, d, p, q, phi = kp["n"], kp["e"], kp["d"], kp["p"], kp["q"], kp["phi"]

    assert p != q
    assert is_probable_prime(p, rounds=40, rng=random.Random(42))
    assert is_probable_prime(q, rounds=40, rng=random.Random(42))
    assert p * q == n
    assert n.bit_length() == bits
    assert phi == (p - 1) * (q - 1)
    assert e == 65537
    assert math.gcd(e, phi) == 1
    assert 0 < d < phi
    assert (e * d) % phi == 1

    # Cek sifat seimbang q < p < 2q (independen terhadap urutan p dan q)
    lo, hi = min(p, q), max(p, q)
    assert lo < hi < 2 * lo

    # Uji round-trip enkripsi/dekripsi RSA
    for m in (2, 42, 123456789, n - 2):
        c = mod_exp(m, e, n)
        assert mod_exp(c, d, n) == m


def test_generate_rsa_keypair_unbalanced_and_custom_e() -> None:
    kp = generate_rsa_keypair(bits=128, e=17, rng=random.Random(1234), balanced=False)
    n, e, d, p, q, phi = kp["n"], kp["e"], kp["d"], kp["p"], kp["q"], kp["phi"]
    assert p != q
    assert p * q == n
    assert phi == (p - 1) * (q - 1)
    assert e == 17
    assert (e * d) % phi == 1
    m = 314159
    assert mod_exp(mod_exp(m, e, n), d, n) == m


def test_generate_rsa_keypair_reproducible_and_default_rng() -> None:
    kp1 = generate_rsa_keypair(bits=256, rng=random.Random(42))
    kp2 = generate_rsa_keypair(bits=256, rng=random.Random(42))
    assert kp1 == kp2

    kp_default = generate_rsa_keypair(bits=128)
    assert kp_default["p"] * kp_default["q"] == kp_default["n"]
