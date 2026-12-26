import random

def gcd(a: int, b: int) -> int:
    """Algoritma Euclid iteratif; mengembalikan nilai >= 0."""

def egcd(a: int, b: int) -> tuple[int, int, int]:
    """Algoritma Euclid diperluas; mengembalikan (g, x, y) dengan a*x + b*y == g."""

def mod_inv(a: int, m: int) -> int:
    """Invers modular a^(-1) mod m; raise ValueError jika gcd(a, m) != 1."""

def mod_exp(base: int, exp: int, mod: int) -> int:
    """Eksponensiasi modular square-and-multiply (tanpa pow 3-argumen).
    Tangani mod == 1 dan exp == 0; raise ValueError jika exp < 0 atau mod <= 0.
    """

def isqrt(n: int) -> int:
    """Akar kuadrat bulat floor(sqrt(n)) via metode Newton/binary search."""

def is_perfect_square(n: int) -> tuple[bool, int]:
    """Mengembalikan (True, r) jika r*r == n, selain itu (False, isqrt(n))."""

def is_probable_prime(
    n: int,
    rounds: int = 40,
    rng: random.Random | None = None,
) -> bool:
    """Uji primalitas Miller-Rabin dari nol untuk pembangkitan prima uji."""

def generate_prime(
    bits: int,
    rng: random.Random,
    mod4_eq_3: bool = False,
    high_bits_set: bool = True,
) -> int:
    """Membangkitkan bilangan prima acak berukuran `bits` bit.
    Jika high_bits_set=True, dua bit teratas bernilai 1 (menjamin q < p < 2q
    untuk dua prima berukuran bit sama). Jika mod4_eq_3=True, p ≡ 3 (mod 4).
    """

def generate_rsa_keypair(
    bits: int,
    e: int = 65537,
    rng: random.Random | None = None,
    balanced: bool = True,
) -> dict[str, int]:
    """Mengembalikan dict: {'n', 'e', 'd', 'p', 'q', 'phi'} dengan p < q (atau q < p < 2q bila balanced=True)"""