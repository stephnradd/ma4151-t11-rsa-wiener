import random
from typing import Callable

def generate_rabin_keypair(
    bits: int,
    rng: random.Random | None = None,
) -> dict[str, int]:
    """Bangkitkan n = p*q dengan p != q dan p ≡ q ≡ 3 (mod 4).
    Return {'n', 'p', 'q'}.
    """

def rabin_encrypt(m: int, n: int) -> int:
    """Enkripsi Rabin c = m^2 mod n."""

def rabin_decrypt_all_roots(c: int, p: int, q: int) -> list[int]:
    """Kembalikan 4 akar kuadrat c mod n via r_p = c^((p+1)/4) mod p,
    r_q = c^((q+1)/4) mod q, dan rekombinasi CRT (dari egcd(p, q)).
    """

def make_sqrt_oracle(
    p: int,
    q: int,
    rng: random.Random,
) -> Callable[[int], int]:
    """Mengembalikan closure black-box oracle(c) -> satu akar kuadrat mod n.
    Menyembunyikan (p, q) dan memilih 1 dari 4 akar secara acak seragam
    (independen dari input x pembentuk c = x^2 mod n) agar peluang sukses
    penyerang tepat 1/2 per percobaan.
    """

def factor_with_sqrt_oracle(
    n: int,
    oracle: Callable[[int], int],
    max_trials: int = 100,
    rng: random.Random | None = None,
) -> dict:
    """W11.3: Penyerang hanya menerima n dan oracle.
    Return {'success': bool, 'factors': tuple[int, int] | None, 'trials': int, 'oracle_queries': int}.
    """

def run_rabin_oracle_experiment(
    num_trials: int = 1000,
    key_bits: int = 512,
    seed: int = 42,
    out_csv: str = "data/rabin_oracle_trials.csv",
) -> None:
    """Uji empiris peluang sukses per percobaan tunggal vs teori 1/2."""