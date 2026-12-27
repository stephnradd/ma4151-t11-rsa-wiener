import csv
import os
import random
from typing import Callable

from src.utils import egcd, gcd, generate_prime, mod_exp


def generate_rabin_keypair(
    bits: int,
    rng: random.Random | None = None,
) -> dict[str, int]:
    """Bangkitkan n = p*q dengan p != q dan p ≡ q ≡ 3 (mod 4).
    Return {'n', 'p', 'q'}.
    """
    if bits < 16:
        raise ValueError("bits minimal 16")
    rng = rng if rng is not None else random.Random()
    p_bits = bits // 2
    q_bits = bits - p_bits
    while True:
        p = generate_prime(p_bits, rng=rng, mod4_eq_3=True, high_bits_set=True)
        q = generate_prime(q_bits, rng=rng, mod4_eq_3=True, high_bits_set=True)
        if p == q:
            continue
        n = p * q
        if n.bit_length() == bits:
            return {"n": n, "p": p, "q": q}


def rabin_encrypt(m: int, n: int) -> int:
    """Enkripsi Rabin c = m^2 mod n."""
    return mod_exp(m, 2, n)


def rabin_decrypt_all_roots(c: int, p: int, q: int) -> list[int]:
    """Kembalikan 4 akar kuadrat c mod n via r_p = c^((p+1)/4) mod p,
    r_q = c^((q+1)/4) mod q, dan rekombinasi CRT (dari egcd(p, q)).
    """
    n = p * q
    r_p = mod_exp(c, (p + 1) // 4, p)
    r_q = mod_exp(c, (q + 1) // 4, q)
    _, yp, yq = egcd(p, q)
    x1 = (yp * p * r_q + yq * q * r_p) % n
    x2 = (n - x1) % n
    x3 = (yp * p * r_q - yq * q * r_p) % n
    x4 = (n - x3) % n
    return sorted({x1, x2, x3, x4})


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
    def oracle(c: int) -> int:
        roots = rabin_decrypt_all_roots(c, p, q)
        return rng.choice(roots)

    return oracle


def factor_with_sqrt_oracle(
    n: int,
    oracle: Callable[[int], int],
    max_trials: int = 100,
    rng: random.Random | None = None,
) -> dict:
    """W11.3: Penyerang hanya menerima n dan oracle.
    Return {'success': bool, 'factors': tuple[int, int] | None, 'trials': int, 'oracle_queries': int}.
    """
    rng = rng if rng is not None else random.Random()
    oracle_queries = 0
    for trial in range(1, max_trials + 1):
        x = rng.randrange(2, n - 1)
        g = gcd(x, n)
        if 1 < g < n:
            p, q = (g, n // g) if g < n // g else (n // g, g)
            return {
                "success": True,
                "factors": (p, q),
                "trials": trial,
                "oracle_queries": oracle_queries,
            }
        c = mod_exp(x, 2, n)
        y = oracle(c)
        oracle_queries += 1
        if y % n != x % n and (y + x) % n != 0:
            g = gcd((x - y) % n, n)
            if 1 < g < n:
                p, q = (g, n // g) if g < n // g else (n // g, g)
                return {
                    "success": True,
                    "factors": (p, q),
                    "trials": trial,
                    "oracle_queries": oracle_queries,
                }
    return {
        "success": False,
        "factors": None,
        "trials": max_trials,
        "oracle_queries": oracle_queries,
    }


def run_rabin_experiment(
    num_trials: int = 1000,
    key_bits: int = 512,
    seed: int = 42,
    out_csv: str = "data/rabin_oracle_trials.csv",
    num_keys: int | None = None,
    trials_per_key: int | None = None,
) -> None:
    """Uji empiris peluang sukses per percobaan tunggal vs teori 1/2."""
    rng = random.Random(seed)
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = ["trial_id", "n_bits", "single_try_success", "trials_to_factor", "seed"]
    if num_keys is not None and trials_per_key is not None:
        key_plan = [(num_keys, trials_per_key)]
    else:
        key_plan = [(1, num_trials)]
    n_keys, per_key = key_plan[0]
    trial_id = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for _ in range(n_keys):
            kp = generate_rabin_keypair(key_bits, rng=rng)
            oracle = make_sqrt_oracle(kp["p"], kp["q"], rng=rng)
            for _ in range(per_key):
                res = factor_with_sqrt_oracle(kp["n"], oracle, max_trials=100, rng=rng)
                single_ok = int(res["success"] and res["trials"] == 1)
                writer.writerow({
                    "trial_id": trial_id,
                    "n_bits": key_bits,
                    "single_try_success": single_ok,
                    "trials_to_factor": res["trials"],
                    "seed": seed,
                })
                trial_id += 1


run_rabin_oracle_experiment = run_rabin_experiment