import csv
import os
import random
import time

from src.utils import gcd, generate_prime, mod_inv
from src.wiener_attack import wiener_attack


def generate_weak_d_rsa_key(
    n_bits: int,
    d_ratio: float,
    rng: random.Random,
    enforce_balanced: bool = True,
) -> dict[str, int | float]:
    """W11.5: Bangkitkan kunci RSA dengan panjang bit d ≈ d_ratio * n_bits,
    gcd(d, phi) == 1, dan e = d^(-1) mod phi(n) < n.
    Jika enforce_balanced=True, pastikan q < p < 2*q.
    Return {'n', 'e', 'd', 'p', 'q', 'phi', 'd_ratio_actual'}.
    """
    if enforce_balanced:
        p_bits = n_bits // 2
        q_bits = n_bits - p_bits
        high_flag = True
    else:
        shift = max(4, n_bits // 8)
        p_bits = n_bits // 2 + shift
        q_bits = n_bits - p_bits
        high_flag = False
    d_bits = max(3, round(d_ratio * n_bits))
    while True:
        p = generate_prime(p_bits, rng=rng, high_bits_set=high_flag)
        q = generate_prime(q_bits, rng=rng, high_bits_set=high_flag)
        if p == q:
            continue
        if q > p:
            p, q = q, p
        if enforce_balanced and not (q < p < 2 * q):
            continue
        n = p * q
        if n.bit_length() != n_bits:
            continue
        phi = (p - 1) * (q - 1)
        for _ in range(50):
            d = rng.getrandbits(d_bits) | 1 | (1 << (d_bits - 1))
            if 1 < d < phi and gcd(d, phi) == 1:
                e = mod_inv(d, phi)
                if 1 < e < n:
                    return {
                        "n": n,
                        "e": e,
                        "d": d,
                        "p": p,
                        "q": q,
                        "phi": phi,
                        "d_ratio_actual": d.bit_length() / n.bit_length(),
                    }


def run_wiener_sweep(
    n_bits_list: list[int] | None = None,
    d_ratios: list[float] | None = None,
    trials_per_point: int = 30,
    seed: int = 42,
    out_csv: str = "data/wiener_sweep.csv",
    bit_ratios: list[float] | None = None,
    keys_per_ratio: int | None = None,
    key_bits: int | list[int] | None = None,
) -> None:
    """Jalankan wiener_attack pada tiap titik (n_bits, d_ratio) dan simpan hasil ke CSV."""
    if key_bits is not None:
        bits_list = [key_bits] if isinstance(key_bits, int) else list(key_bits)
    elif n_bits_list is not None:
        bits_list = list(n_bits_list)
    else:
        bits_list = [512, 1024]
    ratios = bit_ratios if bit_ratios is not None else d_ratios
    if ratios is None:
        ratios = [round(0.15 + 0.01 * i, 2) for i in range(21)]
    per_point = keys_per_ratio if keys_per_ratio is not None else trials_per_point
    rng = random.Random(seed)
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = [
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
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for n_bits in bits_list:
            for d_ratio in ratios:
                for _ in range(per_point):
                    kp = generate_weak_d_rsa_key(n_bits, d_ratio, rng=rng, enforce_balanced=True)
                    t0 = time.perf_counter()
                    res = wiener_attack(kp["n"], kp["e"])
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    below_bound = int(81 * (kp["d"] ** 4) < kp["n"])
                    writer.writerow({
                        "n_bits": n_bits,
                        "d_ratio_target": d_ratio,
                        "n_bit_len": kp["n"].bit_length(),
                        "d_bit_len": kp["d"].bit_length(),
                        "d_ratio_actual": round(kp["d_ratio_actual"], 6),
                        "below_theoretical_bound": below_bound,
                        "success": int(res["success"]),
                        "convergents_checked": res["convergents_checked"],
                        "elapsed_ms": round(elapsed_ms, 4),
                        "seed": seed,
                    })