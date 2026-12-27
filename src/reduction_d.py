import csv
import os
import random

from src.utils import gcd, generate_rsa_keypair, mod_exp


def decompose_ed_minus_1(e: int, d: int) -> tuple[int, int]:
    m = e * d - 1
    if m <= 0 or m % 2 != 0:
        raise ValueError("e * d - 1 harus berupa bilangan genap positif")
    s = 0
    r = m
    while (r & 1) == 0:
        r >>= 1
        s += 1
    return (s, r)


def factor_from_d(
    n: int,
    e: int,
    d: int,
    max_trials: int = 100,
    rng: random.Random | None = None,
) -> dict:
    s, r = decompose_ed_minus_1(e, d)
    rng = rng if rng is not None else random.Random()
    for trial in range(1, max_trials + 1):
        w = rng.randrange(2, n - 1)
        g = gcd(w, n)
        if 1 < g < n:
            p, q = (g, n // g) if g < n // g else (n // g, g)
            return {"success": True, "factors": (p, q), "trials": trial, "s": s, "r": r}
        x = mod_exp(w, r, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s):
            y = mod_exp(x, 2, n)
            if y == 1:
                g = gcd(x - 1, n)
                if 1 < g < n:
                    p, q = (g, n // g) if g < n // g else (n // g, g)
                    return {"success": True, "factors": (p, q), "trials": trial, "s": s, "r": r}
                break
            if y == n - 1:
                break
            x = y
    return {"success": False, "factors": None, "trials": max_trials, "s": s, "r": r}


def run_las_vegas_experiment(
    num_keys: int = 100,
    runs_per_key: int = 100,
    n_bits: int = 512,
    max_trials: int = 100,
    seed: int = 42,
    out_csv: str = "data/las_vegas_trials.csv",
    trials_per_key: int | None = None,
    key_bits: int | None = None,
) -> None:
    bits = key_bits if key_bits is not None else n_bits
    per_key = trials_per_key if trials_per_key is not None else runs_per_key
    rng = random.Random(seed)
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = ["key_id", "run_id", "n_bits", "s", "trials", "success", "seed"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key_id in range(num_keys):
            kp = generate_rsa_keypair(bits, rng=rng, balanced=True)
            for run_id in range(per_key):
                res = factor_from_d(kp["n"], kp["e"], kp["d"], max_trials=max_trials, rng=rng)
                writer.writerow({
                    "key_id": key_id,
                    "run_id": run_id,
                    "n_bits": bits,
                    "s": res["s"],
                    "trials": res["trials"],
                    "success": int(res["success"]),
                    "seed": seed,
                })