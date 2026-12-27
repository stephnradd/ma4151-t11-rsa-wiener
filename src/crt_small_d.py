import csv
import os
import random
import time

from src.utils import egcd, gcd, generate_prime, mod_exp, mod_inv
from src.wiener_attack import wiener_attack


def generate_rsa_crt_small_dpdq_keypair(
    bits: int,
    dp_bits: int,
    dq_bits: int,
    rng: random.Random | None = None,
) -> dict[str, int]:
    """Bangkitkan kunci RSA-CRT dengan d_p dan d_q kecil (coprime ke p-1, q-1)
    serta e_p ≡ e_q (mod gcd(p-1, q-1)) agar ada e publik valid modulo lcm(p-1, q-1),
    dan hitung d penuh = e^(-1) mod lcm(p-1, q-1).
    Return {'n', 'e', 'd', 'p', 'q', 'phi', 'dp', 'dq'}.
    """
    if dp_bits < 2 or dq_bits < 2:
        raise ValueError("dp_bits dan dq_bits minimal 2")
    rng = rng if rng is not None else random.Random()
    p_bits = bits // 2
    q_bits = bits - p_bits
    while True:
        p = generate_prime(p_bits, rng=rng, high_bits_set=True)
        q = generate_prime(q_bits, rng=rng, high_bits_set=True)
        if p == q:
            continue
        if q > p:
            p, q = q, p
        n = p * q
        if n.bit_length() != bits:
            continue
        p1, q1 = p - 1, q - 1
        g = gcd(p1, q1)
        if g > 16:
            continue
        lcm = (p1 // g) * q1
        phi = p1 * q1
        for _ in range(40):
            dp = rng.getrandbits(dp_bits) | 1 | (1 << (dp_bits - 1))
            if not (1 < dp < p1 and gcd(dp, p1) == 1):
                continue
            ep = mod_inv(dp, p1)
            for _ in range(20):
                dq = rng.getrandbits(dq_bits) | 1 | (1 << (dq_bits - 1))
                if not (1 < dq < q1 and gcd(dq, q1) == 1):
                    continue
                eq = mod_inv(dq, q1)
                if ep % g != eq % g:
                    continue
                _, x, _ = egcd(p1 // g, q1 // g)
                t = (((eq - ep) // g) * x) % (q1 // g)
                e = (ep + p1 * t) % lcm
                if e <= 1 or gcd(e, phi) != 1:
                    continue
                d = mod_inv(e, lcm)
                if d.bit_length() >= bits // 2:
                    return {
                        "n": n,
                        "e": e,
                        "d": d,
                        "p": p,
                        "q": q,
                        "phi": phi,
                        "dp": dp,
                        "dq": dq,
                    }


def test_wiener_against_crt(n: int, e: int) -> dict:
    """Memanggil wiener_attack(n, e) untuk menunjukkan bahwa d penuh besar sehingga Wiener gagal."""
    return wiener_attack(n, e)


def demo_small_dp_collapse(
    n: int,
    e: int,
    dp_max_bits: int = 16,
    rng: random.Random | None = None,
) -> dict:
    """Demonstrasi konseptual skala kecil: pencarian kandidat d_p ganjil dengan
    memeriksa gcd(m^(e*d_p) - m, n) untuk menunjukkan runtuhnya keamanan saat d_p kecil.
    """
    rng = rng if rng is not None else random.Random()
    t0 = time.perf_counter()
    m = rng.randrange(2, n - 1)
    g0 = gcd(m, n)
    if 1 < g0 < n:
        p, q = (g0, n // g0) if g0 < n // g0 else (n // g0, g0)
        return {
            "success": True,
            "dp": None,
            "factors": (p, q),
            "dp_found": None,
            "factor": g0,
            "attempts": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    base = mod_exp(m, e, n)
    step = mod_exp(base, 2, n)
    val = base
    limit = 1 << dp_max_bits
    attempts = 0
    for dp_cand in range(3, limit, 2):
        val = (val * step) % n
        attempts += 1
        g = gcd((val - m) % n, n)
        if 1 < g < n:
            p, q = (g, n // g) if g < n // g else (n // g, g)
            return {
                "success": True,
                "dp": dp_cand,
                "factors": (p, q),
                "dp_found": dp_cand,
                "factor": g,
                "attempts": attempts,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
    return {
        "success": False,
        "dp": None,
        "factors": None,
        "dp_found": None,
        "factor": None,
        "attempts": attempts,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }

def run_crt_small_d_experiment(
    dp_bits_list: list[int] | None = None,
    trials_per_size: int | None = None,
    n_bits: int = 256,
    seed: int = 42,
    out_csv: str = "data/crt_small_d.csv",
    num_keys: int | None = None,
    key_bits: int | None = None,
    dp_bits: int | list[int] | None = None,
) -> None:
    """Bandingkan tingkat keberhasilan Wiener (kunci penuh) vs pemulihan langsung d_p."""
    bits = key_bits if key_bits is not None else n_bits
    default_sizes = [6, 8, 10, 12, 14, 16]
    if dp_bits is not None:
        sizes = [dp_bits] if isinstance(dp_bits, int) else list(dp_bits)
        per_size = (
            num_keys
            if num_keys is not None
            else (trials_per_size if trials_per_size is not None else 10)
        )
        plan = [db for db in sizes for _ in range(per_size)]
    elif dp_bits_list is not None:
        per_size = (
            num_keys
            if num_keys is not None
            else (trials_per_size if trials_per_size is not None else 10)
        )
        plan = [db for db in dp_bits_list for _ in range(per_size)]
    elif num_keys is not None:
        # Kontrak unit test & mode --quick: menghasilkan tepat num_keys baris
        plan = [default_sizes[i % len(default_sizes)] for i in range(num_keys)]
    else:
        # Mode penuh (tanpa num_keys / dp_bits_list): sweep lengkap 6 ukuran x trials_per_size
        per_size = trials_per_size if trials_per_size is not None else 10
        plan = [db for db in default_sizes for _ in range(per_size)]

    rng = random.Random(seed)
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fieldnames = [
        "trial_id",
        "n_bits",
        "dp_bits",
        "dq_bits",
        "full_d_bits",
        "wiener_success",
        "dp_attack_success",
        "dp_attempts",
        "elapsed_ms",
        "seed",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for trial_id, db in enumerate(plan):
            kp = generate_rsa_crt_small_dpdq_keypair(bits, db, db, rng=rng)
            wiener_res = test_wiener_against_crt(kp["n"], kp["e"])
            dp_res = demo_small_dp_collapse(kp["n"], kp["e"], dp_max_bits=db, rng=rng)
            writer.writerow({
                "trial_id": trial_id,
                "n_bits": bits,
                "dp_bits": db,
                "dq_bits": db,
                "full_d_bits": kp["d"].bit_length(),
                "wiener_success": int(wiener_res["success"]),
                "dp_attack_success": int(dp_res["success"]),
                "dp_attempts": dp_res["attempts"],
                "elapsed_ms": round(dp_res["elapsed_ms"], 4),
                "seed": seed,
            })