import random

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

def run_wiener_sweep(
    n_bits_list: list[int] = [512, 1024],
    d_ratios: list[float] | None = None,   # default: 0.15 s.d. 0.35 (step 0.01)
    trials_per_point: int = 30,
    seed: int = 42,
    out_csv: str = "data/wiener_sweep.csv",
) -> None:
    """Jalankan wiener_attack pada tiap titik (n_bits, d_ratio) dan simpan hasil ke CSV."""
