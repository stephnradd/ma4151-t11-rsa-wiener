import random

def decompose_ed_minus_1(e: int, d: int) -> tuple[int, int]:
    """Tulis e*d - 1 = 2^s * r dengan r ganjil; kembalikan (s, r)."""

def factor_from_d(
    n: int,
    e: int,
    d: int,
    max_trials: int = 100,
    rng: random.Random | None = None,
) -> dict:
    """W11.1: Algoritma Las Vegas dari (n, e, d).
    Periksa juga 1 < gcd(w, n) < n sebelum iterasi kuadrat berulang.
    Return dict:
      {
        'success': bool,
        'factors': tuple[int, int] | None,  # (p, q) dengan p <= q
        'trials': int,                      # jumlah w yang dicoba
        's': int,
        'r': int,
      }
    """

def run_las_vegas_experiment(
    num_keys: int = 50,
    trials_per_key: int = 200,
    key_bits: int = 512,
    seed: int = 42,
    out_csv: str = "data/las_vegas_trials.csv",
) -> None:
    """Kumpulkan distribusi jumlah percobaan w untuk histogram Q11.6."""