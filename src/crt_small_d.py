import random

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

def test_wiener_against_crt(n: int, e: int) -> dict:
    """Memanggil wiener_attack(n, e) untuk menunjukkan apa yang tetap aman
    (d penuh besar sehingga Wiener gagal).
    """

def demo_small_dp_collapse(
    n: int,
    e: int,
    dp_max_bits: int = 16,
    rng: random.Random | None = None,
) -> dict:
    """Demonstrasi konseptual skala kecil: pencarian kandidat d_p ganjil dengan
    memeriksa gcd(m^(e*d_p) - m, n) untuk menunjukkan runtuhnya keamanan saat d_p kecil.
    Return {'success': bool, 'dp_found': int | None, 'factor': int | None, 'attempts': int, 'elapsed_ms': float}.
    """

def run_crt_small_d_experiment(
    dp_bits_list: list[int] | None = None,
    trials_per_size: int = 10,
    n_bits: int = 256,
    seed: int = 42,
    out_csv: str = "data/crt_small_d.csv",
) -> None:
    """Bandingkan tingkat keberhasilan Wiener (kunci penuh) vs pemulihan langsung d_p."""