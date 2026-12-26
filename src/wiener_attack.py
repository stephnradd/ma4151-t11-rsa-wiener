def continued_fraction(num: int, den: int) -> list[int]:
    """Ekspansi pecahan lanjutan num/den berbasis pembagian bulat murni (tanpa float)."""

def convergents(cf: list[int]) -> list[tuple[int, int]]:
    """Kembalikan daftar konvergen (k_i, d_i) dari koefisien pecahan lanjutan."""

def wiener_attack(n: int, e: int) -> dict:
    """W11.4: Uji setiap konvergen (k, d) dari e/n.
    Lewati jika k == 0, d == 0, atau (e*d - 1) % k != 0.
    Hitung kandidat phi = (e*d - 1) // k, lalu panggil factor_from_phi(n, phi)
    dari src.reduction_phi; verifikasi juga (e*d) % ((p-1)*(q-1)) == 1.
    Return:
      {
        'success': bool,
        'factors': tuple[int, int] | None,
        'd': int | None,
        'k': int | None,
        'phi': int | None,
        'convergents_checked': int,
      }
    """