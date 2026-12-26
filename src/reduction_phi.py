def factor_from_phi(n: int, phi: int) -> tuple[int, int] | None:
    """W11.2: Faktorkan n dari phi(n) via t^2 - (n - phi + 1)*t + n = 0.
    Mengembalikan (p, q) terurut dengan p <= q dan p*q == n, 1 < p < n.
    Mengembalikan None (bukan exception) jika diskriminan < 0, bukan kuadrat
    sempurna, akar tidak bulat, atau tidak memenuhi p*q == n — penting agar
    wiener_attack.py bisa menyaring kandidat konvergen dengan cepat.
    """