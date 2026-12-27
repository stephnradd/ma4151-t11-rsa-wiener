from src.utils import is_perfect_square


def factor_from_phi(n: int, phi: int) -> tuple[int, int] | None:
    if n <= 3 or phi <= 0 or phi >= n:
        return None
    s = n - phi + 1
    if s <= 0 or s >= n:
        return None
    disc = s * s - 4 * n
    if disc < 0:
        return None
    is_sq, root = is_perfect_square(disc)
    if not is_sq or (s + root) % 2 != 0:
        return None
    p = (s - root) // 2
    q = (s + root) // 2
    if p <= 1 or q <= 1 or p == q:
        return None
    if p * q != n or (p - 1) * (q - 1) != phi:
        return None
    return (p, q)