from src.reduction_phi import factor_from_phi


def continued_fraction(num: int, den: int) -> list[int]:
    if den == 0:
        raise ValueError("Penyebut tidak boleh 0")
    if den < 0:
        num, den = -num, -den
    cf: list[int] = []
    while den != 0:
        q, r = divmod(num, den)
        cf.append(q)
        num, den = den, r
    return cf


def convergents(cf: list[int]) -> list[tuple[int, int]]:
    res: list[tuple[int, int]] = []
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    for a in cf:
        p = a * p_prev1 + p_prev2
        q = a * q_prev1 + q_prev2
        res.append((p, q))
        p_prev2, p_prev1 = p_prev1, p
        q_prev2, q_prev1 = q_prev1, q
    return res


def wiener_attack(n: int, e: int) -> dict:
    cf = continued_fraction(e, n)
    convs = convergents(cf)
    for idx, (k, d) in enumerate(convs, start=1):
        if k == 0 or d == 0:
            continue
        if (e * d - 1) % k != 0:
            continue
        phi_cand = (e * d - 1) // k
        factors = factor_from_phi(n, phi_cand)
        if factors is not None:
            return {
                "success": True,
                "factors": factors,
                "d": d,
                "k": k,
                "phi": phi_cand,
                "convergents_checked": idx,
            }
    return {
        "success": False,
        "factors": None,
        "d": None,
        "k": None,
        "phi": None,
        "convergents_checked": len(convs),
    }