import random

_SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
    113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
    181, 191, 193, 197, 199,
)


def gcd(a: int, b: int) -> int:
    a, b = abs(a), abs(b)
    while b != 0:
        a, b = b, a % b
    return a


def egcd(a: int, b: int) -> tuple[int, int, int]:
    sign_a = -1 if a < 0 else 1
    sign_b = -1 if b < 0 else 1
    old_r, r = abs(a), abs(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s * sign_a, old_t * sign_b


def mod_inv(a: int, m: int) -> int:
    if m <= 0:
        raise ValueError("Modulus m harus positif")
    g, x, _ = egcd(a % m, m)
    if g != 1:
        raise ValueError(f"Invers modular tidak ada untuk a={a}, m={m} (gcd={g})")
    return x % m


def mod_exp(base: int, exp: int, mod: int) -> int:
    if exp < 0:
        raise ValueError("Eksponen tidak boleh negatif")
    if mod <= 0:
        raise ValueError("Modulus harus positif")
    if mod == 1:
        return 0
    result = 1
    base %= mod
    while exp > 0:
        if exp & 1:
            result = (result * base) % mod
        base = (base * base) % mod
        exp >>= 1
    return result


def isqrt(n: int) -> int:
    if n < 0:
        raise ValueError("isqrt tidak terdefinisi untuk bilangan negatif")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def is_perfect_square(n: int) -> tuple[bool, int]:
    if n < 0:
        raise ValueError("n tidak boleh negatif")
    r = isqrt(n)
    return (r * r == n, r)


def is_probable_prime(
    n: int,
    rounds: int = 40,
    rng: random.Random | None = None,
) -> bool:
    if n < 2:
        return False
    for sp in _SMALL_PRIMES:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    rng = rng if rng is not None else random.Random()
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = mod_exp(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = mod_exp(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def generate_prime(
    bits: int,
    rng: random.Random | None = None,
    mod4_eq_3: bool = False,
    high_bits_set: bool = True,
) -> int:
    if bits < 2:
        raise ValueError("bits minimal 2")
    rng = rng if rng is not None else random.Random()
    while True:
        cand = rng.getrandbits(bits) | 1 | (1 << (bits - 1))
        if high_bits_set and bits >= 3:
            cand |= 1 << (bits - 2)
        if mod4_eq_3:
            cand |= 3
        if is_probable_prime(cand, rng=rng):
            return cand


def generate_rsa_keypair(
    bits: int,
    e: int = 65537,
    rng: random.Random | None = None,
    balanced: bool = True,
) -> dict[str, int]:
    if bits < 16:
        raise ValueError("bits minimal 16")
    if e < 3 or e >= (1 << bits):
        raise ValueError("Nilai e tidak valid untuk ukuran bits tersebut")
    rng = rng if rng is not None else random.Random()
    if balanced:
        p_bits = bits // 2
        q_bits = bits - p_bits
        high_flag = True
    else:
        shift = max(4, bits // 8)
        p_bits = bits // 2 + shift
        q_bits = bits - p_bits
        high_flag = False
    while True:
        p = generate_prime(p_bits, rng=rng, high_bits_set=high_flag)
        q = generate_prime(q_bits, rng=rng, high_bits_set=high_flag)
        if p == q:
            continue
        if q > p:
            p, q = q, p
        if balanced and not (q < p < 2 * q):
            continue
        n = p * q
        if n.bit_length() != bits:
            continue
        phi = (p - 1) * (q - 1)
        if e < phi and gcd(e, phi) == 1:
            d = mod_inv(e, phi)
            return {"n": n, "e": e, "d": d, "p": p, "q": q, "phi": phi}