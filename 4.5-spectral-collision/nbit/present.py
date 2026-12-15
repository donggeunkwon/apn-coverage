import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]
DATA = Q / "data" / "qapn"

MODULI = {
    3: 0b1011,
    4: 0b10011,
    5: 0b100101,
    6: 0b1000011,
    7: 0b10000011,
    8: 0b100011101,
}
CATALOG_COUNTS = {6: 13, 7: 488}


def check_n(n):
    if n not in MODULI:
        raise ValueError(f"n must be in 3..8, got {n}")
    return 1 << n


def gf_mul(x, y, n):
    check_n(n)
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64))
    x, y = x.copy(), y.copy()
    out = np.zeros_like(x)
    top, mod = 1 << n, MODULI[n]
    for _ in range(n):
        out ^= np.where(y & 1, x, 0)
        y >>= 1
        x <<= 1
        x = np.where(x & top, x ^ mod, x)
    return out


def gf_pow(x, e, n):
    x = np.asarray(x, dtype=np.int64)
    out = np.ones_like(x)
    base = x.copy()
    while e:
        if e & 1:
            out = gf_mul(out, base, n)
        base = gf_mul(base, base, n)
        e >>= 1
    return out


def multiplicative_order(g, n):
    one, v, k = 1, int(g), 1
    while v != one:
        v = int(gf_mul(v, g, n))
        k += 1
        if k > (1 << n):
            raise ArithmeticError("element of no finite order")
    return k


def is_primitive(n):
    return multiplicative_order(2, n) == (1 << n) - 1


def power_table(n, e):
    return gf_pow(np.arange(1 << n), e, n).astype(np.uint8)


def power_table_log(n, e):
    size = 1 << n
    exp = np.zeros(size - 1, dtype=np.int64)
    v = 1
    for i in range(size - 1):
        exp[i] = v
        v = int(gf_mul(v, 2, n))
    log = np.full(size, -1, dtype=np.int64)
    log[exp] = np.arange(size - 1)
    if np.any(log[1:] < 0):
        raise ArithmeticError("modulus is not primitive")
    out = np.zeros(size, dtype=np.int64)
    out[1:] = exp[(log[1:] * e) % (size - 1)]
    out[0] = 0 if e else 1
    return out.astype(np.uint8)


def expand(cols):
    cols = np.asarray(cols, dtype=np.uint8)
    n = cols.shape[1]
    table = np.zeros((len(cols), 1 << n), dtype=np.uint8)
    for j in range(n):
        end = 1 << j
        table[:, end:2*end] = table[:, :end] ^ cols[:, j, None]
    return table


def columns(table, n):
    return np.asarray(table)[..., [1 << j for j in range(n)]]


def gl(rng, count, n):
    size = check_n(n)
    span = np.zeros((count, size), dtype=np.uint8)
    hit = np.zeros((count, size), dtype=bool)
    hit[:, 0] = True
    rows = np.arange(count)
    for j in range(n):
        x = rng.integers(size, size=count, dtype=np.uint8)
        bad = hit[rows, x]
        while np.any(bad):
            x[bad] = rng.integers(size, size=int(bad.sum()), dtype=np.uint8)
            bad = hit[rows, x]
        width = 1 << j
        v = span[:, :width] ^ x[:, None]
        span[:, width:2*width] = v
        hit[rows[:, None], v] = True
    return span


def affine(rng, count, n):
    size = check_n(n)
    masks = rng.integers(size, size=(count, n + 1), dtype=np.uint8)
    return expand(masks[:, :n]) ^ masks[:, n, None]


def present(base, a, b, r):
    a, b, r = (np.asarray(t, dtype=np.uint8) for t in (a, b, r))
    base = np.asarray(base, dtype=np.uint8)
    inner = base[a] if base.ndim == 1 else np.take_along_axis(base, a.astype(np.intp), axis=1)
    return np.take_along_axis(b, inner.astype(np.intp), axis=1) ^ r


def fresh(base, n, rng_in, rng_out, rng_mask):
    base = np.asarray(base, dtype=np.uint8)
    count = 1 if base.ndim == 1 else len(base)
    a, b, r = gl(rng_in, count, n), gl(rng_out, count, n), affine(rng_mask, count, n)
    return present(base, a, b, r), a, b, r


def is_linear_permutation(table, n):
    table = np.atleast_2d(np.asarray(table, dtype=np.int64))
    size = 1 << n
    x = np.arange(size)
    perm = np.all(np.sort(table, axis=1) == x, axis=1)
    lin = np.all(table[:, x[:, None] ^ x[None, :]] == table[:, x, None] ^ table[:, None, x], axis=(1, 2))
    return perm & lin


def parity_table(size):
    return np.array([bin(v).count("1") & 1 for v in range(size)], dtype=np.uint8)


def ddt_max(lut, n):
    size = 1 << n
    lut = np.asarray(lut, dtype=np.int64)
    x = np.arange(size)
    a = np.arange(1, size)
    out = lut[x[None, :] ^ a[:, None]] ^ lut[None, :]
    counts = np.bincount((a[:, None] * size + out).ravel(), minlength=size * size)
    return int(counts.max())


def algebraic_degree(lut, n):
    size = 1 << n
    lut = np.asarray(lut, dtype=np.int64)
    anf = ((lut[None, :] >> np.arange(n)[:, None]) & 1).astype(np.uint8)
    for i in range(n):
        step = 1 << i
        view = anf.reshape(n, size // (2 * step), 2, step)
        view[:, :, 1, :] ^= view[:, :, 0, :]
    weights = np.array([bin(m).count("1") for m in range(size)])
    present_monomials = np.any(anf != 0, axis=0)
    return int(weights[present_monomials].max()) if present_monomials.any() else -1


def ortho(lut, n):
    size = check_n(n)
    lut = np.asarray(lut, dtype=np.int64)
    if lut.shape != (size,) or lut.min() < 0 or lut.max() >= size:
        raise ValueError("expected one n-bit LUT")
    par = parity_table(size)
    units = 1 << np.arange(n)
    a = np.arange(1, size)
    polar = lut[a[:, None] ^ units[None, :]] ^ lut[a][:, None] ^ lut[units][None, :] ^ lut[0]
    u = np.arange(1, size)
    flags = ~np.any(par[polar[:, None, :] & u[None, :, None]], axis=2)
    if np.any(flags.sum(axis=1) != 1):
        raise ValueError("quadratic APN rank test failed")
    pi = np.zeros(size, dtype=np.uint8)
    pi[1:] = 1 + np.argmax(flags, axis=1)
    return pi


def odds_from_ortho(pi, n):
    size = 1 << n
    pi = np.asarray(pi, dtype=np.int64)
    x = np.arange(size)
    a = np.arange(1, size)
    diff = pi[x[None, :] ^ a[:, None]] ^ pi[None, :]
    counts = np.bincount(((a[:, None] - 1) * size + diff).ravel(), minlength=(size - 1) * size)
    assert np.all(counts % 2 == 0)
    return np.bincount(counts // 2, minlength=size // 2 + 1)


def odds(lut, n):
    return odds_from_ortho(ortho(lut, n), n)


def odds_cells(hist):
    return {2 * k: int(v) for k, v in enumerate(hist) if v}


def td(pi, n):
    size = 1 << n
    pi = np.asarray(pi, dtype=np.int64)
    x = np.arange(size)
    out = np.zeros(size - 1, dtype=np.int64)
    for d in range(1, size):
        first = pi ^ pi[x ^ d]
        b = x[(x > 0) & (x < (x ^ d))]
        second = first[None, :] ^ first[x[None, :] ^ b[:, None]]
        seen = np.zeros((len(b), size), dtype=bool)
        seen[np.arange(len(b))[:, None], second] = True
        out[d - 1] = int(np.sum(size - seen.sum(axis=1)))
    return out


def hadamard(n):
    size = 1 << n
    par = parity_table(size)
    x = np.arange(size)
    return (1 - 2 * par[x[:, None] & x[None, :]].astype(np.int64))


def walsh(h, n):
    had = hadamard(n)
    return had @ had[np.asarray(h, dtype=np.int64)]


def walsh_spectrum(h, n):
    w = walsh(h, n)[:, 1:]
    signed = dict(zip(*[v.tolist() for v in np.unique(w, return_counts=True)]))
    absolute = dict(zip(*[v.tolist() for v in np.unique(np.abs(w), return_counts=True)]))
    return signed, absolute


def check_witness(f, g, a_cols, b_cols, c_cols, c0, n):
    size = 1 << n
    f = np.atleast_2d(np.asarray(f, dtype=np.int64))
    g = np.atleast_2d(np.asarray(g, dtype=np.int64))
    a, b, c = (expand(np.atleast_2d(np.asarray(m, dtype=np.uint8))).astype(np.int64)
               for m in (a_cols, b_cols, c_cols))
    c0 = np.atleast_1d(np.asarray(c0, dtype=np.int64))
    x = np.arange(size)
    inv = np.all(np.sort(a, axis=1) == x, axis=1) & np.all(np.sort(b, axis=1) == x, axis=1)
    lhs = np.take_along_axis(g, a, axis=1)
    rhs = np.take_along_axis(b, f, axis=1) ^ c ^ c0[:, None]
    return inv & np.all(lhs == rhs, axis=1)


def parse_columns(text, n):
    if len(text) != 2 * n:
        raise ValueError("bad column string")
    return [int(text[2*i:2*i+2], 16) for i in range(n)]


def catalog_path(n):
    return DATA / f"QAPN-{n}-{n}"


def load_catalog(n, check=True):
    size = check_n(n)
    raw = catalog_path(n).read_bytes()
    rows = [[int(v, 16) for v in line.rstrip(",").split(",")]
            for line in raw.decode("ascii").splitlines() if line.strip()]
    table = np.array(rows, dtype=np.int64)
    if table.shape != (CATALOG_COUNTS[n], size) or table.min() < 0 or table.max() >= size:
        raise ValueError(f"unexpected catalog shape {table.shape}")
    table = table.astype(np.uint8)
    if check:
        for i, lut in enumerate(table):
            if ddt_max(lut, n) != 2:
                raise ValueError(f"row {i+1} is not APN")
            if algebraic_degree(lut, n) != 2:
                raise ValueError(f"row {i+1} is not quadratic")
    return table


def sha256(data):
    return hashlib.sha256(data).hexdigest()
