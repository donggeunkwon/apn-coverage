from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
ROOT = Q
TMP = ROOT / "build/class-law-simulation"
RARE = Q / "data/qam/rare-manifest.json"
TRIM = Q / "4.6-other-class-laws/trim-classes/classes.csv"

EPS, ALPHA = 0.01, 0.005
ALT = (0.0, 0.0025, 0.005)
GATE, WARM, EVERY = 64, 32, 16
HMAX = 8192
HORIZONS = (2048, 8192)
RHO_MAX = 0.01
RHO_FRAC = (0.0, 0.1, 0.389, 0.7, 1.0)
RHOS = tuple(f * RHO_MAX for f in RHO_FRAC)
MODELS = ("exact", "rho0.1", "rho0.389", "rho0.7", "rho1")
M_GRID = (5, 10, 25, 50, 75, 90, 100, 110, 125, 150, 200, 300)
SEED = 20261213
ENDPOINT, CALIBRATION = 1, 9
N_LAW, CHUNK = 100_000, 20_000
NEVER = 10**9


def sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_csv(path: Path, rows: list[dict]) -> None:
    with Path(path).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def crossing(n: int, k: int) -> bool:
    if n == 0:
        return False
    return (400**n if k == 0 else 0) + 399**(n - k) * 99**k + 398**(n - k) * 198**k >= 600 * 396**n


def boundary(hmax: int = HMAX) -> np.ndarray:
    out = []
    k = 0
    while crossing(hmax, k):
        lo, hi = k, hmax
        while lo < hi:
            mid = (lo + hi) // 2
            if crossing(mid, k):
                hi = mid
            else:
                lo = mid + 1
        out.append(lo)
        k += 1
    nstar = np.array(out, dtype=np.int64)
    for k, n in enumerate(nstar):
        assert crossing(int(n), k) and not crossing(int(n) - 1, k) and crossing(int(n) + 1, k)
        assert not crossing(int(n), k + 1)
    assert np.all(np.diff(nstar) > EVERY)
    return nstar


assert GATE + 2 > WARM


def b_crit(a: float) -> float:
    g0, g1 = (1 - a) / (1 - EPS), a / EPS
    return math.log(g0) / math.log(g0 / g1)


def manifest_counts() -> np.ndarray:
    counts = json.loads(RARE.read_text())["counts"]
    c = np.array([counts[str(i)] for i in range(27)], dtype=np.int64)
    assert c.sum() == 194_770 and c[0] == 34
    return c


def trim_counts() -> np.ndarray:
    with TRIM.open(newline="") as f:
        rows = list(csv.DictReader(f))
    w = np.array([int(r["accepted_triples"]) for r in rows], dtype=np.int64)
    assert len(w) == 13 and w.sum() == 1453
    for r, x in zip(rows, w):
        assert abs(float(r["mass_t"]) - int(x) / 1453) < 1e-15
    return w


def laws() -> list[dict]:
    c = manifest_counts()
    common = c[1:]
    S = int(common.sum())
    assert S == 194_736
    out = [dict(law=0, name="qam-reweighted", family="reference", K=1, M=None, w=c.copy(), rare=np.array([0]))]
    for K, fam in ((1, "rare"), (10, "tail10"), (100, "tail100")):
        for M in M_GRID:
            w = np.concatenate([np.full(K, M * S, dtype=np.int64), K * (10_000 - M) * common])
            assert w.sum() == K * 10_000 * S
            out.append(dict(law=len(out), name=f"{fam}-m{M / 100:g}", family=fam, K=K, M=M, w=w,
                            rare=np.arange(K)))
    nat = c.copy()
    nat[0] = 2127
    assert nat.sum() == 196_863
    out.append(dict(law=len(out), name="natural", family="natural", K=1, M=None, w=nat, rare=np.array([0])))
    tw = trim_counts()
    small = np.flatnonzero((tw > 0) & (100 * tw < tw.sum()))
    out.append(dict(law=len(out), name="trim6", family="trim6", K=None, M=None, w=tw, rare=small))
    assert [x["law"] for x in out] == list(range(39))
    return out


def single_law() -> dict:
    return dict(law=99, name="single", family="single", K=None, M=None, w=np.array([1], dtype=np.int64),
                rare=np.array([], dtype=np.int64))


def rngs(domain: int, law: int, chunk: int) -> list[np.random.Generator]:
    return [np.random.default_rng(np.random.SeedSequence([SEED, domain, law, chunk, comp])) for comp in range(4)]


def geometric(rng: np.random.Generator, p: np.ndarray) -> np.ndarray:
    v = 1.0 - rng.random(p.shape)
    return np.floor(np.log(v) / np.log1p(-p)) + 1.0


def bernoulli_process(r_gap, r_mark, n: int, rho: float, hmax: int, width: int = 256):
    t = np.cumsum(geometric(r_gap, np.full((n, width), rho)), axis=1)
    v = r_mark.random((n, width))
    while t[:, -1].min() <= hmax:
        more = np.cumsum(geometric(r_gap, np.full((n, width), rho)), axis=1) + t[:, -1:]
        t = np.concatenate([t, more], axis=1)
        v = np.concatenate([v, r_mark.random((n, width))], axis=1)
    t = np.minimum(t, hmax + 1).astype(np.int64)
    keep = int((t <= hmax).sum(axis=1).max()) + 1
    return t[:, :keep], v[:, :keep]


def sample(law: dict, n: int, domain: int, chunk: int, hmax: int = HMAX) -> dict:
    w = law["w"]
    total = int(w.sum())
    sup = np.flatnonzero(w > 0)
    r_race, r_gap, r_res, r_mark = rngs(domain, law["law"], chunk)
    race = r_race.standard_exponential((n, len(sup))) / w[sup]
    cls = sup[np.argsort(race, axis=1, kind="stable")]
    wd = w[cls]
    unseen = total - np.cumsum(wd, axis=1)
    disc = np.ones(cls.shape, dtype=np.int64)
    if len(sup) > 1:
        gaps = geometric(r_gap, unseen[:, :-1] / total)
        disc[:, 1:] = 1 + np.minimum(np.cumsum(gaps, axis=1), hmax)
    disc = np.minimum(disc, hmax + 1)
    res_t, res_v = bernoulli_process(r_res, r_mark, n, RHO_MAX, hmax)
    return dict(cls=cls, wd=wd, unseen=unseen, disc=disc, res_t=res_t, res_v=res_v, total=total)


def kept_unresolved(s: dict, frac: float, hmax: int = HMAX) -> np.ndarray:
    res = np.where(s["res_v"] < frac, s["res_t"], hmax + 1)
    res.sort(axis=1)
    return res


def one_times(s: dict, frac: float, hmax: int = HMAX) -> np.ndarray:
    pad = np.full((len(s["disc"]), 1), hmax + 1, dtype=np.int64)
    ev = np.concatenate([s["disc"], kept_unresolved(s, frac, hmax), pad], axis=1)
    ev.sort(axis=1)
    return ev


def first_crossing(ev: np.ndarray, nstar: np.ndarray, hmax: int = HMAX, gate: int = GATE, every: int = EVERY):
    rows = len(ev)
    assert np.all(ev[:, 0] == 1)
    table = np.concatenate([nstar, [NEVER]])
    kcap = len(nstar)
    s = np.ones(rows, dtype=np.int64)
    nn = np.zeros(rows, dtype=np.int64)
    kk = np.zeros(rows, dtype=np.int64)
    T = np.zeros(rows, dtype=np.int64)
    NT = np.zeros(rows, dtype=np.int64)
    KT = np.zeros(rows, dtype=np.int64)
    for j in range(1, ev.shape[1]):
        sp = ev[:, j]
        alive = T == 0
        need = table[np.minimum(kk, kcap)] - nn
        assert np.all(need[alive] >= 1)
        tstar = -(-(s + gate + need) // every) * every
        hit = alive & (tstar < sp) & (tstar <= hmax)
        T[hit] = tstar[hit]
        NT[hit] = (nn + tstar - s - gate)[hit]
        KT[hit] = kk[hit]
        g = sp - s
        act = g > gate
        nn += np.where(act, g - gate, 0)
        kk += act
        s = sp
        if s.min() > hmax:
            break
    return T, NT, KT


def unseen_at(s: dict, T: np.ndarray, hmax: int = HMAX) -> np.ndarray:
    at = np.where(T > 0, T, hmax)
    j = (s["disc"] <= at[:, None]).sum(axis=1)
    return s["unseen"][np.arange(len(T)), j - 1]


MULT = np.array([[1.0, (1 - a) / .99, a / .01] for a in ALT])


def literal(disc: np.ndarray, wd: np.ndarray, res: np.ndarray, total: int, hmax: int = HMAX,
            window: int = 512):
    n = len(disc)
    zero = np.zeros(n, dtype=np.int64)
    nn = np.zeros(n, dtype=np.int64)
    kk = np.zeros(n, dtype=np.int64)
    cap = np.ones((3, n))
    T = np.zeros(n, dtype=np.int64)
    band = 0
    rr = np.broadcast_to(np.arange(n)[:, None], disc.shape)
    ru = np.broadcast_to(np.arange(n)[:, None], res.shape)
    for t0 in range(0, hmax, window):
        y = np.zeros((window, n), dtype=bool)
        for times, rows in ((disc, rr), (res, ru)):
            m = (times > t0) & (times <= t0 + window)
            y[times[m] - t0 - 1, rows[m]] = True
        for dt in range(window):
            t = t0 + dt + 1
            yt = y[dt]
            on = (zero >= GATE) & (t > WARM)
            idx = on * (1 + yt)
            cap *= MULT[:, idx]
            nn += on
            kk += on & yt
            zero = np.where(yt, 0, zero + 1)
            if t % EVERY == 0:
                tot = cap.sum(axis=0)
                new = (T == 0) & (tot >= 600)
                near = np.flatnonzero((T == 0) & (np.abs(tot - 600) <= 600e-9))
                band += len(near)
                for i in near:
                    new[i] = crossing(int(nn[i]), int(kk[i]))
                T[new] = t
    at = np.where(T > 0, T, hmax)
    unseen = total - (wd * (disc <= at[:, None])).sum(axis=1)
    return T, unseen, band


def exact_iid(q: float, nstar: np.ndarray, hmax: int = HMAX, gate: int = GATE, every: int = EVERY,
              first_one: bool = True) -> np.ndarray:
    K, W = len(nstar), hmax + 1
    over = np.arange(W)[None, :] >= nstar[:, None]
    A = np.zeros((K, W))
    ring = np.zeros((gate, K, W))
    t0 = 2 if first_one else 1
    ring[t0 % gate][0, 0] = 1.0
    S = ring[t0 % gate].copy()
    cross = np.zeros(hmax + 1)
    keep, last = 1.0 - q, (1.0 - q) ** (gate - 1)
    for t in range(t0, hmax + 1):
        old = ring[(t - gate + 1) % gate].copy()
        newA = np.zeros_like(A)
        newA[:, 1:] = keep * A[:, :-1]
        newA += keep * last * old
        Z = np.zeros_like(A)
        Z[1:, 1:] = q * A[:-1, :-1]
        Z += q * S
        S = Z + keep * np.maximum(S - last * old, 0.0)
        ring[(t + 1) % gate] = Z
        A = newA
        if t % every == 0:
            assert not S[over].any()
            cross[t] = A[over].sum()
            A[over] = 0.0
    return cross


def simulate(law: dict, domain: int, n_total: int = N_LAW, chunk: int = CHUNK, hmax: int = HMAX,
             nstar: np.ndarray | None = None) -> dict:
    nstar = boundary(hmax) if nstar is None else nstar
    out = {m: {key: [] for key in ("T", "NT", "KT", "U")} for m in MODELS}
    for c in range(n_total // chunk):
        s = sample(law, chunk, domain, c, hmax)
        for m, f in zip(MODELS, RHO_FRAC):
            T, NT, KT = first_crossing(one_times(s, f, hmax), nstar, hmax)
            for key, v in zip(("T", "NT", "KT", "U"), (T, NT, KT, unseen_at(s, T, hmax))):
                out[m][key].append(v)
    return {m: {key: np.concatenate(v) for key, v in d.items()} for m, d in out.items()}


def log_pmf(i: int, n: int, p: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)


def binom_cdf(x: int, n: int, p: float) -> float:
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    if x <= n * p:
        return min(1.0, sum(math.exp(log_pmf(i, n, p)) for i in range(x + 1)))
    top = min(n, x + 1 + int(40 * math.sqrt(n * p * (1 - p)) + 200))
    return max(0.0, 1.0 - sum(math.exp(log_pmf(i, n, p)) for i in range(x + 1, top + 1)))


def binom_sf(x: int, n: int, p: float) -> float:
    if x <= 0:
        return 1.0
    if x - 1 >= n * p:
        top = min(n, x + int(40 * math.sqrt(n * p * (1 - p)) + 200))
        return min(1.0, sum(math.exp(log_pmf(i, n, p)) for i in range(x, top + 1)))
    return max(0.0, 1.0 - binom_cdf(x - 1, n, p))


def cp_upper(x: int, n: int, level: float = 0.05) -> float:
    if x >= n:
        return 1.0
    if x == 0:
        return 1.0 - level ** (1.0 / n)
    lo, hi = x / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if binom_cdf(x, n, mid) > level:
            lo = mid
        else:
            hi = mid
    return hi


def mean_se(x: np.ndarray) -> tuple:
    if len(x) == 0:
        return "", ""
    if len(x) == 1:
        return float(x.mean()), ""
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def cell_rows(law: dict, res: dict) -> list[dict]:
    total = int(law["w"].sum())
    m_frac = law["M"] / 10_000 if law["M"] is not None else None
    rows = []
    for model, f in zip(MODELS, RHO_FRAC):
        r = res[model]
        rho = f * RHO_MAX
        for H in HORIZONS:
            n = len(r["T"])
            dec = (r["T"] > 0) & (r["T"] <= H)
            false = dec & (100 * r["U"] > total)
            correct = dec & ~false
            nd, nf = int(dec.sum()), int(false.sum())
            T = r["T"][dec].astype(float)
            U = r["U"][dec] / total * 100
            mt, st = mean_se(T)
            mu, su = mean_se(U)
            pd_, pf = nd / n, nf / n
            rows.append(dict(
                law=f"L{law['law']:02d}", name=law["name"], family=law["family"],
                K=law["K"] if law["K"] is not None else "",
                m_percent=f"{m_frac * 100:g}" if m_frac is not None else "",
                model=model, rho_percent=f"{rho * 100:g}", horizon=H, campaigns=n,
                declarations=nd, p_decl=pd_, se_decl=math.sqrt(pd_ * (1 - pd_) / n),
                false=nf, p_false=pf, se_false=math.sqrt(pf * (1 - pf) / n),
                cp95_upper_false=cp_upper(nf, n), p_value_false=binom_sf(nf, n, ALPHA),
                p_value_decl_floor=binom_sf(nd, n, ALPHA) if f == 1.0 else "",
                correct=int(correct.sum()), correct_unseen_positive=int((correct & (r["U"] > 0)).sum()),
                mean_draws=mt, se_mean_draws=st, median_draws=float(np.median(T)) if nd else "",
                mean_unseen_percent=mu, se_mean_unseen_percent=su,
                mean_active=float(r["NT"][dec].mean()) if nd else "",
                mean_active_ones=float(r["KT"][dec].mean()) if nd else "",
                b_residual_percent=(m_frac + (1 - m_frac) * rho) * 100 if m_frac is not None else "",
            ))
    return rows
