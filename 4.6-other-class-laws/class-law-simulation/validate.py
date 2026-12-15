import itertools
import json
import math
import sys
import time

import numpy as np

import sim

CAL = sim.CALIBRATION


def z_prop(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    v = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
    return 0.0 if v == 0 else (p1 - p2) / math.sqrt(v)


def z_mean(a, b):
    v = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)
    return 0.0 if v == 0 else (a.mean() - b.mean()) / math.sqrt(v)


def toy_literal(path, nstar, gate, every):
    zero = n = k = 0
    for t, y in enumerate(path, 1):
        if zero >= gate:
            n += 1
            k += y
        zero = 0 if y else zero + 1
        if t % every == 0 and k < len(nstar) and n >= nstar[k]:
            return t
    return 0


def u0():
    gate, every, h = 3, 2, 18
    nstar = np.array([4, 7, 10, 13, 16], dtype=np.int64)
    paths = np.array([(1,) + p for p in itertools.product((0, 1), repeat=h - 1)], dtype=np.int64)
    times = np.arange(1, h + 1)
    ev = np.where(paths == 1, times, h + 1)
    ev = np.concatenate([np.sort(ev, axis=1), np.full((len(ev), 1), h + 1)], axis=1)
    T, _, _ = sim.first_crossing(ev, nstar, hmax=h, gate=gate, every=every)
    lit = np.array([toy_literal(p, nstar, gate, every) for p in paths])
    mismatch = int((T != lit).sum())
    ones = paths[:, 1:].sum(axis=1)
    worst = 0.0
    for q in (0.05, 0.3, 0.6):
        weight = q ** ones * (1 - q) ** (h - 1 - ones)
        enum = np.bincount(T, weights=weight, minlength=h + 1)
        dp = sim.exact_iid(q, nstar, hmax=h, gate=gate, every=every)
        worst = max(worst, float(np.abs(enum[1:] - dp[1:]).max()))
    return dict(check="U0", paths=len(paths), crossings=int((T > 0).sum()), mismatches=mismatch,
                max_abs_dp_minus_enumeration=worst, passed=bool(mismatch == 0 and worst < 1e-12))


def draw_level(law, n, domain_key, hmax=sim.HMAX, window=1024):
    rng = np.random.default_rng(np.random.SeedSequence([sim.SEED, CAL, 1000 + law["law"], domain_key]))
    w = law["w"]
    total = int(w.sum())
    cum = np.cumsum(w)
    C = len(w)
    rows = np.arange(n)
    seen = np.zeros((n, C), dtype=bool)
    disc = np.full((n, C), hmax + 1, dtype=np.int64)
    wd = np.zeros((n, C), dtype=np.int64)
    nd = np.zeros(n, dtype=np.int64)
    width = 300
    res_t = np.full((n, width), hmax + 1, dtype=np.int64)
    res_v = np.ones((n, width))
    nr = np.zeros(n, dtype=np.int64)
    for t0 in range(0, hmax, window):
        cls = np.searchsorted(cum, rng.integers(total, size=(window, n)), side="right")
        coin = rng.random((n, window))
        for dt in range(window):
            c = cls[dt]
            new = ~seen[rows, c]
            seen[rows, c] = True
            r = rows[new]
            disc[r, nd[r]] = t0 + dt + 1
            wd[r, nd[r]] = w[c[r]]
            nd[r] += 1
        r, col = np.nonzero(coin < sim.RHO_MAX)
        rank = np.arange(len(r)) - np.searchsorted(r, r)
        res_t[r, nr[r] + rank] = t0 + col + 1
        res_v[r, nr[r] + rank] = coin[r, col] / sim.RHO_MAX
        nr += np.bincount(r, minlength=n)
    assert nr.max() < width
    unseen = total - np.cumsum(wd, axis=1)
    return dict(wd=wd, unseen=unseen, disc=disc, res_t=res_t, res_v=res_v, total=total)


def v1_v2(law, nstar, n1=2000, n2=20000):
    out = []
    s = draw_level(law, n1, 1)
    bands = 0
    mism = 0
    for f in sim.RHO_FRAC:
        T, _, _ = sim.first_crossing(sim.one_times(s, f), nstar)
        U = sim.unseen_at(s, T)
        LT, LU, band = sim.literal(s["disc"], s["wd"], sim.kept_unresolved(s, f), s["total"])
        bands += band
        mism += int(((T != LT) | (U != LU)).sum())
    out.append(dict(check="V1", law=law["name"], campaigns=n1, models=len(sim.RHO_FRAC), mismatches=mism,
                    boundary_band_cases=bands, passed=bool(mism == 0)))
    a = draw_level(law, n2, 2)
    b = sim.sample(law, n2, CAL, 0)
    zs = {}
    for f, model in zip(sim.RHO_FRAC, sim.MODELS):
        Ta, _, _ = sim.first_crossing(sim.one_times(a, f), nstar)
        Tb, _, _ = sim.first_crossing(sim.one_times(b, f), nstar)
        for H in sim.HORIZONS:
            x1, x2 = int(((Ta > 0) & (Ta <= H)).sum()), int(((Tb > 0) & (Tb <= H)).sum())
            zs[f"decl_{model}_{H}"] = (x1 / n2, x2 / n2, z_prop(x1, n2, x2, n2))
    for H in (256, 2048):
        ca, cb = (a["disc"] <= H).sum(axis=1), (b["disc"] <= H).sum(axis=1)
        zs[f"classes_seen_{H}"] = (float(ca.mean()), float(cb.mean()), z_mean(ca.astype(float), cb.astype(float)))
    ua, ub = sim.unseen_at(a, np.full(n2, 2048)), sim.unseen_at(b, np.full(n2, 2048))
    x1, x2 = int((ua == 0).sum()), int((ub == 0).sum())
    zs["all_seen_2048"] = (x1 / n2, x2 / n2, z_prop(x1, n2, x2, n2))
    ma, mb = ua / a["total"], ub / b["total"]
    zs["mean_unseen_mass_2048"] = (float(ma.mean()), float(mb.mean()), z_mean(ma, mb))
    worst = max(abs(v[2]) for v in zs.values())
    for key, (va, vb, z) in zs.items():
        out.append(dict(check="V2", law=law["name"], campaigns=n2, statistic=key, draw_level=va,
                        event_level=vb, z=z, passed=bool(abs(z) < 4)))
    return out, worst


def v3(nstar, n=100_000):
    law = sim.single_law()
    res = sim.simulate(law, CAL, n_total=n, chunk=20_000, nstar=nstar)
    out = []
    for f, model in zip(sim.RHO_FRAC, sim.MODELS):
        q = f * sim.RHO_MAX
        cross = sim.exact_iid(q, nstar) if q > 0 else None
        T = res[model]["T"]
        for H in sim.HORIZONS:
            if cross is None:
                t0 = -(-(1 + sim.GATE + int(nstar[0])) // sim.EVERY) * sim.EVERY
                exact = 1.0 if t0 <= H else 0.0
                exact_mean = float(t0)
            else:
                exact = float(cross[:H + 1].sum())
                exact_mean = float((np.arange(H + 1) * cross[:H + 1]).sum() / exact) if exact > 0 else float("nan")
            dec = (T > 0) & (T <= H)
            p = dec.mean()
            se = math.sqrt(max(exact * (1 - exact), 1e-300) / n)
            z = 0.0 if exact in (0.0, 1.0) and p == exact else (p - exact) / se
            out.append(dict(check="V3", law="single", campaigns=n, statistic=f"decl_{model}_{H}", exact=exact,
                            event_level=float(p), z=z, passed=bool(abs(z) < 4)))
            Td = T[dec].astype(float)
            sd = Td.std(ddof=1) if len(Td) > 1 else 0.0
            mz = 0.0 if sd == 0 and len(Td) and Td.mean() == exact_mean else (Td.mean() - exact_mean) / (sd / math.sqrt(len(Td)))
            out.append(dict(check="V3", law="single", campaigns=n, statistic=f"mean_draws_{model}_{H}",
                            exact=exact_mean, event_level=float(Td.mean()), z=mz, passed=bool(abs(mz) < 4)))
    return out


def main():
    nstar = sim.boundary()
    t = time.time()
    rows = [u0()]
    print(rows[-1], f"{time.time() - t:.1f}s", flush=True)
    worst = 0.0
    laws = sim.laws()
    for i in (0, 7, 36, 38):
        t = time.time()
        out, w = v1_v2(laws[i], nstar)
        worst = max(worst, w)
        rows.extend(out)
        print(laws[i]["name"], out[0], f"max|z|={w:.2f}", f"{time.time() - t:.1f}s", flush=True)
    t = time.time()
    rows.extend(v3(nstar))
    print("V3", [(r["statistic"], round(r["z"], 2)) for r in rows if r["check"] == "V3"], f"{time.time() - t:.1f}s")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    sim.save_csv(sim.D / "validation.csv", rows)
    ok = all(r["passed"] for r in rows)
    print("ALL PASSED" if ok else "FAILED", file=sys.stderr if not ok else sys.stdout)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
