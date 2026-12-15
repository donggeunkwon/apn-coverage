import math
import sys

import numpy as np

import sim


def median_from(cross: np.ndarray, H: int):
    p = cross[:H + 1]
    tot = p.sum()
    if tot == 0:
        return ""
    c = np.cumsum(p) / tot
    lo = int(np.searchsorted(c, 0.5, side="left"))
    if abs(c[lo] - 0.5) < 1e-12:
        hi = int(np.searchsorted(c, 0.5 + 1e-12, side="left"))
        return (lo + hi) / 2
    return float(lo)


def main() -> int:
    nstar = sim.boundary()
    sim.save_csv(sim.D / "boundary.csv", [dict(k=k, n_star=int(n)) for k, n in enumerate(nstar)])
    rows = []
    bc = {a: sim.b_crit(a) for a in (0.0025, 0.005)}
    for a, v in bc.items():
        rows.append(dict(quantity="b_c", a=a, value_percent=v * 100))
    masses = [("L00", 34 / 194_770)] + [(f"m{M / 100:g}", M / 10_000) for M in sim.M_GRID]
    for name, m in masses:
        for a, v in bc.items():
            rho_c = (v - m) / (1 - m)
            rows.append(dict(quantity="rho_c", law=name, m_percent=m * 100, a=a,
                             value_percent=rho_c * 100 if rho_c > 0 else ""))
        for H in sim.HORIZONS:
            rows.append(dict(quantity="rare_unseen_prob", law=name, m_percent=m * 100, horizon=H,
                             value_percent=(1 - m) ** H * 100))
    for f, model in zip(sim.RHO_FRAC, sim.MODELS):
        q = f * sim.RHO_MAX
        if q == 0:
            t0 = -(-(1 + sim.GATE + int(nstar[0])) // sim.EVERY) * sim.EVERY
            cross = np.zeros(sim.HMAX + 1)
            cross[t0] = 1.0
        else:
            cross = sim.exact_iid(q, nstar)
        for H in sim.HORIZONS:
            p = float(cross[:H + 1].sum())
            mean = float((np.arange(H + 1) * cross[:H + 1]).sum() / p) if p > 0 else ""
            rows.append(dict(quantity="single_class_decl", model=model, rho_percent=q * 100, horizon=H,
                             value_percent=p * 100, mean_draws=mean, median_draws=median_from(cross, H)))
        print(model, [r["value_percent"] for r in rows[-2:]], flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    sim.save_csv(sim.D / "exact.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    return 0


if __name__ == "__main__":
    sys.exit(main())
