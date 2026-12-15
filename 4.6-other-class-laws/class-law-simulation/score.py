import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sim


def one(index: int) -> dict:
    law = sim.laws()[index]
    stored = np.load(sim.TMP / f"campaigns-L{index:02d}.npz")
    total = int(law["w"].sum())
    counts = {}
    mism = bands = 0
    lit = {m: ([], []) for m in sim.MODELS}
    for c in range(sim.N_LAW // sim.CHUNK):
        s = sim.sample(law, sim.CHUNK, sim.ENDPOINT, c)
        for m, f in zip(sim.MODELS, sim.RHO_FRAC):
            T, U, band = sim.literal(s["disc"], s["wd"], sim.kept_unresolved(s, f), s["total"])
            bands += band
            lit[m][0].append(T)
            lit[m][1].append(U)
    for m in sim.MODELS:
        T, U = np.concatenate(lit[m][0]), np.concatenate(lit[m][1])
        ST, SU = stored[f"{m}_T"], stored[f"{m}_U"]
        mism += int(((T != ST) | (U != SU)).sum())
        for H in sim.HORIZONS:
            dec = (T > 0) & (T <= H)
            false = dec & (U * 100 > total)
            counts[(m, H)] = dict(declarations=int(dec.sum()), false=int(false.sum()),
                                  correct=int((dec & ~false).sum()),
                                  correct_unseen_positive=int((dec & ~false & (U > 0)).sum()))
    return dict(index=index, name=law["name"], mismatches=mism, band=bands, counts=counts)


def main() -> int:
    start = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(one, range(39)))
    with (sim.D / "sensitivity.csv").open(newline="") as f:
        table = {(r["law"], r["model"], int(r["horizon"])): r for r in csv.DictReader(f)}
    rows = []
    bad = 0
    for o in out:
        agree = all(int(table[(f"L{o['index']:02d}", m, H)][k]) == v
                    for (m, H), d in o["counts"].items() for k, v in d.items())
        bad += o["mismatches"] + (not agree)
        rows.append(dict(law=f"L{o['index']:02d}", name=o["name"], campaigns_x_models=sim.N_LAW * len(sim.MODELS),
                         draws_stepped=sim.N_LAW * len(sim.MODELS) * sim.HMAX, campaign_mismatches=o["mismatches"],
                         boundary_band_cases=o["band"], table_counts_agree=agree))
    sim.save_csv(sim.D / "score_check.csv", rows)
    print(f"{sum(r['draws_stepped'] for r in rows)} draws stepped, mismatching campaigns "
          f"{sum(r['campaign_mismatches'] for r in rows)}, band cases {sum(r['boundary_band_cases'] for r in rows)}, "
          f"tables agree {all(r['table_counts_agree'] for r in rows)}, {time.time() - start:.0f}s")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
