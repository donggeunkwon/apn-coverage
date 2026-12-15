import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S

P = S.P


def rank_and_kernel(rows, m):
    pivots = []
    for row in rows:
        for pr, pb in pivots:
            if row >> pb & 1:
                row ^= pr
        if row:
            pivots.append((row, row.bit_length() - 1))
    kernel = [x for x in range(1, 1 << m)
              if all((bin(r & x).count("1") & 1) == 0 for r in rows)]
    basis = []
    span = {0}
    for x in kernel:
        if x not in span:
            basis.append(x)
            span |= {s ^ x for s in span}
    return len(pivots), basis


def components(f, m):
    f = [int(v) for v in f]
    units = [1 << i for i in range(m)]
    polar = [[f[a ^ b] ^ f[a] ^ f[b] ^ f[0] for b in units] for a in units]
    out = {}
    for w in range(1, 1 << m):
        rows = [sum(((bin(w & polar[i][j]).count("1") & 1) << j) for j in range(m)) for i in range(m)]
        rank, basis = rank_and_kernel(rows, m)
        assert len(basis) == m - rank
        out[w] = (m - rank, basis)
    return out


def predicted(f, m):
    size = 1 << m
    par = P.parity_table(size).astype(bool)
    comp = components(f, m)
    masks = np.arange(1, size)
    r = np.array([comp[w][0] for w in masks])
    inside = np.zeros((size - 1, size - 1), dtype=bool)
    for w in masks:
        basis = comp[int(w)][1]
        inside[w - 1] = np.all([~par[np.array(masks) & v] for v in basis], axis=0) if basis else True
    killer = (r[:, None] >= 4) | ((r[:, None] == 2) & inside)
    perp = ~par[masks[None, :] & masks[:, None]]
    violations = perp.astype(np.int64) @ killer.astype(np.int64)
    ok = (violations == 0).T
    beta_high = np.any(perp & (r[None, :] >= 4), axis=1)
    return ok, r, beta_high, violations


def trim_radical_dims(t, n):
    t = [int(v) for v in t]
    units = [1 << i for i in range(n)]
    polar = [[t[a ^ b] ^ t[a] ^ t[b] ^ t[0] for b in units] for a in units]
    dims = []
    for v in range(1, 1 << n):
        rows = [sum(((bin(v & polar[i][j]).count("1") & 1) << j) for j in range(n)) for i in range(n)]
        rank, _ = rank_and_kernel(rows, n)
        dims.append(n - rank)
    return dims


def main():
    out = {"status": "post-hoc diagnostic, decided after the 8->7 enumeration returned 0 APN trims",
           "criterion": "trim (alpha, beta) APN iff every nonzero w with w.beta = 0 has r_w = 0, "
                        "or r_w = 2 with radical R_w not inside H_alpha"}

    six = P.load_catalog(6)
    p6, a6, b6, _ = S.enumerate_numpy(six, 6)
    direct = set(zip(p6.tolist(), a6.tolist(), b6.tolist()))
    crit = set()
    for k, f in enumerate(six):
        ok, *_ = predicted(f, 6)
        crit |= {(k, int(a) + 1, int(b) + 1) for a, b in np.argwhere(ok)}
    out["control_6_to_5"] = {"proposals": 13 * 63 * 63, "direct_apn": len(direct), "criterion_apn": len(crit),
                             "identical_sets": direct == crit}
    if direct != crit:
        raise SystemExit("criterion disagrees with the direct test on 6->5 trims")

    raw = S.REFS.read_bytes()
    assert S.sha(raw) == S.REFS_SHA
    parents = np.frombuffer(raw, dtype=np.uint8).reshape(27, 256)
    phi, q = S.charts(8)
    rng = np.random.default_rng(np.random.SeedSequence([20261213, 87]))
    rows = []
    total = 0
    histogram = Counter()
    sampled = 0
    for k, f in enumerate(parents):
        ok, r, beta_high, violations = predicted(f, 8)
        total += int(ok.sum())
        histogram.update(violations.ravel().tolist())
        dist = Counter(r.tolist())
        for ai, bi in zip(rng.integers(255, size=100), rng.integers(255, size=100)):
            table = q[bi][f.astype(np.int64)[phi[ai]]]
            dims = trim_radical_dims(table, 7)
            if any(d % 2 == 0 for d in dims) or sum(d >= 3 for d in dims) != violations[bi, ai]:
                raise SystemExit(f"direct radical count disagrees: parent {k}, alpha {ai + 1}, beta {bi + 1}")
            sampled += 1
        rows.append({"parent_qam_class": k,
                     "components_by_radical_dim": {str(d): dist[d] for d in sorted(dist)},
                     "criterion_apn_trims": int(ok.sum()),
                     "betas_blocked_by_radical_dim_ge_4": int(beta_high.sum()),
                     "min_offending_components_per_trim": int(violations.min())})
    out["qam_8_to_7"] = {"proposals": 27 * 255 * 255, "criterion_apn_trims": total,
                         "offending_components_per_trim_histogram": {str(v): c for v, c in sorted(histogram.items())},
                         "direct_sample_checked_trims": sampled,
                         "sample_seed": [20261213, 87], "parents": rows}
    if total != 0:
        raise SystemExit("criterion predicts APN trims that the enumeration did not find")
    (HERE / "obstruction.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"control_6_to_5": out["control_6_to_5"], "criterion_apn_trims_8_to_7": total}, indent=2))
    for row in rows:
        print(row["parent_qam_class"], row["components_by_radical_dim"], row["betas_blocked_by_radical_dim_ge_4"],
              row["min_offending_components_per_trim"])
    print("histogram", out["qam_8_to_7"]["offending_components_per_trim_histogram"], "sampled", sampled)


if __name__ == "__main__":
    main()
