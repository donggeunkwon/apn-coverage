import sys

sys.dont_write_bytecode = True

import csv

import numpy as np

import prepare
from prepare import CLASSES, D, EXPECTATION_SEED, H, TOTAL, WEIGHTS
from score import ideal

STREAMS = 20000
CHUNK = 2000
EXACT = 200
LOG0, LOG1, LOG2 = np.log(1 / .99), np.log(.9975 / .99), np.log(.995 / .99)


def simulate_chunk(units, classes, n_units, weights):
    s = len(units)
    rows = np.arange(s)
    seen_u = np.zeros((s, n_units), bool)
    seen_c = np.zeros((s, 14), bool)
    unseen = np.full(s, TOTAL, np.int64)
    alive0 = np.ones(s, bool)
    l0, l1, l2 = np.zeros(s), np.zeros(s), np.zeros(s)
    zero = np.zeros(s, np.int64)
    done = np.zeros(s, bool)
    when = np.full(s, H)
    at_unseen = np.zeros(s, np.int64)
    at_flags = np.zeros((s, 3), bool)
    for t in range(1, H + 1):
        u, c = units[:, t - 1], classes[:, t - 1]
        y = ~seen_u[rows, u]
        seen_u[rows, u] = True
        new_c = ~seen_c[rows, c]
        unseen -= np.where(new_c, weights[c], 0)
        seen_c[rows, c] = True
        active = (t > 32) & (zero >= 64) & ~done
        z, o = active & ~y, active & y
        l0[z] += LOG0
        l1[z] += LOG1
        l2[z] += LOG2
        alive0[o] = False
        l1[o] += np.log(.25)
        l2[o] += np.log(.5)
        zero = np.where(y, 0, zero + 1)
        if t % 16 == 0:
            cap = np.where(alive0, np.exp(l0), 0) + np.exp(l1) + np.exp(l2)
            hit = ~done & (cap >= 600)
            when[hit] = t
            at_unseen[hit] = unseen[hit]
            at_flags[hit] = ~seen_c[hit][:, [2, 10, 13]]
            done |= hit
            if done.all():
                break
    at_unseen[~done] = unseen[~done]
    at_flags[~done] = ~seen_c[~done][:, [2, 10, 13]]
    return done, when, at_unseen, at_flags


def main():
    assert sys.flags.dont_write_bytecode, "run as python -B"
    g = prepare.generator()
    cls = g["classes"].astype(np.int64)
    _, tid = np.unique(g["tables"], axis=0, return_inverse=True)
    tid = tid.ravel()
    weights = np.array([0] + [WEIGHTS[c] for c in CLASSES], np.int64)
    out = []
    for rule in ("all_classes", "bytes_only"):
        res = []
        for chunk in range(STREAMS // CHUNK):
            rng = np.random.default_rng(np.random.SeedSequence([EXPECTATION_SEED, chunk]))
            k = rng.integers(TOTAL, size=(CHUNK, H))
            classes = cls[k]
            units, n_units = (classes, 14) if rule == "all_classes" else (tid[k], int(tid.max()) + 1)
            done, when, unseen, flags = simulate_chunk(units, classes, n_units, weights)
            if chunk == 0:
                for i in range(EXACT):
                    u = classes[i].tolist() if rule == "all_classes" else tid[k[i]].tolist()
                    exact = ideal(classes[i], u, H)
                    assert (exact["reason"] == "crossing") == bool(done[i]) and exact["draws"] == int(when[i]), (rule, i)
                    assert exact["unseen_weight"] == int(unseen[i]), (rule, i)
            res.append((done, when, unseen, flags))
        done, when, unseen, flags = (np.concatenate([r[j] for r in res]) for j in range(4))
        correct = done & (unseen * 100 <= TOTAL)
        false = done & ~correct
        dw = when[done]
        out.append(dict(rule=rule, condition="gen and fresh" if rule == "all_classes" else "gen", streams=STREAMS,
                        declare=round(float(done.mean()), 5), correct=round(float(correct.mean()), 5),
                        false=round(float(false.mean()), 6),
                        p_all_16_correct=round(float(correct.mean()) ** 16, 4),
                        declaration_draw_p10=int(np.quantile(dw, .1)) if done.any() else "",
                        declaration_draw_median=int(np.median(dw)) if done.any() else "",
                        declaration_draw_p90=int(np.quantile(dw, .9)) if done.any() else "",
                        declare_by_2048=round(float((done & (when <= 2048)).mean()), 5),
                        correct_with_rare_unseen=round(float((correct & (unseen > 0)).mean()), 5),
                        correct_with_c2_unseen=round(float((correct & flags[:, 0]).mean()), 5),
                        correct_with_c10_unseen=round(float((correct & flags[:, 1]).mean()), 5),
                        mean_unseen_mass_pct_at_declaration=round(float(100 * unseen[done].mean() / TOTAL), 5)
                        if done.any() else "",
                        exact_check_streams=EXACT, seed=EXPECTATION_SEED))
    with (D / "expectations.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
