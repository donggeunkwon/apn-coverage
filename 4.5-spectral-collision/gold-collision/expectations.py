import csv
import sys

import numpy as np

from prepare import D, G_PER_256, H, LAWS
from score import ideal

SEED = 2026121397
STREAMS = 20000
EXACT = 200
LOG0, LOG1, LOG2 = np.log(1 / .99), np.log(.9975 / .99), np.log(.995 / .99)


def simulate(law, kind):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, law]))
    g = G_PER_256[law]
    is_g = rng.integers(256, size=(STREAMS, H)) < g
    first = is_g[:, 0].copy()
    seen_f = np.zeros(STREAMS, bool)
    seen_g = np.zeros(STREAMS, bool)
    alive0 = np.ones(STREAMS, bool)
    l0 = np.zeros(STREAMS)
    l1 = np.zeros(STREAMS)
    l2 = np.zeros(STREAMS)
    zero = np.zeros(STREAMS, np.int64)
    done = np.zeros(STREAMS, bool)
    when = np.full(STREAMS, H)
    unseen = np.zeros(STREAMS, np.int64)
    for t in range(1, H + 1):
        c = is_g[:, t - 1]
        new = np.where(c, ~seen_g, ~seen_f)
        seen_g |= c
        seen_f |= ~c
        y = new if kind == "all_classes" else ~((t > 1) & (c == first))
        active = (t > 32) & (zero >= 64) & ~done
        z = active & ~y
        o = active & y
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
            unseen[hit] = (~seen_f[hit]) * (256 - g) + (~seen_g[hit]) * g
            done |= hit
    correct = done & (unseen * 100 <= 256)
    false = done & ~correct
    for i in range(EXACT):
        exact = ideal(is_g[i].astype(np.uint8), law, H, kind)
        assert (exact["reason"] == "crossing") == bool(done[i]) and exact["draws"] == int(when[i]), (law, kind, i)
        assert exact["correct"] == int(correct[i])
    return dict(law=LAWS[law], p=f"{g}/256", rule=kind, streams=STREAMS, declare=round(float(done.mean()), 5),
                correct=round(float(correct.mean()), 5), false=round(float(false.mean()), 6),
                median_declaration_draw=int(np.median(when[done])) if done.any() else "",
                g_first=round(float(first.mean()), 5), exact_check_streams=EXACT)


def main():
    assert sys.flags.dont_write_bytecode, "run as python -B"
    rows = [simulate(law, kind) for law in range(len(LAWS)) for kind in ("all_classes", "first_class_only")]
    with (D / "expectations.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
