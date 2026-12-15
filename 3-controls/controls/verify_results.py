import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def one_draw_dp(p):
    eps, alpha, horizon = .01, .005, 3744
    q = (0., eps/4, eps/2)
    zero = [(1-a)/(1-eps) for a in q]
    one = [a/eps for a in q]

    def hit(n,k):
        return sum(z**(n-k)*v**k for z,v in zip(zero,one)) >= 3/alpha

    highest = 0
    while hit(horizon, highest+1):
        highest += 1
    states = [1.] + [0.]*highest
    crossed = []
    for n in range(1,horizon+1):
        for k in range(highest,0,-1):
            states[k] = states[k]*(1-p) + states[k-1]*p
        states[0] *= 1-p
        if n%16:
            continue
        for k in range(min(highest,n)+1):
            if hit(n,k):
                crossed.append((n,states[k]))
                states[k] = 0.
    total = math.fsum(v for _,v in crossed)
    mean = sum(n*v for n,v in crossed) + horizon*(1-total)
    return total, mean


def main():
    info = json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))
    ledger = ROOT/"campaigns.csv"
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == info["runtime"]["ledger_sha256"]
    assert info["runtime"]["host"] == "server1"
    counts = defaultdict(Counter)
    ids = defaultdict(set)
    charge = Counter()
    with ledger.open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            k = (r["generator"],r["method"])
            i = int(r["campaign"])
            assert i not in ids[k]
            ids[k].add(i)
            counts[k][r["outcome"]] += 1
            charge[k] += int(r["charged_draws"])
    for gen, methods in info["simulation"].items():
        for method,row in methods.items():
            key = (gen,method)
            assert ids[key] == set(range(1024))
            assert all(counts[key][label]==row[label] for label in ("false","correct","abstained"))
            assert row["mean_charged"] == charge[key]/1024
    controls = info["sequential"]["fixed_eight"] + [info["sequential"]["fixed_gold_false"]]
    for row in controls:
        crossing, mean = one_draw_dp(row["upper_label_mass"])
        assert abs(crossing-row["finite_horizon_crossing"]) < 1e-12
        assert abs(mean-row["capped_mean"]) < 1e-8
    print("All 8192 campaign records, the ledger hash and 5 independent recursions passed.")


if __name__ == "__main__":
    main()
