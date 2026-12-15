import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean, median
import numpy as np
from prepare import ARM, D, FRESH, JOBS, N, sha
from score import read_csv, save

POSTHOC = JOBS / "posthoc"
CLASSES = (15, 24)
CEILING_NS = 32_000_000
LIMIT_45 = "45000000000"
FLAGS = ["-std=c++20", "-O3", "-DNDEBUG", "-march=native"] + (["-mno-avx", "-static"] if os.name == "nt" else [])


def load_inputs(manifest):
    labels, full = {}, {}
    for h in (1, 2):
        for t in range(N):
            name = f"oracle-{h}-{t}.bin"
            data = (JOBS / name).read_bytes()
            assert sha(data) == manifest["local_oracle_sha256"][name], name
            labels[h, t] = np.frombuffer(data, dtype=np.uint8)
            data = (JOBS / f"host{h}" / f"full-{t}.bin").read_bytes()
            assert sha(data) == manifest["hosts"][str(h)][f"full-{t}.bin"], (h, t)
            full[h, t] = np.frombuffer(data, dtype=np.uint8).reshape(-1, 256)
    return labels, full


def admitted_ledgers(graded):
    cut = {(g["host"], g["trial"], g["arm"], g["policy"]): int(g["draws"]) for g in graded if g["limit_ns"] == LIMIT_45}
    out = {}
    for h in (1, 2):
        for t in range(N):
            rows = read_csv(D / f"server{h}_trace-{t}.csv.gz")
            for (arm, policy), g in groupby(rows, key=lambda r: (r["arm"], r["policy"])):
                limit = cut[str(h), str(t), arm, policy]
                out[h, t, arm, policy] = [r for r in g if int(r["t"]) <= limit]
    return out


def timeout_audit(ledgers, labels):
    cost = defaultdict(list)
    for (h, t, arm, policy), rows in ledgers.items():
        if arm != "full":
            continue
        for r in rows:
            if r["action"] in ("G", "D"):
                c = int(labels[h, t][int(r["t"]) - 1])
                cost[h, t, policy, c].append((r["action"], int(r["work_ns"])))
    out = []
    for (h, t, policy, c), items in sorted(cost.items()):
        proofs = [w for a, w in items if a == "G"]
        here = [w if a == "G" else CEILING_NS for a, w in items]
        other = [w if a == "G" else CEILING_NS for (hh, tt, pp, cc), v in cost.items()
                 if pp == policy and cc == c and (hh, tt) != (h, t) for a, w in v]
        out.append(dict(host=h, trial=t, policy=policy, cls=c, general_proofs=len(proofs),
                        timeouts=len(items) - len(proofs),
                        mean_proof_ms=round(mean(proofs) / 1e6, 4) if proofs else "",
                        mean_candidate_ms_d32=round(mean(here) / 1e6, 4),
                        other_streams_mean_candidate_ms_d32=round(mean(other) / 1e6, 4) if other else "",
                        ratio=round(mean(here) / mean(other), 4) if other else ""))
    return out


def attempts_audit(ledgers, labels, full):
    jobs = []
    for h in (1, 2):
        for t in range(N):
            for r in ledgers[h, t, "full", "fixed27"]:
                i = int(r["t"])
                c = int(labels[h, t][i - 1])
                if c in CLASSES and r["action"] in ("G", "D"):
                    jobs.append((h, t, i, c, r["action"], int(r["work_ns"])))
    POSTHOC.mkdir(parents=True, exist_ok=True)
    with (POSTHOC / "jobs.bin").open("wb") as f:
        for h, t, i, c, _, _ in jobs:
            f.write(bytes([c]) + full[h, t][i - 1].tobytes())
    headers = JOBS / "host1"
    exe = POSTHOC / ("posthoc_attempts.exe" if os.name == "nt" else "posthoc_attempts")
    subprocess.run(["g++", *FLAGS, "-I", str(headers), str(D / "posthoc_attempts.cpp"), "-o", str(exe)], check=True)
    res = subprocess.run([str(exe), str(headers / "references.bin"), str(POSTHOC / "jobs.bin")],
                         check=True, capture_output=True, text=True)
    lines = res.stdout.splitlines()
    assert lines[0] == "job,anchor,attempts,outcome" and len(lines) == len(jobs) + 1
    out = []
    for (h, t, i, c, action, work), line in zip(jobs, lines[1:]):
        job, anchor, attempts, outcome = line.split(",")
        assert int(anchor) == c
        out.append(dict(host=h, trial=t, t=i, cls=c, server_action=action, server_work_ms=round(work / 1e6, 4),
                        attempts=int(attempts), local_outcome=outcome,
                        server_ns_per_attempt=round(work / int(attempts), 1) if action == "G" else ""))
    return out


def describe_attempts(rows):
    for c in CLASSES:
        mine = [r for r in rows if r["cls"] == c]
        hit = {(r["host"], r["trial"]) for r in mine if r["server_action"] == "D"}
        for label, group in (("campaigns with timeouts " + str(sorted(hit)), [r for r in mine if (r["host"], r["trial"]) in hit]),
                             ("other campaigns", [r for r in mine if (r["host"], r["trial"]) not in hit])):
            att = [r["attempts"] for r in group]
            g = [r for r in group if r["server_action"] == "G"]
            d = [r["attempts"] for r in group if r["server_action"] == "D"]
            pooled = sum(r["server_work_ms"] for r in g) * 1e6 / sum(r["attempts"] for r in g)
            big = [r["server_ns_per_attempt"] for r in g if r["attempts"] >= 1000]
            print(f"class {c}, {label}: draws {len(group)} (G {len(g)}, D {len(d)}); attempts mean {mean(att):.0f}, "
                  f"median {median(att):.0f}, p90 {np.percentile(att, 90):.0f}, max {max(att)}; local outcomes "
                  f"{dict(Counter(r['local_outcome'] for r in group))}; server CPU per attempt on G: pooled {pooled:.0f} ns, "
                  f"median over G with >=1000 attempts {median(big) if big else float('nan'):.0f} ns")
            if d:
                print(f"    timed-out draws: attempts median {median(d):.0f}, min {min(d)}, max {max(d)}")


def action_counts(ledgers):
    total = defaultdict(Counter)
    for (h, t, arm, policy), rows in ledgers.items():
        total[arm, policy].update(r["action"] for r in rows)
    for arm in ARM:
        for policy in ("fixed27", "dynamic"):
            print(f"{arm} {policy} (admitted 45 s prefixes): " + " ".join(f"{a}={total[arm, policy][a]}" for a in "RCGPDUN"))


def divergences():
    rep = [r for r in read_csv(D / "replication.csv") if r["first_divergent_draw"] and r["limit_s"] == "45.0"]
    for r in rep:
        h, t, arm, i = int(r["host"]), int(r["trial"]), r["arm"], int(r["first_divergent_draw"])
        old = [x for x in read_csv(FRESH / f"server{h}_trace-{t}.csv.gz") if (x["arm"], x["policy"]) == (arm, "dynamic")]
        new = [x for x in read_csv(D / f"server{h}_trace-{t}.csv.gz") if (x["arm"], x["policy"]) == (arm, "dynamic")]
        a, b = old[i - 1], new[i - 1]
        print(f"server{h} trial {t} {arm}: first divergent draw {i}: Table 5 {a['action']} anchor {a['anchor']} y {a['y']} "
              f"({int(a['work_ns']) / 1e6:.1f} ms) -> rerun {b['action']} anchor {b['anchor']} y {b['y']} "
              f"({int(b['work_ns']) / 1e6:.1f} ms); 45 s endpoint {r['table5_reason']} {r['table5_draws']} -> "
              f"{r['rerun_reason']} {r['rerun_draws']}")


def main():
    assert sys.flags.dont_write_bytecode, "run as python -B"
    manifest = json.loads((D / "input_manifest.json").read_text())
    labels, full = load_inputs(manifest)
    graded = read_csv(D / "graded_endpoints.csv")
    ledgers = admitted_ledgers(graded)
    audit = timeout_audit(ledgers, labels)
    save("timeout_audit.csv", audit)
    for policy in ("fixed27", "dynamic"):
        hit = [r for r in audit if r["policy"] == policy and r["timeouts"]]
        print(f"{policy}: {sum(r['timeouts'] for r in hit)} timeouts in {len({(r['host'], r['trial']) for r in hit})} campaigns: "
              + "; ".join(f"s{r['host']}t{r['trial']} class {r['cls']} D={r['timeouts']} ratio={r['ratio']}" for r in hit))
    for h, t in ((1, 2), (1, 7)):
        rows = [r for r in audit if (r["host"], r["trial"], r["policy"]) == (h, t, "fixed27") and r["ratio"] != ""
                and r["general_proofs"] + r["timeouts"] >= 20]
        top = max(rows, key=lambda r: r["ratio"])
        rest = sorted(r["ratio"] for r in rows if r is not top)
        print(f"server{h} trial {t} fixed27: class {top['cls']} ratio {top['ratio']}; other classes (>=20 draws) "
              f"ratio range {rest[0]}-{rest[-1]}, median {median(rest)}")
    attempts = attempts_audit(ledgers, labels, full)
    save("attempts_audit.csv", attempts)
    describe_attempts(attempts)
    action_counts(ledgers)
    divergences()


if __name__ == "__main__":
    main()
