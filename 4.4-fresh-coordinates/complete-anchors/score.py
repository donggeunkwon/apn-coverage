import csv
import gzip
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import groupby
from statistics import mean, median
import numpy as np
from prepare import ANALYSIS, ARM, D, FRESH, H, N, POLICIES, ROOT, expand, make, sha, source_data

LIMITS = (1500000000, 45000000000)
RUNNER_POLICIES = ("R", "K", "fixed27", "dynamic")
ALLOWED = {"fixed27": set("RCGDUN"), "dynamic": set("RCGDUP")}
ESTABLISH_FAIL = {"fixed27": set("DUN"), "dynamic": set("D")}
SUMS = ("old", "old_with_one", "active", "active_y", "active_R", "active_C", "active_G", "rotation_proofs",
        "general_proofs", "promotions", "timeouts", "attempts_exhausted", "no_anchor", "establish_fail",
        "late_first_credit")


@lru_cache(maxsize=None)
def crossing(n, k):
    if n == 0:
        return False
    logs = [(-math.inf if k else n * math.log(1 / .99)),
            (n - k) * math.log(.9975 / .99) + k * math.log(.25),
            (n - k) * math.log(.995 / .99) + k * math.log(.5)]
    if max(logs) < math.log(200) - 1e-9:
        return False
    if max(logs) > math.log(600) + 1e-9:
        return True
    return (400 ** n if k == 0 else 0) + 399 ** (n - k) * 99 ** k + 398 ** (n - k) * 198 ** k >= 600 * 396 ** n


def registered_order(host, trial):
    return [(ARM[(trial + host + i) % 3], RUNNER_POLICIES[2 + (trial + host + j) % 2])
            for i in range(3) for j in range(2)]


def proof_audit(rows, data, refs, policy):
    proved = [r for r in rows if r["action"] in ("C", "G")]
    for s in range(0, len(proved), 512):
        p = proved[s:s + 512]
        x = np.arange(len(p))[:, None]
        source = data[[int(r["t"]) - 1 for r in p]]
        if policy == "fixed27":
            target = refs[[int(r["anchor"]) for r in p]]
        else:
            target = data[[int(r["anchor"]) - 1 for r in p]]
        A, B, C = (expand(np.array([list(bytes.fromhex(r[k])) for r in p], dtype="u1")) for k in "ABC")
        assert np.all(np.sort(A, axis=1) == np.arange(256)) and np.all(np.sort(B, axis=1) == np.arange(256))
        c0 = np.array([int(r["c0"]) for r in p], dtype="u1")[:, None]
        assert np.array_equal(target[x, A], B[x, source] ^ C ^ c0)
    return len(proved)


def score_campaign(host, trial, arm, policy, rows, ends, classes, data, refs, weights):
    total = int(weights.sum())
    mass = total
    seen, drawn, reached, established = set(), set(), set(), set()
    promoted = {}
    n = k = zero = 0
    first = None
    last = 0
    counts = Counter()
    by_draws = {}
    for e in ends:
        by_draws.setdefault(int(e["draws"]), []).append(e)
    graded = []
    for index, r in enumerate(rows):
        t = index + 1
        c = int(classes[index])
        raw = data[index].tobytes()
        dup = raw in seen
        seen.add(raw)
        old = c in drawn
        if not old:
            drawn.add(c)
            mass -= int(weights[c])
        action, anchor = r["action"], int(r["anchor"])
        assert (r["arm"], r["policy"], int(r["t"])) == (arm, policy, t)
        assert action in ALLOWED[policy] and (action == "R") == dup, (t, action)
        was_established = c in established
        y = 1
        if action == "R":
            y = 0
        if action in ("C", "G"):
            if policy == "fixed27":
                assert anchor == c, (t, anchor, c)
                y = int(anchor not in reached)
                reached.add(anchor)
            else:
                assert 0 < anchor < t and promoted.get(anchor) == c, (t, anchor)
                y = 0
            established.add(c)
        else:
            assert anchor == -1, (t, anchor)
        if action == "P":
            assert policy == "dynamic" and not was_established, t
            promoted[t] = c
            established.add(c)
        assert y == int(r["y"]) and (y == 1 or old), (t, y, r["y"])
        if not was_established and action in ESTABLISH_FAIL[policy]:
            counts["establish_fail"] += 1
        if old and not was_established and c in established:
            counts["late_first_credit"] += 1
        active = t > 32 and zero >= 64
        if active:
            n += 1
            k += y
            counts["active_" + (action if not y else "one")] += 1
        zero = 0 if y else zero + 1
        assert (int(r["active"]), int(r["active_n"]), int(r["active_y"])) == (active, n, k), t
        if first is None and t % 16 == 0 and crossing(n, k):
            first = t
        counts["old"] += old
        counts["old_with_one"] += old and y
        counts["score1"] += y
        counts[action] += 1
        counts["work_" + action] += int(r["work_ns"])
        elapsed = int(r["elapsed_ns"])
        assert elapsed >= last
        last = elapsed
        for end in by_draws.get(t, []):
            cap, why = int(end["limit_ns"]), end["reason"]
            assert elapsed <= cap
            if why == "cpu":
                assert t < len(rows) and int(rows[t]["elapsed_ns"]) > cap and first is None
            elif why == "horizon":
                assert t == H and first is None
            else:
                assert why == "crossing" and first == t
            correct = why == "crossing" and mass * 100 <= total
            graded.append(dict(
                host=host, trial=trial, arm=arm, policy=policy, limit_ns=cap, reason=why, draws=t,
                correct=int(correct), false=int(why == "crossing" and not correct), missing_rows=mass,
                drawn_classes=len(drawn), established_classes=len(established), old=counts["old"],
                old_with_one=counts["old_with_one"], active=n, active_y=k, active_R=counts["active_R"],
                active_C=counts["active_C"], active_G=counts["active_G"], y1=counts["score1"],
                rotation_proofs=counts["C"], general_proofs=counts["G"], promotions=counts["P"],
                timeouts=counts["D"], attempts_exhausted=counts["U"], no_anchor=counts["N"],
                establish_fail=counts["establish_fail"], late_first_credit=counts["late_first_credit"],
                general_proof_work_ns=counts["work_G"], actual_cpu_ms=int(end["actual_ns"]) / 1e6))
    graded.sort(key=lambda g: g["limit_ns"])
    assert [g["limit_ns"] for g in graded] == list(LIMITS)
    final = graded[-1]
    assert len(rows) == final["draws"] + (final["reason"] == "cpu")
    proofs = proof_audit(rows, data, refs, policy)
    return dict(graded=graded, proofs=proofs, draws=len(rows),
                sequence=[(r["action"], r["anchor"], r["y"]) for r in rows])


def score_job(host, trial, rows, ends, classes, mats, refs, weights):
    groups = [(key, list(g)) for key, g in groupby(rows, key=lambda r: (r["arm"], r["policy"]))]
    assert [key for key, _ in groups] == registered_order(host, trial), [key for key, _ in groups]
    assert len(ends) == len(groups) * len(LIMITS)
    results = {}
    for (arm, policy), g in groups:
        mine = [e for e in ends if (e["arm"], e["policy"]) == (arm, policy)]
        assert len(mine) == len(LIMITS)
        assert all((int(e["host"]), int(e["trial"])) == (host, trial) for e in mine)
        results[arm, policy] = score_campaign(host, trial, arm, policy, g, mine, classes,
                                              mats[ARM.index(arm)], refs, weights)
    return results


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (D / name).open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mcnemar(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def middle(values, digits):
    return (round(mean(values), digits), round(median(values), digits)) if values else ("", "")


def summarize(graded):
    out = []
    key = lambda g: (ARM.index(g["arm"]), g["limit_ns"], POLICIES.index(g["policy"]))
    for (a, limit, p), grp in groupby(sorted(graded, key=key), key):
        rs = list(grp)
        dec = [g for g in rs if g["reason"] == "crossing"]
        old = sum(g["old"] for g in rs)
        proofs = sum(g["general_proofs"] for g in rs)
        dmean, dmed = middle([g["draws"] for g in dec], 2)
        cmean, cmed = middle([g["actual_cpu_ms"] for g in dec], 3)
        out.append(dict(
            arm=ARM[a], policy=POLICIES[p], limit_s=limit / 1e9, streams=len(rs),
            correct=sum(g["correct"] for g in rs), false=sum(g["false"] for g in rs),
            cpu=sum(g["reason"] == "cpu" for g in rs), horizon=sum(g["reason"] == "horizon" for g in rs),
            mean_draws=round(mean(g["draws"] for g in rs), 2), mean_cpu_ms=round(mean(g["actual_cpu_ms"] for g in rs), 3),
            declared=len(dec), declared_mean_draws=dmean, declared_median_draws=dmed,
            declared_mean_cpu_ms=cmean, declared_median_cpu_ms=cmed,
            old_with_one_fraction=round(sum(g["old_with_one"] for g in rs) / old, 8) if old else "",
            mean_general_proof_ms=round(sum(g["general_proof_work_ns"] for g in rs) / proofs / 1e6, 4) if proofs else "",
            **{name: sum(g[name] for g in rs) for name in SUMS}))
    return out


def pair(graded, sequences):
    index = {(g["host"], g["trial"], g["arm"], g["policy"], g["limit_ns"]): g for g in graded}
    rows, summary = [], []
    for arm in ARM:
        scores = {(h, t): [[y for _, _, y in sequences[h, t, arm, p]] for p in POLICIES]
                  for h in (1, 2) for t in range(N)}
        for limit in LIMITS:
            block = []
            for host in (1, 2):
                for trial in range(N):
                    row = dict(arm=arm, limit_s=limit / 1e9, host=host, trial=trial)
                    for p in POLICIES:
                        g = index[host, trial, arm, p, limit]
                        row.update({f"{p}_{name}": g[name] for name in ("reason", "draws", "correct", "false")})
                        row[f"{p}_cpu_ms"] = g["actual_cpu_ms"]
                    row["same_score_sequence"] = int(scores[host, trial][0] == scores[host, trial][1])
                    block.append(row)
            rows.extend(block)
            fc = [r["fixed27_correct"] for r in block]
            dc = [r["dynamic_correct"] for r in block]
            both = sum(f and d for f, d in zip(fc, dc))
            fo = sum(f and not d for f, d in zip(fc, dc))
            do = sum(d and not f for f, d in zip(fc, dc))
            dec = [r for r in block if r["fixed27_reason"] == r["dynamic_reason"] == "crossing"]
            dd = [r["fixed27_draws"] - r["dynamic_draws"] for r in dec]
            dmean, dmed = middle(dd, 2)
            cmean, cmed = middle([r["fixed27_cpu_ms"] - r["dynamic_cpu_ms"] for r in dec], 3)
            summary.append(dict(
                arm=arm, limit_s=limit / 1e9, pairs=len(block), fixed27_correct=sum(fc), dynamic_correct=sum(dc),
                both_correct=both, fixed27_only=fo, dynamic_only=do, neither=len(block) - both - fo - do,
                mcnemar_exact_p=round(mcnemar(fo, do), 6), both_declared=len(dec),
                mean_draw_diff=dmean, median_draw_diff=dmed, mean_cpu_diff_ms=cmean, median_cpu_diff_ms=cmed,
                fixed27_fewer_draws=sum(x < 0 for x in dd), dynamic_fewer_draws=sum(x > 0 for x in dd),
                equal_draws=sum(x == 0 for x in dd), same_score_sequences=sum(r["same_score_sequence"] for r in block)))
    return rows, summary


def replicate(graded, sequences):
    table5 = {(int(r["host"]), int(r["trial"]), r["arm"], int(r["limit_ns"])): r
              for r in read_csv(FRESH / "graded_endpoints.csv") if r["policy"] == "dynamic"}
    assert len(table5) == 2 * N * len(ARM) * len(LIMITS)
    old = {}
    for host in (1, 2):
        for trial in range(N):
            rows = [r for r in read_csv(FRESH / f"server{host}_trace-{trial}.csv.gz") if r["policy"] == "dynamic"]
            for arm, g in groupby(rows, key=lambda r: r["arm"]):
                old[host, trial, arm] = [(r["action"], r["anchor"], r["y"]) for r in g]
    out = []
    for g in graded:
        if g["policy"] != "dynamic":
            continue
        key = (g["host"], g["trial"], g["arm"])
        t5 = table5[key + (g["limit_ns"],)]
        a, b = old[key], sequences[key + ("dynamic",)]
        diff = next((i + 1 for i, (u, v) in enumerate(zip(a, b)) if u != v), None)
        if diff is None and len(a) != len(b):
            diff = min(len(a), len(b)) + 1
        before = (t5["reason"], int(t5["draws"]), int(t5["correct"]), int(t5["false"]))
        after = (g["reason"], g["draws"], g["correct"], g["false"])
        out.append(dict(
            host=g["host"], trial=g["trial"], arm=g["arm"], limit_s=g["limit_ns"] / 1e9,
            table5_reason=before[0], table5_draws=before[1], table5_correct=before[2], table5_false=before[3],
            table5_cpu_ms=float(t5["actual_cpu_ms"]), rerun_reason=after[0], rerun_draws=after[1],
            rerun_correct=after[2], rerun_false=after[3], rerun_cpu_ms=g["actual_cpu_ms"],
            same_endpoint=int(before == after), first_divergent_draw=diff if diff else "",
            table5_ledger_rows=len(a), rerun_ledger_rows=len(b)))
    return out


def check_registration(manifest):
    for rel, digest in manifest["read_only_sources_sha256"].items():
        if not rel.endswith((".md", ".py", ".cpp", ".hpp", ".sh")):
            assert sha((ROOT / rel).read_bytes()) == digest, rel


def main():
    ref, weights = source_data()
    manifest = json.loads((D / "input_manifest.json").read_text())
    check_registration(manifest)
    graded, sequences = [], {}
    proofs = draws = 0
    for host in (1, 2):
        meta = (D / f"server{host}_metadata.txt").read_text()
        assert meta.splitlines()[0] == f"server{host}"
        for name, digest in manifest["hosts"][str(host)].items():
            assert f"{digest}  {name}" in meta, (host, name)
        for trial in range(N):
            classes, mats = make(host, trial, ref, weights)
            for arm, tab in zip(ARM, mats):
                assert sha(tab.tobytes()) == manifest["hosts"][str(host)][f"{arm}-{trial}.bin"]
            assert sha(classes.tobytes()) == manifest["local_oracle_sha256"][f"oracle-{host}-{trial}.bin"]
            rows = read_csv(D / f"server{host}_trace-{trial}.csv.gz")
            ends = read_csv(D / f"server{host}_end-{trial}.csv")
            for (arm, policy), res in score_job(host, trial, rows, ends, classes, mats, ref, weights).items():
                graded.extend(res["graded"])
                proofs += res["proofs"]
                draws += res["draws"]
                sequences[host, trial, arm, policy] = res["sequence"]
    assert len(graded) == 2 * N * len(ARM) * len(POLICIES) * len(LIMITS)
    save("graded_endpoints.csv", graded)
    summary = summarize(graded)
    save("summary.csv", summary)
    paired, paired_summary = pair(graded, sequences)
    save("paired.csv", paired)
    save("paired_summary.csv", paired_summary)
    replication = replicate(graded, sequences)
    save("replication.csv", replication)
    print(f"Checked {draws} server decisions, {proofs} witnesses ({proofs * 256} input identities), "
          f"{len(graded)} budget endpoints.")
    p = next(s for s in paired_summary if (s["arm"], s["limit_s"]) == ("full", 45.0))
    print(f"PRIMARY full arm, 45 s: fixed27 {p['fixed27_correct']}/16, dynamic {p['dynamic_correct']}/16; "
          f"both {p['both_correct']}, fixed27 only {p['fixed27_only']}, dynamic only {p['dynamic_only']}, "
          f"neither {p['neither']}; exact McNemar p = {p['mcnemar_exact_p']}")
    print("arm policy limit_s correct false cpu horizon mean_draws mean_cpu_ms old_with_one_fraction "
          "establish_fail late_first_credit")
    for s in summary:
        print(s["arm"], s["policy"], s["limit_s"], s["correct"], s["false"], s["cpu"], s["horizon"], s["mean_draws"],
              s["mean_cpu_ms"], s["old_with_one_fraction"], s["establish_fail"], s["late_first_credit"])
    same = sum(r["same_endpoint"] for r in replication)
    print(f"Replication of Table 5 dynamic: {same}/{len(replication)} identical endpoints")
    for r in replication:
        if not r["same_endpoint"]:
            print("  differs:", r["host"], r["trial"], r["arm"], r["limit_s"], r["table5_reason"], r["table5_draws"],
                  "->", r["rerun_reason"], r["rerun_draws"], "first divergent draw", r["first_divergent_draw"])


if __name__ == "__main__":
    main()
