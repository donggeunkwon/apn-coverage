import csv
import gzip
import io
import json
import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean, median

import numpy as np

import prepare
from prepare import D, G_PER_256, H, HOSTS, JOBS, LAWS, MAX_REFS, NB, P, POLICIES, TRIALS, make, sha, weights

TOTAL = 256
CAND_NS = 32000000
CAP = 262144
ARMS = ("L2", "L16", "L256")
RULES = {"S": dict(td=False, promote=True, archive=False, cap=1),
         "M": dict(td=False, promote=True, archive=True, cap=MAX_REFS),
         "T": dict(td=True, promote=True, archive=False, cap=1),
         "F": dict(td=False, promote=False, archive=False, cap=1)}
PAIRS = (("S", "M"), ("T", "S"), ("T", "M"))


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


@lru_cache(maxsize=None)
def crossing(n, k):
    if n == 0:
        return False
    vals = [(-math.inf if k else n * math.log(1 / .99)),
            (n - k) * math.log(.9975 / .99) + k * math.log(.25),
            (n - k) * math.log(.995 / .99) + k * math.log(.5)]
    if max(vals) < math.log(200) - 1e-9:
        return False
    if max(vals) > math.log(600) + 1e-9:
        return True
    return (400 ** n if k == 0 else 0) + 399 ** (n - k) * 99 ** k + 398 ** (n - k) * 198 ** k >= 600 * 396 ** n


def read_csv(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("ascii"))))


def ints(text):
    return [int(v) for v in text.split("|")] if text else []


def check_witnesses(sources, targets, rows):
    if not rows:
        return 0
    cols = {k: np.array([P.parse_columns(r[k], NB) for r in rows], dtype=np.uint8) for k in "ABC"}
    c0 = np.array([int(r["c0"]) for r in rows])
    ok = P.check_witness(sources, targets, cols["A"], cols["B"], cols["C"], c0, NB)
    need(bool(np.all(ok)), f"{int((~ok).sum())} returned witnesses fail the independent check")
    return len(rows)


def score_campaign(policy, law, rows, ends, classes, tables, horizon, preload=(), max_refs=MAX_REFS, cand_ns=CAND_NS):
    rule = dict(RULES[policy])
    if policy == "M":
        rule["cap"] = max_refs
    w = weights(law)

    def key(c):
        return c if rule["td"] else "odds"

    refs, index = [], {}
    for i, (_, c) in enumerate(preload):
        refs.append(dict(source=0, cls=int(c), visited=False, pre=i))
        ids = index.setdefault(key(int(c)), [])
        if len(ids) < rule["cap"]:
            ids.append(i)
    need(len(ends) == 2 and int(ends[0]["limit_ns"]) < int(ends[1]["limit_ns"]), "endpoint rows")
    at = defaultdict(list)
    for e in ends:
        at[int(e["draws"])].append(e)
    need(rows and len(rows) <= horizon, "ledger length")
    seen_bytes, visited, first_seen = set(), set(), {}
    hash_of, key_of = {}, {}
    unseen = TOTAL
    n = ones = zero = 0
    first = None
    last = -1
    c_ = Counter()
    proofs = []
    graded = []
    costs = []

    def grade(t, end):
        cap, why = int(end["limit_ns"]), end["reason"]
        if why == "cpu":
            need(t < len(rows) and int(rows[t]["elapsed_ns"]) > cap and first is None, "cpu endpoint")
            need(t == 0 or int(rows[t - 1]["elapsed_ns"]) <= cap, "cpu endpoint prefix")
        elif why == "horizon":
            need(t == horizon and first is None and int(rows[t - 1]["elapsed_ns"]) <= cap, "horizon endpoint")
        else:
            need(why == "crossing" and first == t and int(rows[t - 1]["elapsed_ns"]) <= cap, "crossing endpoint")
        correct = why == "crossing" and unseen * 100 <= TOTAL
        keys = len(index)
        return dict(limit_ns=cap, reason=why, draws=t, correct=int(correct), false=int(why == "crossing" and not correct),
                    unseen_weight=unseen, g_seen=int(1 in visited), first_g=first_seen.get(1, ""),
                    actual_cpu_ms=int(end["actual_ns"]) / 1e6, old=c_["old"], old_with_one=c_["old_y1"],
                    g_repeat=c_["rep1"], g_repeat_y1=c_["rep1_y1"], f_repeat=c_["rep0"], f_repeat_y1=c_["rep0_y1"],
                    active=n, active_y=ones, **{a: c_["act_" + a] for a in "RPGUDAXN"},
                    refs_observed=c_["act_P"] + c_["act_A"], refs_max_key=max((len(v) for v in index.values()), default=0),
                    keys=keys, comparisons=c_["cmp"],
                    **{f"{rel}_{o}": c_[f"{rel}_{o}"] for rel in ("same", "cross") for o in "GULD"})

    for e in at.get(0, []):
        graded.append(grade(0, e))
    for idx, r in enumerate(rows):
        t = idx + 1
        need(int(r["t"]) == t, "draw index")
        c = int(classes[idx])
        b = tables[idx].tobytes()
        dup = b in seen_bytes
        seen_bytes.add(b)
        old = c in visited
        if not old:
            visited.add(c)
            first_seen[c] = t
            unseen -= w[c]
        act = r["action"]
        outs = r["outcomes"].split("|") if r["outcomes"] else []
        comp, att, cns = ints(r["compared"]), ints(r["attempts"]), ints(r["cmp_ns"])
        m = int(r["comparisons"])
        need(len(outs) == m == len(comp) == len(att) == len(cns) and set(outs) <= set("GULD"), f"t={t} comparison fields")
        need(sum(cns) <= int(r["work_ns"]) and all(a <= CAP for a in att), f"t={t} comparison CPU or attempts")
        need(all(ns > cand_ns for o, ns in zip(outs, cns) if o == "D"), f"t={t} deadline outcome within the ceiling")
        need(all(a == CAP for o, a in zip(outs, att) if o == "L"), f"t={t} cap outcome below the cap")
        need(act != "D" or m > 0 or int(r["work_ns"]) > cand_ns, f"t={t} deadline before comparison within the ceiling")
        need((act == "R") == dup, f"t={t} raw repeat")
        k = key(c)
        need((r["key"] == "") == (act == "R"), f"t={t} key hash presence")
        if act != "R":
            need(hash_of.setdefault(k, r["key"]) == r["key"] and key_of.setdefault(r["key"], k) == k,
                 f"t={t} runner key hash {r['key']} disagrees with the class-based key {k}")
        need(all(0 <= j < len(refs) for j in comp), f"t={t} unknown reference id")
        relation = [("same" if refs[j]["cls"] == c else "cross") for j in comp]
        if act == "R" or (act == "D" and m == 0) or act in ("P", "N"):
            need(m == 0 and int(r["anchor"]) == -1, f"t={t} {act} with comparisons")
            y = 0 if act == "R" else 1
            if act in ("P", "N"):
                need(k not in index, f"t={t} {act} although the key holds a reference")
                need(rule["promote"] == (act == "P"), f"t={t} {act} under policy {policy}")
            if act == "P":
                need(int(r["ref"]) == len(refs), f"t={t} promoted id")
                refs.append(dict(source=t, cls=c, visited=True))
                index[k] = [len(refs) - 1]
            else:
                need(int(r["ref"]) == -1, f"t={t} ref id")
        else:
            need(k in index and m >= 1, f"t={t} comparison without a reference")
            order = index[k]
            need(comp == order[:m], f"t={t} comparison order {comp} != {order[:m]}")
            need("G" not in outs[:-1], f"t={t} continued after a verified map")
            if act == "G":
                j = int(r["ref"])
                need(outs[-1] == "G" and j == comp[-1], f"t={t} matched reference")
                target = refs[j]
                need(target["cls"] == c, f"t={t} witness joins two classes")
                need(int(r["anchor"]) == target["source"], f"t={t} anchor")
                y = 0 if target["visited"] else 1
                target["visited"] = True
                order.remove(j)
                order.insert(0, j)
                proofs.append((idx, j, r))
            else:
                need(m == len(order) and int(r["anchor"]) == -1, f"t={t} not every reference was compared")
                y = 1
                if act in ("U", "D"):
                    need(not rule["archive"] and act == ("D" if outs[-1] == "D" else "U"), f"t={t} action {act}")
                    need(int(r["ref"]) == -1, f"t={t} ref id")
                elif act == "A":
                    need(rule["archive"] and len(order) < rule["cap"] and int(r["ref"]) == len(refs), f"t={t} archive")
                    refs.append(dict(source=t, cls=c, visited=True))
                    order.insert(0, len(refs) - 1)
                elif act == "X":
                    need(rule["archive"] and len(order) >= rule["cap"] and int(r["ref"]) == -1, f"t={t} archive cap")
                else:
                    need(False, f"t={t} unknown action {act}")
        need(y == int(r["y"]), f"t={t} score {r['y']} != {y}")
        need(y == 1 or old, f"t={t} zero score on a first visit")
        for pos, (rel, o, a, ns) in enumerate(zip(relation, outs, att, cns)):
            c_[f"{rel}_{o}"] += 1
            costs.append((rel, "first" if pos == 0 else "later", o, a, ns))
        c_["cmp"] += m
        c_["act_" + act] += 1
        if old:
            c_["old"] += 1
            c_["old_y1"] += y
            c_[f"rep{c}"] += 1
            c_[f"rep{c}_y1"] += y
        active = t > 32 and zero >= 64
        if active:
            n += 1
            ones += y
        zero = 0 if y else zero + 1
        need((int(r["active"]), int(r["active_n"]), int(r["active_y"])) == (int(active), n, ones), f"t={t} gate")
        if first is None and t % 16 == 0 and crossing(n, ones):
            first = t
        elapsed = int(r["elapsed_ns"])
        need(elapsed >= last and int(r["work_ns"]) >= 0, f"t={t} clock")
        last = elapsed
        for e in at.get(t, []):
            graded.append(grade(t, e))
        if first is not None:
            need(t == len(rows), "ledger continues after the first crossing")
    need(len(graded) == 2, "endpoints not reached in the ledger")
    final = graded[1]
    need(len(rows) == final["draws"] + (final["reason"] == "cpu"), "ledger length vs primary endpoint")
    if proofs:
        src = np.stack([tables[i] for i, _, _ in proofs])
        tgt = np.stack([tables[refs[j]["source"] - 1] if refs[j]["source"] > 0 else preload[refs[j]["pre"]][0]
                        for _, j, _ in proofs])
        check_witnesses(src, tgt, [r for _, _, r in proofs])
    return graded, len(proofs), costs


def score_job(host, trial, rows, ends, streams, horizon, arms=ARMS, policies=POLICIES, preload=(), max_refs=MAX_REFS,
              cand_ns=CAND_NS):
    order = [(arms[(trial + host + h) % len(arms)], policies[(trial + host + j) % len(policies)])
             for h in range(len(arms)) for j in range(len(policies))]
    groups = []
    for r in rows:
        if not groups or groups[-1][0] != (r["arm"], r["policy"]):
            groups.append(((r["arm"], r["policy"]), []))
        groups[-1][1].append(r)
    need([g for g, _ in groups] == order, f"host {host} trial {trial}: campaign order {[g for g, _ in groups]}")
    need([(e["arm"], e["policy"]) for e in ends] == [g for g in order for _ in range(2)], "end file order")
    out, proofs, costs = [], 0, []
    for (arm, policy), group in groups:
        law, classes, tables = streams[arm]
        mine = [e for e in ends if (e["arm"], e["policy"]) == (arm, policy)]
        need(all(int(e["host"]) == host and int(e["trial"]) == trial for e in mine), "end file host/trial")
        graded, p, cst = score_campaign(policy, law, group, mine, classes, tables, horizon, preload, max_refs, cand_ns)
        for g in graded:
            out.append(dict(host=host, trial=trial, law=arm, policy=policy, **g))
        proofs += p
        costs.extend((arm, policy) + c for c in cst)
    return out, proofs, costs


def ideal(classes, law, horizon, kind):
    w = weights(law)
    seen, unseen, zero, n, k, first_class = set(), TOTAL, 0, 0, 0, int(classes[0])
    for t, c in enumerate(classes[:horizon].tolist(), 1):
        new = c not in seen
        if new:
            seen.add(c)
            unseen -= w[c]
        y = int(new) if kind == "all_classes" else int(not (t > 1 and c == first_class))
        if t > 32 and zero >= 64:
            n += 1
            k += y
        zero = 0 if y else zero + 1
        if t % 16 == 0 and crossing(n, k):
            return dict(draws=t, reason="crossing", correct=int(unseen * 100 <= TOTAL), false=int(unseen * 100 > TOTAL),
                        unseen_weight=unseen)
    return dict(draws=horizon, reason="horizon", correct=0, false=0, unseen_weight=unseen)


def mcnemar(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2

    def cdf(x, p):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: (1 - cdf(k - 1, p)) - a)
    upper = 1.0 if k == n else solve(lambda p: a - cdf(k, p))
    return lower, upper


def save(directory, name, rows):
    with (directory / name).open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_invariants(manifest, samples):
    b = prepare.bases()
    ref_odds = P.odds(b[0], NB)
    td_value = {0: 6258, 1: 6090}
    for c in (0, 1):
        need(np.array_equal(P.odds(b[c], NB), ref_odds), "base ODDS differ")
        need(set(P.td(P.ortho(b[c], NB), NB).tolist()) == {td_value[c]}, "base T_d")
        need(manifest["bases"][f"class{c}"]["sha256"] == sha(b[c].tobytes()), "base table hash")
    for c, lut in samples:
        pi = P.ortho(lut, NB)
        need(np.array_equal(P.odds_from_ortho(pi, NB), ref_odds), "sampled ODDS differs")
        need(set(P.td(pi, NB).tolist()) == {td_value[int(c)]}, "sampled T_d multiset differs from its class")
    return len(samples)


def summarize(graded, ideal_rows):
    summary = []
    key = lambda x: (LAWS.index(x["law"]), x["policy"], x["limit_ns"])
    for (li, policy, limit), grp in _groupby(sorted(graded, key=key), key):
        rs = list(grp)
        dec = [x for x in rs if x["reason"] == "crossing"]
        ok = sum(x["correct"] for x in rs)
        lo, hi = clopper_pearson(ok, len(rs))
        old = sum(x["old"] for x in rs)
        summary.append(dict(
            law=LAWS[li], p=f"{G_PER_256[li]}/256", policy=policy, limit_s=limit / 1e9, streams=len(rs), correct=ok,
            cp95_low=round(lo, 4), cp95_high=round(hi, 4),
            correct_host1=sum(x["correct"] for x in rs if x["host"] == 1),
            correct_host2=sum(x["correct"] for x in rs if x["host"] == 2),
            false=sum(x["false"] for x in rs), cpu=sum(x["reason"] == "cpu" for x in rs),
            horizon=sum(x["reason"] == "horizon" for x in rs),
            mean_draws=round(mean(x["draws"] for x in rs), 2), mean_cpu_ms=round(mean(x["actual_cpu_ms"] for x in rs), 3),
            decl_draws_mean=round(mean(x["draws"] for x in dec), 2) if dec else "",
            decl_draws_median=median(x["draws"] for x in dec) if dec else "",
            decl_cpu_ms_mean=round(mean(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
            decl_cpu_ms_median=round(median(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
            g_seen=sum(x["g_seen"] for x in rs), g_repeat=sum(x["g_repeat"] for x in rs),
            g_repeat_y1=sum(x["g_repeat_y1"] for x in rs), f_repeat=sum(x["f_repeat"] for x in rs),
            f_repeat_y1=sum(x["f_repeat_y1"] for x in rs),
            old_with_one_fraction=round(sum(x["old_with_one"] for x in rs) / old, 8) if old else "",
            g_first=sum(x["first_g"] == 1 for x in rs),
            refs_max_key=max(x["refs_max_key"] for x in rs), refs_observed=sum(x["refs_observed"] for x in rs),
            keys_max=max(x["keys"] for x in rs),
            active=sum(x["active"] for x in rs), active_y=sum(x["active_y"] for x in rs),
            comparisons=sum(x["comparisons"] for x in rs),
            **{f"{rel}_{o}": sum(x[f"{rel}_{o}"] for x in rs) for rel in ("same", "cross") for o in "GULD"}))
    for li, law in enumerate(LAWS):
        for kind in ("all_classes", "first_class_only"):
            rs = [x for x in ideal_rows if x["law"] == law and x["control"] == kind]
            if not rs:
                continue
            dec = [x for x in rs if x["reason"] == "crossing"]
            summary.append(dict(law=law, p=f"{G_PER_256[li]}/256", policy="ideal_" + kind, limit_s="draws only",
                                streams=len(rs), correct=sum(x["correct"] for x in rs),
                                false=sum(x["false"] for x in rs), horizon=sum(x["reason"] == "horizon" for x in rs),
                                mean_draws=round(mean(x["draws"] for x in rs), 2),
                                decl_draws_mean=round(mean(x["draws"] for x in dec), 2) if dec else "",
                                decl_draws_median=median(x["draws"] for x in dec) if dec else ""))
    return summary


def _groupby(items, key):
    out = []
    for x in items:
        if not out or out[-1][0] != key(x):
            out.append((key(x), []))
        out[-1][1].append(x)
    return out


def paired(graded):
    rows = []
    for li, law in enumerate(LAWS):
        for limit in sorted({x["limit_ns"] for x in graded}):
            res = {(x["host"], x["trial"], x["policy"]): x["correct"] for x in graded
                   if x["law"] == law and x["limit_ns"] == limit}
            streams = sorted({(h, t) for h, t, _ in res})
            for a, b in PAIRS:
                if not all((h, t, a) in res and (h, t, b) in res for h, t in streams):
                    continue
                cell = Counter((res[h, t, a], res[h, t, b]) for h, t in streams)
                rows.append(dict(law=law, p=f"{G_PER_256[li]}/256", limit_s=limit / 1e9, first=a, second=b,
                                 streams=len(streams), both=cell[1, 1], first_only=cell[1, 0], second_only=cell[0, 1],
                                 neither=cell[0, 0], mcnemar_p=mcnemar(cell[1, 0], cell[0, 1])))
    primary = [r for r in rows if (r["first"], r["second"], r["limit_s"]) == ("S", "M", 45.0)]
    for r, adj in zip(primary, holm([r["mcnemar_p"] for r in primary])):
        r["holm_p_primary"] = adj
    for r in rows:
        r.setdefault("holm_p_primary", "")
    return rows


def declaration_pairs(graded):
    rows = []
    for li, law in enumerate(LAWS):
        for limit in sorted({x["limit_ns"] for x in graded}):
            res = {(x["host"], x["trial"], x["policy"]): x for x in graded
                   if x["law"] == law and x["limit_ns"] == limit}
            streams = sorted({(h, t) for h, t, _ in res})
            for a, b in PAIRS:
                both = [(res[h, t, a], res[h, t, b]) for h, t in streams
                        if (h, t, a) in res and (h, t, b) in res
                        and res[h, t, a]["reason"] == res[h, t, b]["reason"] == "crossing"]
                d = [x["draws"] - y["draws"] for x, y in both]
                ms = [x["actual_cpu_ms"] - y["actual_cpu_ms"] for x, y in both]
                rows.append(dict(law=law, p=f"{G_PER_256[li]}/256", limit_s=limit / 1e9, first=a, second=b,
                                 both_declared=len(both), first_earlier=sum(v < 0 for v in d),
                                 second_earlier=sum(v > 0 for v in d), same_draw=sum(v == 0 for v in d),
                                 draws_diff_mean=round(mean(d), 2) if d else "",
                                 draws_diff_median=median(d) if d else "",
                                 cpu_ms_diff_mean=round(mean(ms), 3) if ms else "",
                                 cpu_ms_diff_median=round(median(ms), 3) if ms else ""))
    return rows


def draw_cpu_table(work):
    out = []
    for (arm, policy), v in sorted(work.items(), key=lambda kv: (LAWS.index(kv[0][0]), kv[0][1])):
        groups = defaultdict(list)
        for act, ns in v:
            groups["all"].append(ns)
            groups[act].append(ns)
        for act in ["all"] + sorted(k for k in groups if k != "all"):
            x = np.array(groups[act]) / 1e6
            out.append(dict(law=arm, policy=policy, action=act, draws=len(x), mean_ms=round(float(x.mean()), 4),
                            median_ms=round(float(np.median(x)), 4), p90_ms=round(float(np.quantile(x, .9)), 4),
                            max_ms=round(float(x.max()), 4)))
    return out


def cost_table(costs):
    out = []
    groups = defaultdict(list)
    for arm, policy, rel, pos, o, a, ns in costs:
        groups[(arm, policy, rel, pos, o)].append((a, ns))
    for (arm, policy, rel, pos, o), v in sorted(groups.items(), key=lambda kv: (LAWS.index(kv[0][0]),) + kv[0][1:]):
        att = np.array([a for a, _ in v])
        ns = np.array([x for _, x in v]) / 1e6
        out.append(dict(law=arm, policy=policy, relation=rel, position=pos, outcome=o, comparisons=len(v),
                        attempts_median=float(np.median(att)), attempts_max=int(att.max()),
                        cpu_ms_median=round(float(np.median(ns)), 4), cpu_ms_p90=round(float(np.quantile(ns, .9)), 4),
                        cpu_ms_max=round(float(ns.max()), 4)))
    return out


def score_all(directory, manifest, seed=prepare.SEED, horizon=H, hostnames=True):
    graded, ideal_rows, costs, samples = [], [], [], []
    work = defaultdict(list)
    proofs = decisions = 0
    for host in HOSTS:
        meta = (directory / f"server{host}_metadata.txt").read_text()
        if hostnames:
            need(meta.splitlines()[0] == f"server{host}", f"server{host} metadata host name")
        for name, digest in manifest["hosts"][str(host)].items():
            need(f"{digest}  {name}" in meta, f"server{host} metadata lacks {name}")
        for trial in range(TRIALS):
            streams = {}
            for law, arm in enumerate(LAWS):
                classes, tables = make(law, host, trial, horizon=horizon, seed=seed)
                need(sha(tables.tobytes()) == manifest["hosts"][str(host)][prepare.stream_name(law, trial)],
                     f"regenerated stream {host}-{arm}-{trial} differs")
                label = f"oracle-{host}-{arm}-{trial}.bin"
                need(sha(classes.tobytes()) == manifest["local_oracle_sha256"][label], f"labels {label}")
                streams[arm] = (law, classes, tables)
                pick = sorted(set(range(8)) | set(range(0, horizon, 1024)))
                samples += [(classes[i], tables[i]) for i in pick]
                for kind in ("all_classes", "first_class_only"):
                    ideal_rows.append(dict(host=host, trial=trial, law=arm, control=kind,
                                           **ideal(classes, law, horizon, kind)))
            rows = read_csv(directory / f"server{host}_trace-{trial}.csv.gz")
            ends = read_csv(directory / f"server{host}_end-{trial}.csv")
            out, p, cst = score_job(host, trial, rows, ends, streams, horizon)
            for r in rows:
                work[(r["arm"], r["policy"])].append((r["action"], int(r["work_ns"])))
            graded += out
            proofs += p
            decisions += len(rows)
            costs += cst
    checked = check_invariants(manifest, samples)
    need(len(graded) == len(HOSTS) * TRIALS * len(LAWS) * len(POLICIES) * 2, "endpoint count")
    return dict(graded=graded, ideal=ideal_rows, costs=costs, work=work, proofs=proofs, decisions=decisions,
                checked=checked)


def report(directory, res):
    save(directory, "graded_endpoints.csv", res["graded"])
    save(directory, "ideal_label_control.csv", res["ideal"])
    summary = summarize(res["graded"], res["ideal"])
    save(directory, "summary.csv", summary)
    pairs = paired(res["graded"])
    save(directory, "paired.csv", pairs)
    save(directory, "declaration_pairs.csv", declaration_pairs(res["graded"]))
    save(directory, "comparison_costs.csv", cost_table(res["costs"]))
    save(directory, "draw_cpu.csv", draw_cpu_table(res["work"]))
    print(f"Checked {res['decisions']} server decisions, {res['proofs']} returned witnesses "
          f"({res['proofs'] * (1 << NB)} input identities), {len(res['graded'])} endpoints, "
          f"invariants on {res['checked']} sampled tables.")
    for r in pairs:
        if (r["first"], r["second"], r["limit_s"]) == ("S", "M", 45.0):
            print(f"PRIMARY {r['law']} 45 s: S {r['both'] + r['first_only']}/16, M {r['both'] + r['second_only']}/16, "
                  f"S only {r['first_only']}, M only {r['second_only']}, McNemar p = {r['mcnemar_p']:.3g}, "
                  f"Holm p = {r['holm_p_primary']:.3g}")
    for x in summary:
        print(x["law"], x["policy"], x["limit_s"], "correct", x["correct"], "false", x["false"],
              "mean_draws", x["mean_draws"])


def main():
    need(sys.flags.dont_write_bytecode, "run as python -B")
    manifest = json.loads((D / "input_manifest.json").read_text())
    for rel, digest in manifest["read_only_sources_sha256"].items():
        if not rel.endswith((".md", ".py", ".cpp", ".hpp", ".sh")) and sha((prepare.ROOT / rel).read_bytes()) != digest:
            print(f"NOTE: read-only source {rel} changed after the freeze (stream hashes are checked below)")
    report(D, score_all(D, manifest))


if __name__ == "__main__":
    main()
