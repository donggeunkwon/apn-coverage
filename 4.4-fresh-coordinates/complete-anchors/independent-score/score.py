import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
Q = EXP.parents[1]
ROOT = Q
FRESH = Q / "4.4-fresh-coordinates" / "reference-policies"
JOBS = ROOT / "build" / "complete-anchors"
BANK = ROOT / "data" / "qam" / "bank" / "refs.bin"
RARE = Q / "data" / "qam" / "rare-manifest.json"

SEED = 2026121261
H = 8192
HOSTS = (1, 2)
TRIALS = tuple(range(8))
ARMS = ("mask", "rotation", "full")
RUNNER_POLICIES = ("R", "K", "fixed27", "dynamic")
TABLE5_POLICIES = ("R", "K", "fixed", "dynamic")
POLICIES = ("fixed27", "dynamic")
BUDGETS = (1_500_000_000, 45_000_000_000)
CEILING_NS = 32_000_000
TOTAL = 194_770
TABLE5_ANCHORS = tuple(c for c in range(27) if c not in (0, 9, 18))
TRACE_HEADER = "arm,policy,t,action,anchor,y,active,active_n,active_y,work_ns,elapsed_ns,A,B,C,c0".split(",")
END_HEADER = "host,trial,arm,policy,limit_ns,draws,actual_ns,reason".split(",")
SELFCHECK_FIELDS = ("reason", "draws", "correct", "false", "missing_rows", "old", "old_with_one", "active",
                    "active_y", "active_R", "active_C", "active_G", "y1", "general_proofs", "rotation_proofs",
                    "timeouts", "attempts_exhausted")


class Reject(Exception):
    pass
def need(ok, what):
    if not ok:
        raise Reject(what)


def note(text):
    print(text, flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def data_file(name):
    return not name.endswith((".md", ".py", ".cpp", ".hpp", ".sh"))


def rng(host, trial, component):
    return np.random.default_rng(np.random.SeedSequence([SEED, host, trial, component]))


def linear_tables(cols):
    cols = np.asarray(cols, dtype=np.uint8)
    out = np.zeros((cols.shape[0], 256), dtype=np.uint8)
    for j in range(8):
        w = 1 << j
        out[:, w:2 * w] = out[:, :w] ^ cols[:, j, None]
    return out


def random_gl(gen, count):
    table = np.zeros((count, 256), dtype=np.uint8)
    inside = np.zeros((count, 256), dtype=bool)
    inside[:, 0] = True
    idx = np.arange(count)
    for j in range(8):
        col = gen.integers(256, size=count, dtype=np.uint8)
        redo = inside[idx, col]
        while redo.any():
            col[redo] = gen.integers(256, size=int(redo.sum()), dtype=np.uint8)
            redo = inside[idx, col]
        w = 1 << j
        new = table[:, :w] ^ col[:, None]
        table[:, w:2 * w] = new
        inside[idx[:, None], new] = True
    return table


def regenerate(host, trial, base, weights):
    labels = np.searchsorted(np.cumsum(weights), rng(host, trial, 0).integers(TOTAL, size=H), side="right")
    m = rng(host, trial, 1).integers(256, size=(H, 9), dtype=np.uint8)
    affine = linear_tables(m[:, :8]) ^ m[:, 8, None]
    f = base[labels]
    out_map = random_gl(rng(host, trial, 2), H)
    shift = rng(host, trial, 3).integers(8, size=(H, 1))
    x = np.arange(256, dtype=np.uint16)
    rotated = (((x << shift) | (x >> (8 - shift))) & 255).astype(np.uint8)
    in_map = random_gl(rng(host, trial, 4), H)
    r = np.arange(H)[:, None]
    return labels.astype(np.uint8), {"mask": f ^ affine,
                                     "rotation": out_map[r, f[r, rotated]] ^ affine,
                                     "full": out_map[r, f[r, in_map]] ^ affine}


def affine_normal(tables):
    cols = tables[:, [1 << i for i in range(8)]] ^ tables[:, :1]
    return tables ^ linear_tables(cols) ^ tables[:, :1]


def check_hashes(manifest):
    sources = {rel: digest for rel, digest in manifest["read_only_sources_sha256"].items() if data_file(rel)}
    for rel, digest in sources.items():
        need(sha((ROOT / rel).read_bytes()) == digest, f"read-only source changed: {rel}")
    sent = 0
    for h in HOSTS:
        files = manifest["hosts"][str(h)]
        need(len(files) == 30, f"host {h}: {len(files)} sent files")
        for name, digest in files.items():
            if data_file(name):
                need(sha((JOBS / f"host{h}" / name).read_bytes()) == digest, f"bundle host{h}/{name}")
                sent += 1
        meta = (EXP / f"server{h}_metadata.txt").read_text().splitlines()
        need(meta[0] == f"server{h}", f"metadata host line {meta[0]}")
        listed = {}
        for line in meta[4:]:
            digest, name = line.split("  ")
            listed[name] = digest
        need(listed == files, f"server{h} metadata hashes differ from the manifest")
    for name, digest in manifest["local_oracle_sha256"].items():
        need(sha((JOBS / name).read_bytes()) == digest, f"label file {name}")
    note(f"hashes: {len(sources)} read-only data sources, {sent} sent data files, "
         f"{len(manifest['local_oracle_sha256'])} label files and 2 x 30 server metadata hash lines match input_manifest.json")


def environment():
    for h in HOSTS:
        new = (EXP / f"server{h}_metadata.txt").read_text().splitlines()[:4]
        old = (FRESH / f"server{h}_metadata.txt").read_text().splitlines()[:4]
        note(f"server{h} environment: {' | '.join(new)}; identical to the Table 5 metadata lines: {new == old}")


def load_streams(manifest, table5, base, weights):
    streams = {}
    normal_base = affine_normal(base)
    for h in HOSTS:
        for tr in TRIALS:
            labels, tables = regenerate(h, tr, base, weights)
            for arm in ARMS:
                digest = sha(tables[arm].tobytes())
                need(digest == manifest["hosts"][str(h)][f"{arm}-{tr}.bin"], f"regenerated {arm}-{tr} of host {h}")
                need(digest == table5["hosts"][str(h)][f"{arm}-{tr}.bin"], f"Table 5 hash of {arm}-{tr} of host {h}")
            need(sha(labels.tobytes()) == manifest["local_oracle_sha256"][f"oracle-{h}-{tr}.bin"], f"labels {h}-{tr}")
            need(np.array_equal(affine_normal(tables["mask"]), normal_base[labels]), f"mask-arm label check {h}-{tr}")
            streams[h, tr] = (labels, tables)
    note("streams: 48 regenerated arm files reproduce the committed fixed27 and Table 5 SHA-256; 16 regenerated label "
         "files reproduce the local label hashes; all 131,072 mask-arm draws have the affine normal form of their "
         "labelled base table")
    return streams


class Capitals:
    def __init__(self):
        self.num = [1, 1, 1]
        self.den = 1

    def update(self, y):
        if y:
            self.num = [0, self.num[1] * 99, self.num[2] * 198]
        else:
            self.num = [self.num[0] * 400, self.num[1] * 399, self.num[2] * 398]
        self.den *= 396

    def crossed(self):
        return sum(self.num) >= 600 * self.den


class Draw:
    __slots__ = ("action", "anchor", "y", "cls", "old", "active", "n", "k", "unseen", "est_fail", "late",
                 "establishes", "work", "elapsed")


def read_trace(path, keep=None):
    groups = []
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f)
        need(next(reader) == TRACE_HEADER, f"{path.name}: header")
        for rec in reader:
            need(len(rec) == 15, f"{path.name}: field count")
            key = (rec[0], rec[1])
            if not groups or groups[-1][0] != key:
                need(all(g[0] != key for g in groups), f"{path.name}: campaign {key} is split")
                groups.append((key, []))
            if keep is not None and rec[1] not in keep:
                continue
            groups[-1][1].append((int(rec[2]), rec[3], int(rec[4]), int(rec[5]), int(rec[6]), int(rec[7]),
                                  int(rec[8]), int(rec[9]), int(rec[10]), rec[11], rec[12], rec[13], rec[14]))
    return groups


def read_ends(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        need(next(reader) == END_HEADER, f"{path.name}: header")
        return list(reader)


def check_witnesses(sources, targets, A, B, C, c0):
    a, b, c = linear_tables(A), linear_tables(B), linear_tables(C)
    ident = np.arange(256)
    need(bool((np.sort(a, axis=1) == ident).all()), "singular A in a returned witness")
    need(bool((np.sort(b, axis=1) == ident).all()), "singular B in a returned witness")
    r = np.arange(len(sources))[:, None]
    need(np.array_equal(targets[r, a], b[r, sources] ^ c ^ c0[:, None]), "false witness")
    return int(a.size)


def capital_from_counts(n, k):
    total = 0.0
    if k == 0:
        total += math.exp(n * math.log(400 / 396))
    total += math.exp((n - k) * math.log(399 / 396) + k * math.log(99 / 396))
    total += math.exp((n - k) * math.log(398 / 396) + k * math.log(198 / 396))
    return total


def score_campaign(meta, rows, ends, labels, tables, anchors, anchor_class, weights):
    host, trial, arm, policy = meta
    fixed = policy in ("fixed", "fixed27")
    L = len(rows)
    need(1 <= L <= H, f"{meta}: ledger length {L}")
    seen = set()
    drawn = [False] * 27
    unseen = TOTAL
    reached = set()
    promoted = {}
    established = set()
    zero = n = k = 0
    caps = Capitals()
    first_cross = None
    previous = 0
    duplicate_promotions = 0
    draws, witness = [], []
    for i, (t, action, anchor, y_srv, on_srv, n_srv, k_srv, work, elapsed, A, B, C, c0) in enumerate(rows):
        need(t == i + 1, f"{meta}: draw {t} at ledger row {i + 1}")
        c = int(labels[i])
        key = tables[i].tobytes()
        dup = key in seen
        seen.add(key)
        old = drawn[c]
        was_established = c in established
        need((action == "R") == dup, f"{meta} t={t}: action {action} but raw repeat {dup}")
        if action == "R":
            need(anchor == -1, f"{meta} t={t}: anchor on R")
            y = 0
        elif action in ("C", "G"):
            need(len(A) == len(B) == len(C) == 16 and c0.isdigit() and int(c0) < 256, f"{meta} t={t}: witness format")
            if fixed:
                need(0 <= anchor < len(anchors) and anchor_class[anchor] == c, f"{meta} t={t}: anchor {anchor} for class {c}")
                y = 0 if anchor in reached else 1
                reached.add(anchor)
                target = anchors[anchor]
            else:
                need(1 <= anchor < t and promoted.get(anchor) == c, f"{meta} t={t}: link to {anchor} for class {c}")
                y = 0
                target = tables[anchor - 1]
            witness.append((i, target, A, B, C, int(c0)))
        elif action == "P":
            need(not fixed and anchor == -1, f"{meta} t={t}: promotion")
            duplicate_promotions += c in established
            promoted[t] = c
            y = 1
        elif action in ("D", "U", "N"):
            need(anchor == -1 and not (action == "N" and not fixed), f"{meta} t={t}: {action}")
            y = 1
        else:
            raise Reject(f"{meta} t={t}: unknown action {action}")
        need(y == y_srv, f"{meta} t={t}: score {y_srv} returned, {y} recomputed")
        need(y == 1 or old, f"{meta} t={t}: zero score on a new class")
        active = t > 32 and zero >= 64
        if active:
            n += 1
            k += y
            caps.update(y)
        zero = 0 if y else zero + 1
        need((on_srv, n_srv, k_srv) == (int(active), n, k), f"{meta} t={t}: gate or active counts")
        if t % 16 == 0 and first_cross is None and caps.crossed():
            first_cross = t
        need(elapsed - previous >= work >= 0, f"{meta} t={t}: elapsed and work inconsistent")
        previous = elapsed
        d = Draw()
        d.action, d.anchor, d.y, d.cls, d.old, d.active, d.n, d.k = action, anchor, y, c, old, active, n, k
        d.establishes = (action in ("C", "G") and y == 1) if fixed else action == "P"
        d.est_fail = (not was_established) and (action in ("D", "U", "N") if fixed else action == "D")
        d.late = d.establishes and old
        if d.establishes:
            established.add(c)
        if not old:
            drawn[c] = True
            unseen -= int(weights[c])
        d.unseen, d.work, d.elapsed = unseen, work, elapsed
        draws.append(d)
    need(first_cross in (None, L), f"{meta}: exact crossing at {first_cross} but ledger ends at {L}")

    endpoints = []
    for budget in BUDGETS:
        ep = None
        for i, d in enumerate(draws):
            t = i + 1
            if d.elapsed > budget:
                ep = (t - 1, "cpu", d.elapsed, t)
            elif first_cross == t:
                ep = (t, "crossing", d.elapsed, t)
            elif t == H:
                ep = (t, "horizon", d.elapsed, t)
            if ep:
                break
        need(ep is not None, f"{meta}: no endpoint for {budget}")
        endpoints.append(ep)
    need(endpoints[1][3] == L, f"{meta}: ledger ends at {L}, 45 s endpoint fixed at draw {endpoints[1][3]}")
    need(len(ends) == 2, f"{meta}: {len(ends)} endpoint rows")
    for (T, reason, actual, _), e, budget in zip(endpoints, ends, BUDGETS):
        need(e == [str(host), str(trial), arm, policy, str(budget), str(T), str(actual), reason],
             f"{meta}: server endpoint {e}, recomputed {(T, reason, actual)}")

    identities = 0
    for s in range(0, len(witness), 4096):
        part = witness[s:s + 4096]
        cols = [np.frombuffer(bytes.fromhex("".join(w[j] for w in part)), dtype=np.uint8).reshape(-1, 8) for j in (2, 3, 4)]
        identities += check_witnesses(tables[[w[0] for w in part]], np.stack([w[1] for w in part]), *cols,
                                      np.array([w[5] for w in part], dtype=np.uint8))

    graded = []
    for budget, (T, reason, actual, _) in zip(BUDGETS, endpoints):
        prefix = draws[:T]
        last = prefix[-1] if prefix else None
        act = Counter(d.action for d in prefix)
        active_zero = Counter(d.action for d in prefix if d.active and d.y == 0)
        missing = last.unseen if last else TOTAL
        correct = reason == "crossing" and missing * 100 <= TOTAL
        g_work = [d.work for d in prefix if d.action == "G"]
        n_T, k_T = (last.n, last.k) if last else (0, 0)
        graded.append(dict(
            host=host, trial=trial, arm=arm, policy=policy, limit_ns=budget, reason=reason, draws=T,
            correct=int(correct), false=int(reason == "crossing" and not correct), missing_rows=missing,
            drawn_classes=len({d.cls for d in prefix}), class0_drawn=int(any(d.cls == 0 for d in prefix)),
            established_classes=len({d.cls for d in prefix if d.establishes}),
            old=sum(d.old for d in prefix), old_with_one=sum(d.old and d.y for d in prefix),
            active=n_T, active_y=k_T, active_R=active_zero["R"], active_C=active_zero["C"], active_G=active_zero["G"],
            y1=sum(d.y for d in prefix), raw_repeats=act["R"], rotation_proofs=act["C"], general_proofs=act["G"],
            promotions=act["P"], timeouts=act["D"], attempts_exhausted=act["U"], no_anchor=act["N"],
            establish_fail=sum(d.est_fail for d in prefix), late_first_credit=sum(d.late for d in prefix),
            general_proof_work_ns=sum(g_work), inspections=T // 16, capital_sum=round(capital_from_counts(n_T, k_T), 6),
            actual_ns=actual, actual_cpu_ms=actual / 1e6))
    t45 = endpoints[1][0]
    return dict(graded=graded, draws=draws, sequence=[(d.action, d.anchor, d.y) for d in draws],
                witnesses=len(witness), identities=identities, rows=L, duplicate_promotions=duplicate_promotions,
                timeouts_by_class=Counter(d.cls for d in draws[:t45] if d.action == "D"),
                d_within_ceiling=sum(d.action == "D" and d.work <= CEILING_NS for d in draws),
                proof_over_ceiling=sum(d.action in ("C", "G") and d.work > CEILING_NS for d in draws),
                max_proof_work=max([d.work for d in draws if d.action in ("C", "G")], default=0))


def score_fixed27(streams, base, weights):
    results = {}
    for h in HOSTS:
        for tr in TRIALS:
            labels, tables = streams[h, tr]
            groups = read_trace(EXP / f"server{h}_trace-{tr}.csv.gz")
            ends = read_ends(EXP / f"server{h}_end-{tr}.csv")
            order = [(ARMS[(tr + h + i) % 3], RUNNER_POLICIES[2 + (tr + h + j) % 2]) for i in range(3) for j in range(2)]
            need([key for key, _ in groups] == order, f"server{h} trial {tr}: campaign order {[g[0] for g in groups]}")
            need([(e[2], e[3]) for e in ends] == [key for key in order for _ in BUDGETS], f"server{h} trial {tr}: end order")
            for (arm, policy), rows in groups:
                mine = [e for e in ends if (e[2], e[3]) == (arm, policy)]
                anchors, classes = (base, tuple(range(27))) if policy == "fixed27" else (None, None)
                results[h, tr, arm, policy] = score_campaign((h, tr, arm, policy), rows, mine, labels, tables[arm],
                                                             anchors, classes, weights)
    rows = sum(r["rows"] for r in results.values())
    wit = sum(r["witnesses"] for r in results.values())
    ids = sum(r["identities"] for r in results.values())
    note(f"fixed27 run: 96 campaigns in the registered order; {rows:,} ledger decisions replayed (scores, gate, "
         f"active counts, exact capitals, inspections, crossings, endpoints); {wit:,} returned witnesses valid on "
         f"{ids:,} input identities; 192 server endpoint rows reproduced exactly")
    note(f"fixed27 run: dynamic promotions on an already promoted class: "
         f"{sum(r['duplicate_promotions'] for r in results.values())}; timeouts with work <= 32 ms: "
         f"{sum(r['d_within_ceiling'] for r in results.values())}; C/G proofs with work > 32 ms: "
         f"{sum(r['proof_over_ceiling'] for r in results.values())} (largest proof work "
         f"{max(r['max_proof_work'] for r in results.values()) / 1e6:.4f} ms)")
    return results


def selfcheck_table5(streams, base, weights):
    published = {}
    with (FRESH / "graded_endpoints.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["policy"] in ("fixed", "dynamic"):
                published[int(r["host"]), int(r["trial"]), r["arm"], r["policy"], int(r["limit_ns"])] = r
    anchors = base[list(TABLE5_ANCHORS)]
    results, compared = {}, 0
    for h in HOSTS:
        for tr in TRIALS:
            labels, tables = streams[h, tr]
            groups = read_trace(FRESH / f"server{h}_trace-{tr}.csv.gz", keep=("fixed", "dynamic"))
            ends = read_ends(FRESH / f"server{h}_end-{tr}.csv")
            order = [(ARMS[(tr + h + i) % 3], TABLE5_POLICIES[(tr + h + j) % 4]) for i in range(3) for j in range(4)]
            need([key for key, _ in groups] == order, f"Table 5 server{h} trial {tr}: campaign order")
            for (arm, policy), rows in groups:
                if policy not in ("fixed", "dynamic"):
                    continue
                mine = [e for e in ends if (e[2], e[3]) == (arm, policy)]
                res = score_campaign((h, tr, arm, policy), rows, mine, labels, tables[arm],
                                     anchors if policy == "fixed" else None,
                                     TABLE5_ANCHORS if policy == "fixed" else None, weights)
                results[h, tr, arm, policy] = res
                for g in res["graded"]:
                    p = published[h, tr, arm, policy, g["limit_ns"]]
                    for name in SELFCHECK_FIELDS:
                        need(str(g[name]) == p[name], f"Table 5 self-check {h, tr, arm, policy, g['limit_ns']} {name}: "
                                                      f"{g[name]} vs published {p[name]}")
                    need(abs(g["actual_cpu_ms"] - float(p["actual_cpu_ms"])) < 1e-6, "Table 5 self-check actual_cpu_ms")
                    compared += 1
    need(compared == len(published) == 192, f"Table 5 self-check covered {compared} rows")
    note(f"self-check: the same replay reproduces all 192 published Table 5 fixed-24 and dynamic endpoint rows "
         f"({len(SELFCHECK_FIELDS)} fields each plus CPU); {sum(r['rows'] for r in results.values()):,} decisions and "
         f"{sum(r['witnesses'] for r in results.values()):,} witnesses re-checked")
    return results


def _log_pmf(i, n, lp, lq):
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq


def _logsumexp(values):
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def binom_cdf(x, n, p):
    if x < 0:
        return 0.0
    if x >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    if x + 1 <= n - x:
        return min(1.0, math.exp(_logsumexp([_log_pmf(i, n, lp, lq) for i in range(x + 1)])))
    return max(0.0, -math.expm1(_logsumexp([_log_pmf(i, n, lp, lq) for i in range(x + 1, n + 1)])))


def _root(f):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(x, n, conf=0.95):
    if n == 0:
        return (math.nan, math.nan)
    a = (1 - conf) / 2
    lower = 0.0 if x == 0 else _root(lambda p: (1 - binom_cdf(x - 1, n, p)) - a)
    upper = 1.0 if x == n else _root(lambda p: a - binom_cdf(x, n, p))
    return lower, upper


def stratified_interval(counts):
    bounds = [clopper_pearson(x, n, 0.975) for x, n in counts]
    return sum(b[0] for b in bounds) / len(bounds), sum(b[1] for b in bounds) / len(bounds)


def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1))
    return min(1.0, float(Fraction(2 * tail, 2 ** m)))


def self_test_statistics():
    lo, hi = clopper_pearson(15, 16)
    need(abs(lo - 0.6977) < 5e-5 and abs(hi - 0.9984) < 5e-5, "Clopper-Pearson self-test")
    lo, hi = stratified_interval([(8, 8), (7, 8)])
    need(abs(lo - 0.5014) < 5e-5 and abs(hi - 0.9992) < 5e-5, "stratified interval self-test")
    need(mcnemar_exact(0, 2) == 0.5 and mcnemar_exact(0, 0) == 1.0 and abs(mcnemar_exact(1, 9) - 0.021484375) < 1e-12,
         "McNemar self-test")
    try:
        from scipy.stats import beta
    except ImportError:
        note("statistics self-test: published Table 5 intervals reproduced (SciPy not available for a second check)")
        return
    worst = 0.0
    for x, n in ((0, 8), (3, 8), (8, 8), (14, 16), (16, 16), (0, 16), (121, 30814), (51, 27178), (5, 3874)):
        lo, hi = clopper_pearson(x, n)
        ref_lo = 0.0 if x == 0 else beta.ppf(0.025, x, n - x + 1)
        ref_hi = 1.0 if x == n else beta.isf(0.025, x + 1, n - x)
        worst = max(worst, abs(lo - ref_lo), abs(hi - ref_hi))
    need(worst < 1e-9, f"Clopper-Pearson differs from SciPy by {worst}")
    note(f"statistics self-test: published Table 5 intervals reproduced; Clopper-Pearson bounds agree with "
         f"scipy.stats.beta to {worst:.1e}")


def r6(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 6)


def mean_or_blank(values, digits=3):
    return round(statistics.fmean(values), digits) if values else ""


def median_or_blank(values, digits=3):
    return round(statistics.median(values), digits) if values else ""


def scopes():
    return (("pooled", HOSTS), ("host1", (1,)), ("host2", (2,)))


def summarize(graded):
    out = []
    for arm in ARMS:
        for policy in POLICIES:
            for budget in BUDGETS:
                for scope, hosts in scopes():
                    rs = [g for g in graded if (g["arm"], g["policy"], g["limit_ns"]) == (arm, policy, budget)
                          and g["host"] in hosts]
                    n = len(rs)
                    correct = sum(g["correct"] for g in rs)
                    dec = [g for g in rs if g["reason"] == "crossing"]
                    lo, hi = clopper_pearson(correct, n)
                    if scope == "pooled":
                        per_host = [(sum(g["correct"] for g in rs if g["host"] == h), sum(g["host"] == h for g in rs))
                                    for h in HOSTS]
                        s_lo, s_hi = stratified_interval(per_host)
                    else:
                        s_lo = s_hi = None
                    false = sum(g["false"] for g in rs)
                    old = sum(g["old"] for g in rs)
                    owo = sum(g["old_with_one"] for g in rs)
                    o_lo, o_hi = clopper_pearson(owo, old) if old else (None, None)
                    g_count = sum(g["general_proofs"] for g in rs)
                    out.append(dict(
                        arm=arm, policy=policy, limit_s=budget / 1e9, scope=scope, streams=n, correct=correct,
                        correct_ci95_lo=r6(lo), correct_ci95_hi=r6(hi),
                        correct_stratified_ci95_lo=r6(s_lo), correct_stratified_ci95_hi=r6(s_hi),
                        false=false, false_ci95_hi=r6(clopper_pearson(false, n)[1]),
                        false_among_declared_ci95_hi=r6(clopper_pearson(false, len(dec))[1]) if dec else "",
                        cpu=sum(g["reason"] == "cpu" for g in rs), horizon=sum(g["reason"] == "horizon" for g in rs),
                        declared=len(dec), mean_draws=round(statistics.fmean(g["draws"] for g in rs), 2),
                        mean_cpu_ms=round(statistics.fmean(g["actual_cpu_ms"] for g in rs), 3),
                        declared_mean_draws=mean_or_blank([g["draws"] for g in dec], 2),
                        declared_median_draws=median_or_blank([g["draws"] for g in dec], 1),
                        declared_mean_cpu_ms=mean_or_blank([g["actual_cpu_ms"] for g in dec]),
                        declared_median_cpu_ms=median_or_blank([g["actual_cpu_ms"] for g in dec]),
                        old=old, old_with_one=owo, old_with_one_fraction=round(owo / old, 8) if old else "",
                        old_with_one_ci95_lo_nominal=r6(o_lo), old_with_one_ci95_hi_nominal=r6(o_hi),
                        active=sum(g["active"] for g in rs), active_y=sum(g["active_y"] for g in rs),
                        active_R=sum(g["active_R"] for g in rs), active_C=sum(g["active_C"] for g in rs),
                        active_G=sum(g["active_G"] for g in rs), raw_repeats=sum(g["raw_repeats"] for g in rs),
                        rotation_proofs=sum(g["rotation_proofs"] for g in rs), general_proofs=g_count,
                        promotions=sum(g["promotions"] for g in rs), timeouts=sum(g["timeouts"] for g in rs),
                        attempts_exhausted=sum(g["attempts_exhausted"] for g in rs),
                        no_anchor=sum(g["no_anchor"] for g in rs),
                        establish_fail=sum(g["establish_fail"] for g in rs),
                        late_first_credit=sum(g["late_first_credit"] for g in rs),
                        mean_general_proof_ms=round(sum(g["general_proof_work_ns"] for g in rs) / g_count / 1e6, 4)
                        if g_count else "",
                        correct_with_class0_unseen=sum(g["correct"] and not g["class0_drawn"] for g in rs)))
    return out


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i + 1
    return "" if len(a) == len(b) else min(len(a), len(b)) + 1


def pair(index, results):
    rows = []
    for arm in ARMS:
        for budget in BUDGETS:
            for h in HOSTS:
                for tr in TRIALS:
                    f, d = index[h, tr, arm, "fixed27", budget], index[h, tr, arm, "dynamic", budget]
                    yf = [s[2] for s in results[h, tr, arm, "fixed27"]["sequence"]]
                    yd = [s[2] for s in results[h, tr, arm, "dynamic"]["sequence"]]
                    both = f["reason"] == d["reason"] == "crossing"
                    outcome = {(1, 1): "both", (1, 0): "fixed27_only", (0, 1): "dynamic_only", (0, 0): "neither"}
                    rows.append(dict(
                        arm=arm, limit_s=budget / 1e9, host=h, trial=tr,
                        fixed27_reason=f["reason"], fixed27_draws=f["draws"], fixed27_correct=f["correct"],
                        fixed27_false=f["false"], fixed27_cpu_ms=f["actual_cpu_ms"],
                        dynamic_reason=d["reason"], dynamic_draws=d["draws"], dynamic_correct=d["correct"],
                        dynamic_false=d["false"], dynamic_cpu_ms=d["actual_cpu_ms"],
                        outcome=outcome[f["correct"], d["correct"]],
                        draw_diff=f["draws"] - d["draws"] if both else "",
                        cpu_diff_ms=round(f["actual_cpu_ms"] - d["actual_cpu_ms"], 6) if both else "",
                        fixed27_timeouts=f["timeouts"], dynamic_timeouts=d["timeouts"],
                        same_score_sequence=int(yf == yd), first_score_difference=first_difference(yf, yd)))
    return rows


def pair_summary(paired):
    out = []
    for arm in ARMS:
        for budget in BUDGETS:
            for scope, hosts in scopes():
                rs = [p for p in paired if p["arm"] == arm and p["limit_s"] == budget / 1e9 and p["host"] in hosts]
                c = Counter(p["outcome"] for p in rs)
                both = [p for p in rs if p["draw_diff"] != ""]
                dd = [p["draw_diff"] for p in both]
                cd = [p["cpu_diff_ms"] for p in both]
                xf, xd = sum(p["fixed27_correct"] for p in rs), sum(p["dynamic_correct"] for p in rs)
                fl, fh = clopper_pearson(xf, len(rs), 0.975)
                dl, dh = clopper_pearson(xd, len(rs), 0.975)
                out.append(dict(
                    arm=arm, limit_s=budget / 1e9, scope=scope, pairs=len(rs),
                    fixed27_correct=xf, dynamic_correct=xd,
                    both_correct=c["both"], fixed27_only=c["fixed27_only"], dynamic_only=c["dynamic_only"],
                    neither=c["neither"], mcnemar_exact_p=mcnemar_exact(c["fixed27_only"], c["dynamic_only"]),
                    diff_dynamic_minus_fixed27=round((xd - xf) / len(rs), 6),
                    diff_conservative_ci95_lo=r6(dl - fh), diff_conservative_ci95_hi=r6(dh - fl),
                    both_declared=len(both), mean_draw_diff=mean_or_blank(dd, 2), median_draw_diff=median_or_blank(dd, 1),
                    mean_cpu_diff_ms=mean_or_blank(cd), median_cpu_diff_ms=median_or_blank(cd),
                    fixed27_fewer_draws=sum(x < 0 for x in dd), dynamic_fewer_draws=sum(x > 0 for x in dd),
                    equal_draws=sum(x == 0 for x in dd), same_score_sequences=sum(p["same_score_sequence"] for p in rs)))
    return out


def replicate(index, results, t5index, t5results):
    rows = []
    for h in HOSTS:
        for tr in TRIALS:
            for arm in ARMS:
                old_draws = t5results[h, tr, arm, "dynamic"]["draws"]
                new_draws = results[h, tr, arm, "dynamic"]["draws"]
                old_seq = t5results[h, tr, arm, "dynamic"]["sequence"]
                new_seq = results[h, tr, arm, "dynamic"]["sequence"]
                first = first_difference(old_seq, new_seq)
                at_old = at_new = ""
                if first != "" and first <= min(len(old_seq), len(new_seq)):
                    a, b = old_draws[first - 1], new_draws[first - 1]
                    at_old = f"{a.action} anchor {a.anchor} y {a.y} ({a.work / 1e6:.3f} ms)"
                    at_new = f"{b.action} anchor {b.anchor} y {b.y} ({b.work / 1e6:.3f} ms)"
                for budget in BUDGETS:
                    o, n = t5index[h, tr, arm, "dynamic", budget], index[h, tr, arm, "dynamic", budget]
                    same = all(o[k] == n[k] for k in ("reason", "draws", "correct", "false"))
                    rows.append(dict(
                        host=h, trial=tr, arm=arm, limit_s=budget / 1e9,
                        table5_reason=o["reason"], table5_draws=o["draws"], table5_correct=o["correct"],
                        table5_false=o["false"], table5_cpu_ms=o["actual_cpu_ms"], table5_timeouts=o["timeouts"],
                        rerun_reason=n["reason"], rerun_draws=n["draws"], rerun_correct=n["correct"],
                        rerun_false=n["false"], rerun_cpu_ms=n["actual_cpu_ms"], rerun_timeouts=n["timeouts"],
                        same_endpoint=int(same), first_divergent_draw=first, table5_at_divergence=at_old,
                        rerun_at_divergence=at_new, table5_ledger_rows=len(old_seq), rerun_ledger_rows=len(new_seq)))
    return rows


def table5_column(index, t5index):
    published = {}
    with (FRESH / "graded_endpoints.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            published[int(r["host"]), int(r["trial"]), r["arm"], r["policy"], int(r["limit_ns"])] = r
    out = []
    for arm in ARMS:
        for budget in BUDGETS:
            for scope, hosts in scopes():
                keys = [(h, tr) for h in hosts for tr in TRIALS]
                row = dict(arm=arm, limit_s=budget / 1e9, scope=scope, streams=len(keys))
                for p in ("R", "K"):
                    row[f"table5_{p}"] = sum(int(published[h, tr, arm, p, budget]["correct"]) for h, tr in keys)
                row["table5_fixed24"] = sum(t5index[h, tr, arm, "fixed", budget]["correct"] for h, tr in keys)
                row["table5_dynamic"] = sum(t5index[h, tr, arm, "dynamic", budget]["correct"] for h, tr in keys)
                row["fixed27"] = sum(index[h, tr, arm, "fixed27", budget]["correct"] for h, tr in keys)
                row["dynamic_rerun"] = sum(index[h, tr, arm, "dynamic", budget]["correct"] for h, tr in keys)
                row["false_any_policy"] = (sum(t5index[h, tr, arm, p, budget]["false"] for h, tr in keys for p in ("fixed", "dynamic"))
                                           + sum(index[h, tr, arm, p, budget]["false"] for h, tr in keys for p in POLICIES)
                                           + sum(int(published[h, tr, arm, p, budget]["false"]) for h, tr in keys for p in ("R", "K")))
                out.append(row)
    return out


def posthoc(index, results, paired_rows):
    out = []
    for policy in POLICIES:
        for h in HOSTS:
            for tr in TRIALS:
                g = index[h, tr, "full", policy, BUDGETS[1]]
                by_class = results[h, tr, "full", policy]["timeouts_by_class"]
                out.append(dict(item="full_45s_timeouts_by_class", policy=policy, host=h, trial=tr,
                                reason=g["reason"], draws=g["draws"], correct=g["correct"],
                                class0_drawn_at_endpoint=g["class0_drawn"], timeouts=g["timeouts"],
                                timeout_classes=" ".join(f"{c}:{m}" for c, m in sorted(by_class.items())),
                                value=""))
    for policy in POLICIES:
        rs = [index[h, tr, "full", policy, BUDGETS[1]] for h in HOSTS for tr in TRIALS]
        hit = [g for g in rs if g["timeouts"]]
        out.append(dict(item="full_45s_campaigns_with_timeouts", policy=policy, host="", trial="", reason="", draws="",
                        correct="", class0_drawn_at_endpoint="", timeouts=sum(g["timeouts"] for g in rs),
                        timeout_classes=len({c for h in HOSTS for tr in TRIALS
                                             for c in results[h, tr, "full", policy]["timeouts_by_class"]}),
                        value=len(hit)))
        corr = [g for g in rs if g["correct"]]
        out.append(dict(item="full_45s_correct_with_class0_unseen", policy=policy, host="", trial="", reason="",
                        draws="", correct=len(corr), class0_drawn_at_endpoint="", timeouts="", timeout_classes="",
                        value=sum(not g["class0_drawn"] for g in corr)))
    both = [p for p in paired_rows if p["arm"] == "full" and p["limit_s"] == 45.0 and p["draw_diff"] != ""]
    fewer_f, fewer_d = sum(p["draw_diff"] < 0 for p in both), sum(p["draw_diff"] > 0 for p in both)
    out.append(dict(item="full_45s_sign_test_draws_both_declared", policy="fixed27_vs_dynamic", host="", trial="",
                    reason="", draws=f"fixed27 fewer {fewer_f}, dynamic fewer {fewer_d}, equal {len(both) - fewer_f - fewer_d}",
                    correct="", class0_drawn_at_endpoint="", timeouts="", timeout_classes="",
                    value=mcnemar_exact(fewer_f, fewer_d)))
    return out


def same_value(mine, theirs):
    if theirs == "" or mine == "" or mine is None:
        return theirs == "" and (mine == "" or mine is None)
    try:
        tv = float(theirs)
    except ValueError:
        return str(mine) == theirs
    try:
        mv = float(mine)
    except (TypeError, ValueError):
        return False
    tol = 1e-9 * max(1.0, abs(tv))
    if "." in theirs and "e" not in theirs.lower():
        tol += 0.5 * 10 ** -len(theirs.split(".")[1])
    return abs(mv - tv) <= tol


def crosscheck(name, mine, keys, report):
    path = EXP / name
    with path.open(newline="") as f:
        theirs = list(csv.DictReader(f))
    lookup = {tuple(str(m[k]) for k in keys): m for m in mine}
    compared = mismatched = 0
    shared = None
    for t in theirs:
        key = tuple(t[k] for k in keys)
        m = lookup.get(key)
        if m is None:
            report.append(dict(file=name, key="/".join(key), column="(row)", mine="missing", theirs="present"))
            mismatched += 1
            continue
        shared = [c for c in t if c in m and c not in keys]
        for c in shared:
            compared += 1
            if not same_value(m[c], t[c]):
                mismatched += 1
                report.append(dict(file=name, key="/".join(key), column=c, mine=m[c], theirs=t[c]))
    report.append(dict(file=name, key=f"{len(theirs)} rows", column=f"{len(shared or [])} shared columns",
                       mine=f"{compared} values compared", theirs=f"{mismatched} mismatches"))
    return compared, mismatched


def check_posthoc_audits(results, streams, index, report):
    cost = {}
    for (h, tr, arm, policy), res in results.items():
        if arm != "full":
            continue
        labels = streams[h, tr][0]
        t45 = index[h, tr, arm, policy, BUDGETS[1]]["draws"]
        for i, d in enumerate(res["draws"][:t45]):
            if d.action in ("G", "D"):
                cost.setdefault((h, tr, policy, int(labels[i])), []).append((d.action, d.work))
    mine = []
    for (h, tr, policy, c), items in sorted(cost.items()):
        proofs = [w for a, w in items if a == "G"]
        here = [w if a == "G" else CEILING_NS for a, w in items]
        other = [w if a == "G" else CEILING_NS for (hh, tt, pp, cc), v in cost.items()
                 if pp == policy and cc == c and (hh, tt) != (h, tr) for a, w in v]
        mine.append(dict(host=h, trial=tr, policy=policy, cls=c, general_proofs=len(proofs),
                         timeouts=len(items) - len(proofs),
                         mean_proof_ms=statistics.fmean(proofs) / 1e6 if proofs else "",
                         mean_candidate_ms_d32=statistics.fmean(here) / 1e6,
                         other_streams_mean_candidate_ms_d32=statistics.fmean(other) / 1e6 if other else "",
                         ratio=statistics.fmean(here) / statistics.fmean(other) if other else ""))
    compared, mismatched = crosscheck("timeout_audit.csv", mine, ("host", "trial", "policy", "cls"), report)
    with (EXP / "timeout_audit.csv").open(newline="") as f:
        need(sum(1 for _ in csv.DictReader(f)) == len(mine), "timeout_audit.csv row count")

    with (EXP / "attempts_audit.csv").open(newline="") as f:
        audit = list(csv.DictReader(f))
    expected = set()
    for h in HOSTS:
        for tr in TRIALS:
            labels = streams[h, tr][0]
            t45 = index[h, tr, "full", "fixed27", BUDGETS[1]]["draws"]
            for i, d in enumerate(results[h, tr, "full", "fixed27"]["draws"][:t45]):
                if int(labels[i]) in (15, 24) and d.action in ("G", "D"):
                    expected.add((h, tr, i + 1))
    bad = 0
    for r in audit:
        h, tr, t = int(r["host"]), int(r["trial"]), int(r["t"])
        d = results[h, tr, "full", "fixed27"]["draws"][t - 1]
        ok = ((h, tr, t) in expected and int(r["cls"]) == int(streams[h, tr][0][t - 1])
              and r["server_action"] == d.action and same_value(d.work / 1e6, r["server_work_ms"]))
        bad += not ok
    rows_ok = len(audit) == len(expected) and len({(r["host"], r["trial"], r["t"]) for r in audit}) == len(audit)
    outcomes = Counter(r["local_outcome"] for r in audit)
    d_attempts = [int(r["attempts"]) for r in audit if r["server_action"] == "D"]
    report.append(dict(file="attempts_audit.csv", key=f"{len(audit)} rows (expected {len(expected)})",
                       column="ledger identity of host/trial/t/cls/action/work",
                       mine=f"{len(audit) - bad} rows consistent, set complete: {rows_ok}",
                       theirs=f"local outcomes {dict(outcomes)}; timed-out draws need {min(d_attempts)}-{max(d_attempts)} "
                              f"attempts (C++ counts not recomputed)"))
    need(bad == 0 and rows_ok, "attempts_audit.csv rows do not match the ledgers")
    note(f"post hoc audits (not pre-registered): timeout_audit.csv recomputed from the ledgers, {compared} values, "
         f"{mismatched} mismatches; attempts_audit.csv: all {len(audit)} rows name the expected ledger draws "
         f"(class, action, CPU); local outcomes {dict(outcomes)}; timed-out draws need {min(d_attempts)}-{max(d_attempts)} "
         f"attempts by their C++ count, which is not recomputed here")
    return mismatched


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    need(sys.flags.dont_write_bytecode, "run as python -B")
    manifest = json.loads((EXP / "input_manifest.json").read_text())
    table5 = json.loads((FRESH / "input_manifest.json").read_text())
    check_hashes(manifest)
    environment()
    base = np.frombuffer(BANK.read_bytes(), dtype=np.uint8).reshape(27, 256)
    need(sha(base.tobytes()) == manifest["hosts"]["1"]["references.bin"], "refs.bin")
    need(len({bytes(r) for r in base}) == 27, "27 distinct base tables")
    weights = np.array([json.loads(RARE.read_text())["counts"][str(c)] for c in range(27)], dtype=np.int64)
    need(int(weights.sum()) == TOTAL and int(weights[0]) == 34 and int(weights[1:].min()) * 100 > TOTAL, "class law")
    note(f"law: total {TOTAL}, class 0 at 34 rows, smallest other class {int(weights[1:].min())} rows "
         f"({100 * int(weights[1:].min()) / TOTAL:.4f}% > 1%), so a correct declaration needs classes 1-26 drawn; "
         f"Table 5 omitted classes 0, 9, 18 carry {int(weights[[0, 9, 18]].sum())}/{TOTAL} = "
         f"{100 * int(weights[[0, 9, 18]].sum()) / TOTAL:.3f}%")
    self_test_statistics()
    streams = load_streams(manifest, table5, base, weights)
    results = score_fixed27(streams, base, weights)
    t5results = selfcheck_table5(streams, base, weights)

    graded = [g for h in HOSTS for tr in TRIALS for arm in ARMS for p in POLICIES for g in results[h, tr, arm, p]["graded"]]
    index = {(g["host"], g["trial"], g["arm"], g["policy"], g["limit_ns"]): g for g in graded}
    t5index = {(g["host"], g["trial"], g["arm"], g["policy"], g["limit_ns"]): g
               for r in t5results.values() for g in r["graded"]}
    summary = summarize(graded)
    paired = pair(index, results)
    paired_sum = pair_summary(paired)
    replication = replicate(index, results, t5index, t5results)
    column = table5_column(index, t5index)
    extra = posthoc(index, results, paired)

    report = []
    totals = [crosscheck("graded_endpoints.csv", graded, ("host", "trial", "arm", "policy", "limit_ns"), report),
              crosscheck("summary.csv", [s for s in summary if s["scope"] == "pooled"], ("arm", "policy", "limit_s"), report),
              crosscheck("paired.csv", paired, ("arm", "limit_s", "host", "trial"), report),
              crosscheck("paired_summary.csv", [s for s in paired_sum if s["scope"] == "pooled"], ("arm", "limit_s"), report),
              crosscheck("replication.csv", replication, ("host", "trial", "arm", "limit_s"), report)]
    note(f"cross-check with the outputs of the pre-registered ../score.py: {sum(t[0] for t in totals):,} shared values "
         f"compared in 5 files, {sum(t[1] for t in totals)} mismatches")
    check_posthoc_audits(results, streams, index, report)
    slow = [(k, i + 1, d.work) for k, r in results.items() for i, d in enumerate(r["draws"])
            if d.action in ("C", "G") and d.work > CEILING_NS]
    note("proofs whose recorded work exceeds 32 ms (the ceiling is checked inside the policy before the work "
         "timer stops): " + "; ".join(f"server{k[0]} trial {k[1]} {k[2]} {k[3]} t={t}: {w / 1e6:.4f} ms, admitted at "
                                      f"45 s: {t <= index[k[0], k[1], k[2], k[3], BUDGETS[1]]['draws']}"
                                      for k, t, w in slow))

    write_csv("graded_endpoints.csv", graded)
    write_csv("summary.csv", summary)
    write_csv("paired.csv", paired)
    write_csv("paired_summary.csv", paired_sum)
    write_csv("replication.csv", replication)
    write_csv("table5_column.csv", column)
    write_csv("posthoc.csv", extra)
    write_csv("crosscheck.csv", report)

    prim = next(s for s in paired_sum if (s["arm"], s["limit_s"], s["scope"]) == ("full", 45.0, "pooled"))
    print(f"PRIMARY full 45 s: fixed27 {prim['fixed27_correct']}/16, dynamic {prim['dynamic_correct']}/16; "
          f"both {prim['both_correct']}, fixed27 only {prim['fixed27_only']}, dynamic only {prim['dynamic_only']}, "
          f"neither {prim['neither']}; exact McNemar p = {prim['mcnemar_exact_p']}")
    for s in summary:
        if s["scope"] == "pooled":
            print(s["arm"], s["policy"], s["limit_s"], f"correct {s['correct']}/16 [{s['correct_ci95_lo']}, "
                  f"{s['correct_ci95_hi']}]", f"false {s['false']}", f"cpu {s['cpu']}", f"horizon {s['horizon']}",
                  f"mean draws {s['mean_draws']}", f"old-with-one {s['old_with_one']}/{s['old']}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    try:
        main()
    except Reject as exc:
        print(f"REJECT: {exc}", file=sys.stderr)
        sys.exit(1)
