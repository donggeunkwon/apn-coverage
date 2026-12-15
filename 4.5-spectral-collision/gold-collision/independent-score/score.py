import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
JOBS = ROOT / "build" / "gold-collision"
TABLE5 = ROOT / "4.4-fresh-coordinates" / "reference-policies"

SEED = 2026121301
NB, SIZE = 7, 128
MODULUS = 0x83
EXPONENTS = (3, 9)
TD_VALUE = (6258, 6090)
H = 8192
HOSTS = (1, 2)
TRIALS = tuple(range(8))
LAWS = ("L2", "L16", "L256")
G256 = (128, 16, 1)
POLICIES = ("S", "M", "T")
CONTROL = {"S": "first_class_only", "M": "all_classes", "T": "all_classes"}
MAX_REFS = 64
CEIL_NS = 32_000_000
CAP = 262_144
BUDGETS = (1_500_000_000, 45_000_000_000)
EPS = Fraction(1, 100)
ALPHA = Fraction(5, 1000)
TRACE_HEADER = ("arm,policy,t,action,anchor,ref,key,comparisons,outcomes,compared,attempts,cmp_ns,y,active,"
                "active_n,active_y,work_ns,elapsed_ns,A,B,C,c0").split(",")
END_HEADER = "host,trial,arm,policy,limit_ns,draws,actual_ns,reason".split(",")
OUTCOMES = "GULD"
ACTIONS = "RPGUDAX"


class Reject(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise Reject(msg)


def note(msg):
    print(msg, flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def data_file(name):
    return not name.endswith((".md", ".py", ".cpp", ".hpp", ".sh"))


def check_hashes(man):
    sources = {rel: digest for rel, digest in man["read_only_sources_sha256"].items() if data_file(rel)}
    for rel, digest in sources.items():
        need(sha((ROOT / rel).read_bytes()) == digest, f"read-only source {rel} changed")
    for name, digest in man["pre_freeze_outputs_sha256"].items():
        need(sha((EXP / name).read_bytes()) == digest, f"pre-freeze table {name} changed")
    sent = 0
    for h in HOSTS:
        for name, digest in man["hosts"][str(h)].items():
            if data_file(name):
                need(sha((JOBS / f"host{h}" / name).read_bytes()) == digest, f"bundle file host{h}/{name}")
                sent += 1
    for name, digest in man["local_oracle_sha256"].items():
        need(sha((JOBS / name).read_bytes()) == digest, f"label file {name}")
    env = []
    for h in HOSTS:
        lines = (EXP / f"server{h}_metadata.txt").read_text(encoding="ascii").splitlines()
        need(lines[0] == f"server{h}", f"server{h} metadata host name")
        listed = {}
        for line in lines:
            digest, _, name = line.partition("  ")
            if len(digest) == 64 and name:
                listed[name] = digest
        need(listed == man["hosts"][str(h)], f"server{h} metadata hash lines differ from the manifest")
        old = (TABLE5 / f"server{h}_metadata.txt").read_text(encoding="ascii").splitlines()
        start = [x for x in lines if x.startswith("start ")]
        end = [x for x in lines if x.startswith("end ")]
        need(len(start) == 1 and len(end) == 1, f"server{h} start/end lines")
        env.append(f"server{h}: {' | '.join(lines[1:4])}; same kernel, g++ and CPU lines as Table 5: "
                   f"{lines[1:4] == old[1:4]}; {start[0]}; {end[0]}")
    note(f"hashes: {len(sources)} read-only data sources, {len(man['pre_freeze_outputs_sha256'])} "
         f"pre-freeze tables, {sent} sent data files, {len(man['local_oracle_sha256'])} label files and "
         f"2 x {len(man['hosts']['1'])} server metadata hash lines match input_manifest.json")
    for line in env:
        note(line)


def gf_mul(a, b):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & SIZE:
            a ^= MODULUS
    return out


def power_lut(e):
    out = np.zeros(SIZE, dtype=np.uint8)
    for x in range(SIZE):
        y = 1
        for _ in range(e):
            y = gf_mul(y, x)
        out[x] = y
    return out


def generator(law, host, trial, component):
    return np.random.default_rng(np.random.SeedSequence([SEED, law, host, trial, component]))


def linear_luts(cols):
    cols = np.asarray(cols, dtype=np.uint8)
    lut = np.zeros((len(cols), SIZE), dtype=np.uint8)
    for j in range(NB):
        half = 1 << j
        lut[:, half:2 * half] = lut[:, :half] ^ cols[:, j, None]
    return lut


def sample_gl(gen, count):
    lut = np.zeros((count, SIZE), dtype=np.uint8)
    covered = np.zeros((count, SIZE), dtype=bool)
    covered[:, 0] = True
    rows = np.arange(count)
    for j in range(NB):
        col = gen.integers(SIZE, size=count, dtype=np.uint8)
        again = covered[rows, col]
        while again.any():
            col[again] = gen.integers(SIZE, size=int(again.sum()), dtype=np.uint8)
            again = covered[rows, col]
        half = 1 << j
        lut[:, half:2 * half] = lut[:, :half] ^ col[:, None]
        covered[rows[:, None], lut[:, half:2 * half]] = True
    return lut


def sample_affine(gen, count):
    raw = gen.integers(SIZE, size=(count, NB + 1), dtype=np.uint8)
    return linear_luts(raw[:, :NB]) ^ raw[:, NB, None]


def regenerate(law, host, trial, bases):
    labels = (generator(law, host, trial, 0).integers(256, size=H) < G256[law]).astype(np.uint8)
    a = sample_gl(generator(law, host, trial, 1), H)
    b = sample_gl(generator(law, host, trial, 2), H)
    r = sample_affine(generator(law, host, trial, 3), H)
    inner = np.take_along_axis(bases[labels], a.astype(np.intp), axis=1)
    return labels, np.take_along_axis(b, inner.astype(np.intp), axis=1) ^ r


X = np.arange(SIZE)
PARITY = np.array([bin(v).count("1") & 1 for v in range(SIZE)], dtype=np.uint8)
ORTHOGONAL = PARITY[X[:, None] & X[None, :]].astype(bool)
UNITS = 1 << np.arange(NB)
NONZERO = np.arange(1, SIZE)
PLANES_1 = np.arange(2, SIZE, 2)
SHIFT_1 = X[None, :] ^ PLANES_1[:, None]


def ortho_batch(luts):
    f = np.asarray(luts).astype(np.intp)
    span = (f[:, NONZERO[:, None] ^ UNITS[None, :]] ^ f[:, UNITS][:, None, :]
            ^ f[:, NONZERO][:, :, None] ^ f[:, :1][:, :, None])
    hit = ORTHOGONAL[span[:, :, 0]]
    for j in range(1, NB):
        hit |= ORTHOGONAL[span[:, :, j]]
    hit[:, :, 0] = True
    normal = ~hit
    need(np.all(normal.sum(axis=2) == 1), "a table is not quadratic APN (normal not unique)")
    pi = np.zeros((len(f), SIZE), dtype=np.uint8)
    pi[:, 1:] = normal.argmax(axis=2)
    return pi


def t1_batch(pi):
    first = pi ^ pi[:, X ^ 1]
    second = np.sort(first[:, None, :] ^ first[:, SHIFT_1], axis=2)
    distinct = 1 + (second[:, :, 1:] != second[:, :, :-1]).sum(axis=2)
    return (SIZE - distinct).sum(axis=1)


def odds_vector(pi):
    pi = np.asarray(pi, dtype=np.int64)
    hist = np.zeros(SIZE // 2 + 1, dtype=np.int64)
    for a in range(1, SIZE):
        cnt = np.bincount(pi ^ pi[X ^ a], minlength=SIZE)
        need(np.all(cnt % 2 == 0), "odd solution count")
        hist += np.bincount(cnt // 2, minlength=SIZE // 2 + 1)
    return hist


def td_all(pi):
    pi = np.asarray(pi, dtype=np.int64)
    out = np.zeros(SIZE - 1, dtype=np.int64)
    for d in range(1, SIZE):
        first = pi ^ pi[X ^ d]
        bs = X[(X > 0) & (X < (X ^ d))]
        second = np.sort(first[None, :] ^ first[X[None, :] ^ bs[:, None]], axis=1)
        out[d - 1] = int((SIZE - (1 + (second[:, 1:] != second[:, :-1]).sum(axis=1))).sum())
    return out


def fnv64(values):
    h = 1469598103934665603
    for v in values:
        for byte in int(v).to_bytes(4, "little"):
            h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def base_facts(man):
    bases = np.stack([power_lut(e) for e in EXPONENTS])
    facts = {}
    for c in (0, 1):
        need(sha(bases[c].tobytes()) == man["bases"][f"class{c}"]["sha256"], f"base table {c} hash")
        ddt = max(int(np.bincount(bases[c][X ^ a] ^ bases[c], minlength=SIZE).max()) for a in range(1, SIZE))
        need(ddt == 2, f"base {c} is not APN")
        pi = ortho_batch(bases[c][None])[0]
        odds = odds_vector(pi)
        cells = {str(2 * k): int(v) for k, v in enumerate(odds) if v}
        need(cells == man["bases"][f"class{c}"]["odds_cells"], f"base {c} ODDS")
        td = td_all(pi)
        need(set(td.tolist()) == {TD_VALUE[c]}, f"base {c} T_d")
        facts[c] = (odds, td)
    need(np.array_equal(facts[0][0], facts[1][0]), "the two base ODDS differ")
    keys = {"S": {0: fnv64(facts[0][0]), 1: fnv64(facts[1][0])}}
    keys["M"] = keys["S"]
    keys["T"] = {c: fnv64(list(facts[c][0]) + sorted(facts[c][1].tolist())) for c in (0, 1)}
    need(keys["T"][0] != keys["T"][1], "T keys of the two classes coincide")
    note(f"bases: x^3 and x^9 mod x^7+x+1 reproduce the manifest hashes, are APN, have equal ODDS "
         f"{ {k: v for k, v in sorted(cells.items(), key=lambda kv: int(kv[0]))} } and T_d = 6,258 / 6,090 "
         f"in all 127 directions; expected key hashes: S/M {keys['S'][0]}, T class0 {keys['T'][0]}, "
         f"T class1 {keys['T'][1]}")
    return bases, facts[0][0], keys


def build_streams(man, bases, odds_ref):
    streams = {}
    t1_counts = Counter()
    sampled = 0
    pick = np.random.default_rng(np.random.SeedSequence([SEED, 7777]))
    for h in HOSTS:
        for law, arm in enumerate(LAWS):
            for trial in TRIALS:
                labels, tables = regenerate(law, h, trial, bases)
                need(sha(tables.tobytes()) == man["hosts"][str(h)][f"{arm}-{trial}.bin"],
                     f"regenerated stream host{h} {arm}-{trial} differs from the sent file")
                label_name = f"oracle-{h}-{arm}-{trial}.bin"
                need(sha(labels.tobytes()) == man["local_oracle_sha256"][label_name], f"labels {label_name}")
                need((JOBS / label_name).read_bytes() == labels.tobytes(), f"label file {label_name} bytes")
                t1 = np.concatenate([t1_batch(ortho_batch(tables[s:s + 1024])) for s in range(0, H, 1024)])
                expected = np.where(labels == 1, TD_VALUE[1], TD_VALUE[0])
                need(np.array_equal(t1, expected), f"T_1 disagrees with a label in host{h} {arm}-{trial}")
                t1_counts.update(zip(labels.tolist(), t1.tolist()))
                for c in (0, 1):
                    idx = np.flatnonzero(labels == c)
                    for i in sorted(pick.choice(idx, size=min(8, len(idx)), replace=False).tolist()):
                        pi = ortho_batch(tables[i][None])[0]
                        need(np.array_equal(odds_vector(pi), odds_ref), f"ODDS of host{h} {arm}-{trial} draw {i + 1}")
                        need(set(td_all(pi).tolist()) == {TD_VALUE[c]}, f"T_d of host{h} {arm}-{trial} draw {i + 1}")
                        sampled += 1
                streams[h, arm, trial] = (law, labels, tables)
    distinct = len({t.tobytes() for v in streams.values() for t in v[2]})
    need(distinct == man["distinct_tables"]["distinct"] == len(HOSTS) * len(LAWS) * len(TRIALS) * H,
         "distinct table count")
    note(f"streams: 48 regenerated stream files and 48 label files reproduce the committed SHA-256; "
         f"{distinct:,} distinct tables; T_1 of every table equals its label's class value "
         f"(label 0 -> 6258: {t1_counts[0, 6258]:,}, label 1 -> 6090: {t1_counts[1, 6090]:,}); "
         f"ODDS and the full T_d multiset recomputed on {sampled} sampled tables")
    return streams


def parse_columns(text):
    need(len(text) == 2 * NB, f"bad column string {text!r}")
    return [int(text[2 * i:2 * i + 2], 16) for i in range(NB)]


def gf2_rank(cols):
    c = np.asarray(cols, dtype=np.uint8).copy()
    rows = np.arange(len(c))
    rank = np.zeros(len(c), dtype=np.int64)
    for bit in range(NB - 1, -1, -1):
        has = ((c >> bit) & 1).astype(bool)
        found = has.any(axis=1)
        pivot = c[rows, has.argmax(axis=1)]
        c = np.where(has & found[:, None], c ^ pivot[:, None], c)
        rank += found
    return rank


def check_witnesses(draws, targets, a_cols, b_cols, c_cols, c0):
    full = (gf2_rank(a_cols) == NB) & (gf2_rank(b_cols) == NB)
    a, b, c = linear_luts(a_cols), linear_luts(b_cols), linear_luts(c_cols)
    lhs = np.take_along_axis(targets, a.astype(np.intp), axis=1)
    rhs = np.take_along_axis(b, draws.astype(np.intp), axis=1) ^ c ^ np.asarray(c0, dtype=np.uint8)[:, None]
    return full & np.all(lhs == rhs, axis=1)


def read_rows(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    rows = list(csv.reader(io.StringIO(raw.decode("ascii"))))
    return rows[0], rows[1:]


def ints(text):
    return [int(v) for v in text.split("|")] if text else []


def replay(policy, law, rows, labels, tables, keys):
    g = G256[law]
    refs = []
    lists = {}
    raw = set()
    seen = [False, False]
    zrun = n = ones = 0
    num = [1, 1, 1]
    den = 1
    mix_max = 1.0
    first_cross = None
    rec = defaultdict(list)
    witnesses = []
    costs = []
    for i, r in enumerate(rows):
        t = i + 1
        (_, _, t_txt, act, anchor, ref, key, m_txt, outs_txt, comp_txt, att_txt, ns_txt,
         y_txt, on_txt, n_txt, ones_txt, work_txt, elapsed_txt, a_txt, b_txt, c_txt, c0_txt) = r
        need(int(t_txt) == t, f"t={t} draw index")
        c = int(labels[i])
        old = seen[c]
        seen[c] = True
        m = int(m_txt)
        outs = outs_txt.split("|") if outs_txt else []
        comp, att, cns = ints(comp_txt), ints(att_txt), ints(ns_txt)
        need(len(outs) == len(comp) == len(att) == len(cns) == m, f"t={t} comparison fields")
        need(all(o in OUTCOMES for o in outs), f"t={t} outcome symbols")
        work, elapsed = int(work_txt), int(elapsed_txt)
        need(sum(cns) <= work, f"t={t} comparison CPU exceeds the draw CPU")
        for o, a, ns in zip(outs, att, cns):
            need(0 <= a <= CAP and (o != "L" or a == CAP) and (o != "D" or ns > CEIL_NS), f"t={t} outcome {o}")
        rel = []
        b = tables[i].tobytes()
        dup = b in raw
        raw.add(b)
        if dup:
            need(act == "R" and m == 0 and key == "" and int(ref) == -1 and int(anchor) == -1, f"t={t} raw repeat")
            y = 0
        else:
            need(act != "R", f"t={t} R without a byte-identical earlier table")
            need(key == keys[policy][c], f"t={t} key hash {key} is not the {policy} key of label {c}")
            k = c if policy == "T" else "odds"
            if act == "D" and m == 0:
                need(work > CEIL_NS and int(ref) == -1 and int(anchor) == -1, f"t={t} key deadline")
                y = 1
            elif k not in lists:
                need(act == "P" and m == 0 and int(ref) == len(refs) and int(anchor) == -1, f"t={t} promotion")
                refs.append((t, c))
                lists[k] = [len(refs) - 1]
                y = 1
            else:
                order = lists[k]
                need(m >= 1 and comp == order[:m], f"t={t} compared {comp}, expected a prefix of {order}")
                need("G" not in outs[:-1], f"t={t} continued after a verified map")
                rel = ["same" if refs[j][1] == c else "cross" for j in comp]
                if outs[-1] == "G":
                    j = comp[-1]
                    need(act == "G" and int(ref) == j and int(anchor) == refs[j][0], f"t={t} matched reference")
                    need(refs[j][1] == c, f"t={t} verified map between two labels")
                    witnesses.append((i, refs[j][0] - 1, a_txt, b_txt, c_txt, int(c0_txt)))
                    y = 0
                    if policy == "M":
                        order.remove(j)
                        order.insert(0, j)
                else:
                    need(m == len(order) and int(anchor) == -1, f"t={t} a reference was not compared")
                    if policy == "M":
                        if len(order) < MAX_REFS:
                            need(act == "A" and int(ref) == len(refs), f"t={t} archive")
                            refs.append((t, c))
                            order.insert(0, len(refs) - 1)
                        else:
                            need(act == "X" and int(ref) == -1, f"t={t} archive cap")
                    else:
                        need(act == ("D" if outs[-1] == "D" else "U") and int(ref) == -1, f"t={t} action {act}")
                    y = 1
        need(int(y_txt) == y, f"t={t} score {y_txt}, replay {y}")
        need(y == 1 or old, f"t={t} zero score on the first draw of a class")
        need(act == "G" or (a_txt == b_txt == c_txt == c0_txt == ""), f"t={t} witness fields without a map")
        on = t > 32 and zrun >= 64
        if on:
            n += 1
            ones += y
            den *= 396
            num = [0, num[1] * 99, num[2] * 198] if y else [num[0] * 400, num[1] * 399, num[2] * 398]
            mix_max = max(mix_max, (num[0] + num[1] + num[2]) / (3 * den))
        zrun = 0 if y else zrun + 1
        need((int(on_txt), int(n_txt), int(ones_txt)) == (int(on), n, ones), f"t={t} gate or active counts")
        if first_cross is None and t % 16 == 0 and num[0] + num[1] + num[2] >= 600 * den:
            first_cross = t
        need(elapsed - (rec["elapsed"][-1] if rec["elapsed"] else 0) >= work, f"t={t} elapsed CPU")
        for pos, (rr, o, a, ns) in enumerate(zip(rel, outs, att, cns)):
            costs.append((rr, "first" if pos == 0 else "later", o, a, ns))
        rec["y"].append(y)
        rec["on"].append(int(on))
        rec["act"].append(act)
        rec["cls"].append(c)
        rec["old"].append(int(old))
        rec["cmp"].append(Counter(f"{rr}_{o}" for rr, o in zip(rel, outs)))
        rec["ncmp"].append(m)
        rec["refs"].append(len(refs))
        rec["maxlist"].append(max((len(v) for v in lists.values()), default=0))
        rec["keys"].append(len(lists))
        rec["work"].append(work)
        rec["elapsed"].append(elapsed)
        rec["mix_max"].append(mix_max)
        if first_cross is not None:
            need(t == len(rows), "ledger continues after the first crossing")
    rec["first_cross"] = first_cross
    rec["first_ref_class"] = refs[0][1] if refs else ""
    return rec, witnesses, costs


def endpoints(rec, nrows):
    out = []
    first = rec["first_cross"]
    for budget in BUDGETS:
        over = next((t for t, e in enumerate(rec["elapsed"], 1) if e > budget), None)
        if first is not None and (over is None or first < over):
            out.append((budget, "crossing", first, rec["elapsed"][first - 1]))
        elif over is not None:
            out.append((budget, "cpu", over - 1, rec["elapsed"][over - 1]))
        else:
            need(nrows == H, "ledger ends before the horizon without an endpoint")
            out.append((budget, "horizon", H, rec["elapsed"][H - 1]))
    stop = min(t for t in (first, H, next((t for t, e in enumerate(rec["elapsed"], 1) if e > BUDGETS[1]), None))
               if t is not None)
    need(nrows == stop, f"ledger length {nrows}, expected {stop}")
    return out


def ideal(labels, law, kind):
    seen = [False, False]
    zrun = 0
    num, den = [1, 1, 1], 1
    ys = []
    decl = None
    for t, c in enumerate(labels.tolist(), 1):
        new = not seen[c]
        seen[c] = True
        y = int(new) if kind == "all_classes" else int(t == 1 or c != int(labels[0]))
        ys.append(y)
        if decl is None:
            if t > 32 and zrun >= 64:
                den *= 396
                num = [0, num[1] * 99, num[2] * 198] if y else [num[0] * 400, num[1] * 399, num[2] * 398]
            if t % 16 == 0 and sum(num) >= 600 * den:
                decl = t
        zrun = 0 if y else zrun + 1
    draws = decl if decl is not None else H
    unseen = unseen_weight(labels, law, draws)
    return dict(draws=draws, reason="crossing" if decl else "horizon",
                correct=int(bool(decl) and unseen * 100 <= 256), false=int(bool(decl) and unseen * 100 > 256),
                unseen_weight=unseen, ys=ys)


def unseen_weight(labels, law, d):
    g = G256[law]
    drawn = set(labels[:d].tolist())
    return (0 if 0 in drawn else 256 - g) + (0 if 1 in drawn else g)


def score_all(man, streams, keys):
    graded, costs, work = [], defaultdict(list), defaultdict(list)
    controls = {}
    proofs = decisions = 0
    ychecks = []
    for h in HOSTS:
        for trial in TRIALS:
            header, rows = read_rows(EXP / f"server{h}_trace-{trial}.csv.gz")
            need(header == TRACE_HEADER, f"server{h} trace-{trial} header")
            eh, ends = read_rows(EXP / f"server{h}_end-{trial}.csv")
            need(eh == END_HEADER and len(ends) == 18, f"server{h} end-{trial} header or length")
            order = [(LAWS[(trial + h + i) % 3], POLICIES[(trial + h + j) % 3]) for i in range(3) for j in range(3)]
            groups = []
            for r in rows:
                if not groups or groups[-1][0] != (r[0], r[1]):
                    groups.append(((r[0], r[1]), []))
                groups[-1][1].append(r)
            need([gk for gk, _ in groups] == order, f"server{h} trial {trial}: campaign order")
            need([(e[2], e[3]) for e in ends] == [x for x in order for _ in BUDGETS], f"server{h} end-{trial} order")
            for arm in LAWS:
                law, labels, _ = streams[h, arm, trial]
                controls[h, arm, trial] = {k: ideal(labels, law, k) for k in ("all_classes", "first_class_only")}
            for (arm, policy), grp in groups:
                law, labels, tables = streams[h, arm, trial]
                rec, wit, cst = replay(policy, law, grp, labels, tables, keys)
                decisions += len(grp)
                if wit:
                    src = np.stack([tables[i] for i, *_ in wit])
                    tgt = np.stack([tables[j] for _, j, *_ in wit])
                    ok = check_witnesses(src, tgt, [parse_columns(w[2]) for w in wit], [parse_columns(w[3]) for w in wit],
                                         [parse_columns(w[4]) for w in wit], [w[5] for w in wit])
                    need(bool(ok.all()), f"server{h} trial {trial} {arm} {policy}: {int((~ok).sum())} witnesses fail")
                    proofs += len(wit)
                for cc in cst:
                    costs[arm, policy].append(cc)
                for act, w in zip(rec["act"], rec["work"]):
                    work[arm, policy].append((act, w))
                mine = [e for e in ends if (e[2], e[3]) == (arm, policy)]
                ctrl = controls[h, arm, trial][CONTROL[policy]]
                ychecks.append(dict(law=arm, policy=policy, host=h, trial=trial,
                                    equal=rec["y"] == ctrl["ys"][:len(rec["y"])]))
                for (budget, why, d, actual), e in zip(endpoints(rec, len(grp)), mine):
                    need([int(e[0]), int(e[1]), int(e[4]), int(e[5]), int(e[6]), e[7]] == [h, trial, budget, d, actual, why],
                         f"server{h} trial {trial} {arm} {policy} {budget}: end row {e} vs replay {(d, actual, why)}")
                    graded.append(grade(h, trial, arm, law, policy, budget, why, d, actual, rec, labels, ctrl))
    need(len(graded) == len(HOSTS) * len(TRIALS) * len(LAWS) * len(POLICIES) * 2, "endpoint count")
    return graded, controls, costs, work, proofs, decisions, ychecks


def grade(h, trial, arm, law, policy, budget, why, d, actual, rec, labels, ctrl):
    unseen = unseen_weight(labels, law, d)
    correct = why == "crossing" and unseen * 100 <= 256
    pre = slice(0, d)
    y, cls, old, act = rec["y"][pre], rec["cls"][pre], rec["old"][pre], rec["act"][pre]
    comp = Counter()
    for cc in rec["cmp"][pre]:
        comp.update(cc)
    g_idx = np.flatnonzero(labels == 1)
    first_g = int(g_idx[0]) + 1 if len(g_idx) and g_idx[0] < d else ""
    acts = Counter(act)
    row = dict(host=h, trial=trial, law=arm, p=f"{G256[law]}/256", policy=policy, limit_ns=budget, reason=why, draws=d,
               correct=int(correct), false=int(why == "crossing" and not correct), unseen_weight=unseen,
               g_seen=int(1 in set(cls)), first_g=first_g, first_class=int(labels[0]),
               first_ref_class=rec["first_ref_class"], actual_cpu_ms=actual / 1e6,
               old=sum(old), old_with_one=sum(yy for yy, oo in zip(y, old) if oo),
               g_repeat=sum(1 for cc, oo in zip(cls, old) if oo and cc == 1),
               g_repeat_y1=sum(yy for yy, cc, oo in zip(y, cls, old) if oo and cc == 1),
               f_repeat=sum(1 for cc, oo in zip(cls, old) if oo and cc == 0),
               f_repeat_y1=sum(yy for yy, cc, oo in zip(y, cls, old) if oo and cc == 0),
               active=sum(rec["on"][pre]), active_y=sum(yy for yy, on in zip(y, rec["on"][pre]) if on),
               **{a: acts[a] for a in ACTIONS},
               refs_observed=rec["refs"][d - 1] if d else 0, refs_max_key=rec["maxlist"][d - 1] if d else 0,
               keys=rec["keys"][d - 1] if d else 0, comparisons=sum(rec["ncmp"][pre]),
               **{f"{rr}_{o}": comp[f"{rr}_{o}"] for rr in ("same", "cross") for o in OUTCOMES},
               mixture_max=rec["mix_max"][d - 1] if d else 1.0,
               control=CONTROL[policy], control_draws=ctrl["draws"], control_reason=ctrl["reason"],
               scores_equal_control=int(y == ctrl["ys"][:d]),
               same_endpoint_as_control=int((why == "crossing" and ctrl["reason"] == "crossing" and d == ctrl["draws"])
                                            or (why == "horizon" and ctrl["reason"] == "horizon")))
    return row


def binom_ge(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def binom_le(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def bisect(f):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k, n, level=0.95):
    tail = (1 - level) / 2
    lower = 0.0 if k == 0 else bisect(lambda p: binom_ge(k, n, p) - tail)
    upper = 1.0 if k == n else bisect(lambda p: tail - binom_le(k, n, p))
    return lower, upper


def two_host(k1, n1, k2, n2):
    a, b = clopper_pearson(k1, n1, 0.975), clopper_pearson(k2, n2, 0.975)
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def self_test():
    from scipy.stats import beta
    worst = 0.0
    for n in (8, 16):
        for k in range(n + 1):
            for level in (0.95, 0.975):
                lo, hi = clopper_pearson(k, n, level)
                a = (1 - level) / 2
                ref_lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
                ref_hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
                worst = max(worst, abs(lo - ref_lo), abs(hi - ref_hi))
    need(worst < 1e-9, f"Clopper-Pearson differs from scipy by {worst}")
    lo, hi = clopper_pearson(15, 16)
    need((round(100 * lo, 2), round(100 * hi, 2)) == (69.77, 99.84), "Table 5 15/16 interval")
    lo, hi = two_host(8, 8, 7, 8)
    need((round(100 * lo, 2), round(100 * hi, 2)) == (50.14, 99.92), "Table 5 two-host interval")
    need(mcnemar(0, 16) == 2 / 2 ** 16 and mcnemar(3, 5) == 0.7265625 and holm([0.25, 0.5, 0.125]) == [0.5, 0.5, 0.375],
         "McNemar or Holm self-test")
    note(f"statistics self-test: Clopper-Pearson bounds agree with scipy.stats.beta to {worst:.1e}; "
         f"Table 5 intervals 69.77-99.84% (15/16) and 50.14-99.92% (8/8, 7/8) reproduced")


def summarize(graded, controls):
    out = []
    for arm in LAWS:
        law = LAWS.index(arm)
        for policy in sorted(POLICIES):
            for budget in BUDGETS:
                rs = [x for x in graded if (x["law"], x["policy"], x["limit_ns"]) == (arm, policy, budget)]
                dec = [x for x in rs if x["reason"] == "crossing"]
                ok = sum(x["correct"] for x in rs)
                k1 = sum(x["correct"] for x in rs if x["host"] == 1)
                k2 = sum(x["correct"] for x in rs if x["host"] == 2)
                n1 = sum(x["host"] == 1 for x in rs)
                n2 = sum(x["host"] == 2 for x in rs)
                lo, hi = clopper_pearson(ok, len(rs))
                h1, h2 = clopper_pearson(k1, n1), clopper_pearson(k2, n2)
                c_lo, c_hi = two_host(k1, n1, k2, n2)
                fz = sum(x["false"] for x in rs)
                old = sum(x["old"] for x in rs)
                out.append(dict(
                    law=arm, p=f"{G256[law]}/256", policy=policy, limit_s=budget / 1e9, streams=len(rs), correct=ok,
                    cp95_low=round(lo, 4), cp95_high=round(hi, 4),
                    correct_host1=k1, cp95_host1_low=round(h1[0], 4), cp95_host1_high=round(h1[1], 4),
                    correct_host2=k2, cp95_host2_low=round(h2[0], 4), cp95_host2_high=round(h2[1], 4),
                    two_host_cons95_low=round(c_lo, 4), two_host_cons95_high=round(c_hi, 4),
                    false=fz, false_cp95_high=round(clopper_pearson(fz, len(rs))[1], 4),
                    cpu=sum(x["reason"] == "cpu" for x in rs), horizon=sum(x["reason"] == "horizon" for x in rs),
                    mean_draws=round(mean(x["draws"] for x in rs), 2),
                    mean_cpu_ms=round(mean(x["actual_cpu_ms"] for x in rs), 3),
                    decl_draws_mean=round(mean(x["draws"] for x in dec), 2) if dec else "",
                    decl_draws_median=median(x["draws"] for x in dec) if dec else "",
                    decl_cpu_ms_mean=round(mean(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
                    decl_cpu_ms_median=round(median(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
                    g_seen=sum(x["g_seen"] for x in rs), g_repeat=sum(x["g_repeat"] for x in rs),
                    g_repeat_y1=sum(x["g_repeat_y1"] for x in rs), f_repeat=sum(x["f_repeat"] for x in rs),
                    f_repeat_y1=sum(x["f_repeat_y1"] for x in rs), old=old,
                    old_with_one=sum(x["old_with_one"] for x in rs),
                    old_with_one_fraction=round(sum(x["old_with_one"] for x in rs) / old, 8) if old else "",
                    g_first=sum(x["first_class"] == 1 for x in rs),
                    refs_max_key=max(x["refs_max_key"] for x in rs), refs_observed=sum(x["refs_observed"] for x in rs),
                    keys_max=max(x["keys"] for x in rs), active=sum(x["active"] for x in rs),
                    active_y=sum(x["active_y"] for x in rs), comparisons=sum(x["comparisons"] for x in rs),
                    **{f"{rr}_{o}": sum(x[f"{rr}_{o}"] for x in rs) for rr in ("same", "cross") for o in OUTCOMES},
                    **{f"action_{a}": sum(x[a] for x in rs) for a in ACTIONS},
                    mixture_max=round(max(x["mixture_max"] for x in rs), 6),
                    scores_equal_control=sum(x["scores_equal_control"] for x in rs),
                    same_endpoint_as_control=sum(x["same_endpoint_as_control"] for x in rs)))
        for kind in ("all_classes", "first_class_only"):
            rs = [controls[h, arm, t][kind] for h in HOSTS for t in TRIALS]
            dec = [x for x in rs if x["reason"] == "crossing"]
            out.append(dict(law=arm, p=f"{G256[law]}/256", policy="ideal_" + kind, limit_s="draws only",
                            streams=len(rs), correct=sum(x["correct"] for x in rs),
                            false=sum(x["false"] for x in rs), horizon=sum(x["reason"] == "horizon" for x in rs),
                            mean_draws=round(mean(x["draws"] for x in rs), 2),
                            decl_draws_mean=round(mean(x["draws"] for x in dec), 2) if dec else "",
                            decl_draws_median=median(x["draws"] for x in dec) if dec else ""))
    return out


def paired(graded):
    rows = []
    for arm in LAWS:
        law = LAWS.index(arm)
        for budget in BUDGETS:
            res = {(x["host"], x["trial"], x["policy"]): x["correct"] for x in graded
                   if x["law"] == arm and x["limit_ns"] == budget}
            streams = sorted({(h, t) for h, t, _ in res})
            for a, b in (("S", "M"), ("T", "S"), ("T", "M")):
                cell = Counter((res[h, t, a], res[h, t, b]) for h, t in streams)
                ka, kb = cell[1, 1] + cell[1, 0], cell[1, 1] + cell[0, 1]
                la, ua = clopper_pearson(ka, len(streams), 0.975)
                lb, ub = clopper_pearson(kb, len(streams), 0.975)
                disc = {hh: Counter((res[hh, t, a], res[hh, t, b]) for h2, t in streams if h2 == hh) for hh in HOSTS}
                rows.append(dict(law=arm, p=f"{G256[law]}/256", limit_s=budget / 1e9, first=a, second=b,
                                 streams=len(streams), both=cell[1, 1], first_only=cell[1, 0], second_only=cell[0, 1],
                                 neither=cell[0, 0], mcnemar_p=mcnemar(cell[1, 0], cell[0, 1]),
                                 first_only_host1=disc[1][1, 0], second_only_host1=disc[1][0, 1],
                                 first_only_host2=disc[2][1, 0], second_only_host2=disc[2][0, 1],
                                 posthoc_diff_first_minus_second=round((ka - kb) / len(streams), 4),
                                 posthoc_cons95_diff_low=round(la - ub, 4), posthoc_cons95_diff_high=round(ua - lb, 4)))
    primary = [r for r in rows if (r["first"], r["second"], r["limit_s"]) == ("S", "M", 45.0)]
    for r, adj in zip(primary, holm([r["mcnemar_p"] for r in primary])):
        r["holm_p_primary"] = adj
    for r in rows:
        r.setdefault("holm_p_primary", "")
    return rows


def declaration_pairs(graded):
    rows = []
    for arm in LAWS:
        law = LAWS.index(arm)
        for budget in BUDGETS:
            res = {(x["host"], x["trial"], x["policy"]): x for x in graded if x["law"] == arm and x["limit_ns"] == budget}
            streams = sorted({(h, t) for h, t, _ in res})
            for a, b in (("S", "M"), ("T", "S"), ("T", "M")):
                both = [(res[h, t, a], res[h, t, b]) for h, t in streams
                        if res[h, t, a]["reason"] == res[h, t, b]["reason"] == "crossing"]
                d = [x["draws"] - y["draws"] for x, y in both]
                ms = [x["actual_cpu_ms"] - y["actual_cpu_ms"] for x, y in both]
                rows.append(dict(law=arm, p=f"{G256[law]}/256", limit_s=budget / 1e9, first=a, second=b,
                                 both_declared=len(both), first_earlier=sum(v < 0 for v in d),
                                 second_earlier=sum(v > 0 for v in d), same_draw=sum(v == 0 for v in d),
                                 draws_diff_mean=round(mean(d), 2) if d else "", draws_diff_median=median(d) if d else "",
                                 draws_diff_min=min(d) if d else "", draws_diff_max=max(d) if d else "",
                                 cpu_ms_diff_mean=round(mean(ms), 3) if ms else "",
                                 cpu_ms_diff_median=round(median(ms), 3) if ms else "",
                                 first_cpu_lower=sum(v < 0 for v in ms), second_cpu_lower=sum(v > 0 for v in ms)))
    return rows


def ideal_comparison(graded, ychecks):
    rows = []
    for arm in LAWS:
        for policy in sorted(POLICIES):
            yc = [x for x in ychecks if x["law"] == arm and x["policy"] == policy]
            for budget in BUDGETS:
                rs = [x for x in graded if (x["law"], x["policy"], x["limit_ns"]) == (arm, policy, budget)]
                cpu = [x for x in rs if x["reason"] == "cpu"]
                rows.append(dict(
                    law=arm, policy=policy, limit_s=budget / 1e9, control=CONTROL[policy], streams=len(rs),
                    ledger_scores_equal_control=sum(x["equal"] for x in yc),
                    admitted_scores_equal_control=sum(x["scores_equal_control"] for x in rs),
                    policy_declared=sum(x["reason"] == "crossing" for x in rs),
                    control_declared=sum(x["control_reason"] == "crossing" for x in rs),
                    same_endpoint=sum(x["same_endpoint_as_control"] for x in rs),
                    policy_cpu_abstained=len(cpu),
                    cpu_abstained_with_control_crossing=sum(x["control_reason"] == "crossing" for x in cpu),
                    cpu_abstained_admitted_draws_range=(f"{min(x['draws'] for x in cpu)}-{max(x['draws'] for x in cpu)}"
                                                        if cpu else ""),
                    control_draws_mean=round(mean(x["control_draws"] for x in rs), 2),
                    policy_draws_mean=round(mean(x["draws"] for x in rs), 2)))
    return rows


def eq3_table(graded):
    rows = []
    alpha = Decimal(ALPHA.numerator) / Decimal(ALPHA.denominator)
    for arm in LAWS:
        law = LAWS.index(arm)
        s = [x for x in graded if x["law"] == arm and x["policy"] == "S"]
        for ref_class in (0, 1):
            g_other = G256[law] if ref_class == 0 else 256 - G256[law]
            b = Fraction(g_other, 256)
            r_int = 0
            while 1 - (1 - EPS) ** (r_int + 1) <= b:
                r_int += 1
            r_real = math.log(1 - float(b)) / math.log(1 - float(EPS))
            streams = sorted({(x["host"], x["trial"]) for x in s if x["first_ref_class"] == ref_class})
            per = {bud: [x for x in s if x["limit_ns"] == bud and x["first_ref_class"] == ref_class] for bud in BUDGETS}
            bound = alpha ** r_int if r_int >= 1 else None
            rows.append(dict(
                law=arm, p=f"{G256[law]}/256", s_reference_class="F" if ref_class == 0 else "G",
                s_streams=len(streams), b=f"{g_other}/256", b_float=round(float(b), 8), r_real=round(r_real, 4),
                r_int=r_int, eq3_applies=int(r_int >= 1),
                bound_per_stream=f"{bound:.4E}" if bound is not None else "none (b < eps)",
                bound_per_stream_real_r=f"{alpha ** Decimal(r_real):.4E}" if r_int >= 1 else "",
                bound_all_streams=f"{len(streams) * bound:.4E}" if bound is not None and streams else "",
                declared_1p5=sum(x["reason"] == "crossing" for x in per[BUDGETS[0]]),
                correct_1p5=sum(x["correct"] for x in per[BUDGETS[0]]),
                declared_45=sum(x["reason"] == "crossing" for x in per[BUDGETS[1]]),
                correct_45=sum(x["correct"] for x in per[BUDGETS[1]]),
                other_class_repeats_45=sum(x["g_repeat" if ref_class == 0 else "f_repeat"] for x in per[BUDGETS[1]]),
                other_class_repeats_scored_1_45=sum(x["g_repeat_y1" if ref_class == 0 else "f_repeat_y1"]
                                                    for x in per[BUDGETS[1]]),
                active_45=sum(x["active"] for x in per[BUDGETS[1]]),
                active_y_45=sum(x["active_y"] for x in per[BUDGETS[1]]),
                max_mixture_capital_45=round(max((x["mixture_max"] for x in per[BUDGETS[1]]), default=1.0), 6)))
    return rows


def cost_tables(costs, work):
    cost_rows = []
    for (arm, policy), v in sorted(costs.items(), key=lambda kv: (LAWS.index(kv[0][0]), kv[0][1])):
        groups = defaultdict(list)
        for rr, pos, o, a, ns in v:
            groups[rr, pos, o].append((a, ns))
        for (rr, pos, o), vals in sorted(groups.items()):
            att = np.array([a for a, _ in vals])
            ms = np.array([x for _, x in vals]) / 1e6
            cost_rows.append(dict(law=arm, policy=policy, relation=rr, position=pos, outcome=o, comparisons=len(vals),
                                  attempts_median=float(np.median(att)), attempts_max=int(att.max()),
                                  cpu_ms_median=round(float(np.median(ms)), 4),
                                  cpu_ms_p90=round(float(np.quantile(ms, .9)), 4), cpu_ms_max=round(float(ms.max()), 4)))
    draw_rows = []
    for (arm, policy), v in sorted(work.items(), key=lambda kv: (LAWS.index(kv[0][0]), kv[0][1])):
        groups = defaultdict(list)
        for act, ns in v:
            groups["all"].append(ns)
            groups[act].append(ns)
        for act in ["all"] + sorted(k for k in groups if k != "all"):
            x = np.array(groups[act]) / 1e6
            draw_rows.append(dict(law=arm, policy=policy, action=act, draws=len(x), mean_ms=round(float(x.mean()), 4),
                                  median_ms=round(float(np.median(x)), 4), p90_ms=round(float(np.quantile(x, .9)), 4),
                                  max_ms=round(float(x.max()), 4)))
    return cost_rows, draw_rows


def same(a, b):
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-9)


def crosscheck(name, mine, keyf, fields=None):
    path = EXP / name
    theirs = list(csv.DictReader(path.open(encoding="ascii")))
    index = {keyf(r): r for r in mine}
    need(len(index) == len(mine) == len(theirs), f"{name}: row count {len(theirs)} vs {len(mine)}")
    compared = bad = 0
    examples = []
    for t in theirs:
        m = index.get(keyf(t))
        need(m is not None, f"{name}: no row for {keyf(t)}")
        for f in (fields or t.keys()):
            if f not in m:
                continue
            compared += 1
            if not same(m[f], t[f]):
                bad += 1
                if len(examples) < 5:
                    examples.append(f"{keyf(t)} {f}: {t[f]} vs {m[f]}")
    return dict(file=f"../{name}", rows=len(theirs), values_compared=compared, mismatches=bad,
                examples="; ".join(examples))


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="ascii") as f:
        fields = list(rows[0])
        for r in rows[1:]:
            fields += [k for k in r if k not in fields]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    need(sys.flags.dont_write_bytecode, "run as python -B")
    man = json.loads((EXP / "input_manifest.json").read_text(encoding="ascii"))
    check_hashes(man)
    self_test()
    bases, odds_ref, keys = base_facts(man)
    streams = build_streams(man, bases, odds_ref)
    graded, controls, costs, work, proofs, decisions, ychecks = score_all(man, streams, keys)
    note(f"ledgers: 144 campaigns in the registered order; {decisions:,} ledger decisions replayed (raw repeats, "
         f"reference archives and comparison order, actions, scores, gate, active counts, exact capitals, inspections, "
         f"first crossings) and 288 server endpoint rows (draws, thread CPU, reason) rebuilt exactly")
    note(f"witnesses: {proofs:,} returned verified maps valid on {proofs * SIZE:,} input identities "
         f"(A and B of rank 7 by GF(2) elimination); every map joins a draw and a reference with the same label")
    summary = summarize(graded, controls)
    pairs = paired(graded)
    decl = declaration_pairs(graded)
    ideal_rows = ideal_comparison(graded, ychecks)
    eq3 = eq3_table(graded)
    cost_rows, draw_rows = cost_tables(costs, work)
    ideal_flat = [dict(host=h, trial=t, law=arm, control=kind, **{k: v for k, v in controls[h, arm, t][kind].items()
                                                                   if k != "ys"})
                  for h in HOSTS for t in TRIALS for arm in LAWS for kind in ("all_classes", "first_class_only")]
    checks = [
        crosscheck("graded_endpoints.csv", graded, lambda r: (int(r["host"]), int(r["trial"]), r["law"], r["policy"],
                                                              int(r["limit_ns"]))),
        crosscheck("summary.csv", summary, lambda r: (r["law"], r["policy"], str(r["limit_s"]))),
        crosscheck("paired.csv", pairs, lambda r: (r["law"], float(r["limit_s"]), r["first"], r["second"])),
        crosscheck("declaration_pairs.csv", decl, lambda r: (r["law"], float(r["limit_s"]), r["first"], r["second"])),
        crosscheck("ideal_label_control.csv", ideal_flat, lambda r: (int(r["host"]), int(r["trial"]), r["law"],
                                                                     r["control"])),
        crosscheck("comparison_costs.csv", cost_rows, lambda r: (r["law"], r["policy"], r["relation"], r["position"],
                                                                 r["outcome"])),
        crosscheck("draw_cpu.csv", draw_rows, lambda r: (r["law"], r["policy"], r["action"])),
    ]
    total = sum(c["values_compared"] for c in checks)
    wrong = sum(c["mismatches"] for c in checks)
    note(f"cross-check with the outputs of the pre-registered ../score.py: {total:,} shared values in "
         f"{len(checks)} files, {wrong} mismatches")
    need(wrong == 0, "mismatch with ../score.py: " + " | ".join(c["examples"] for c in checks if c["mismatches"]))
    same_y = sum(x["equal"] for x in ychecks)
    note(f"post hoc: ledger scores equal the draw-only control (M, T: all_classes; S: first_class_only) on every "
         f"admitted draw in {same_y} of {len(ychecks)} campaigns")
    for r in eq3:
        note(f"post hoc Eq. (3), {r['law']} S reference {r['s_reference_class']} ({r['s_streams']} streams): b = {r['b']}, "
             f"r = {r['r_int']} (real {r['r_real']}), bound per stream {r['bound_per_stream']}; declared at 1.5 s "
             f"{r['declared_1p5']}, at 45 s {r['declared_45']}; largest mixture capital {r['max_mixture_capital_45']}")
    note("ALL CHECKS PASSED")
    save("graded_endpoints.csv", graded)
    save("summary.csv", summary)
    save("paired.csv", pairs)
    save("declaration_pairs.csv", decl)
    save("ideal_comparison.csv", ideal_rows)
    save("eq3_single_reference.csv", eq3)
    save("crosscheck.csv", checks)


if __name__ == "__main__":
    try:
        main()
    except Reject as exc:
        print(f"REJECT: {exc}", file=sys.stderr)
        sys.exit(1)
