import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TG = EXP.parent
ROOT = HERE.parents[3]
JOBS = ROOT / "build" / "trim-stopping"
V1 = ROOT / "4.6-other-class-laws" / "trim-generator" / "output" / "v1"
DATA = ROOT / "data" / "qapn"
TABLE5 = ROOT / "4.4-fresh-coordinates" / "reference-policies"

SEED = 2026121302
NB, SIZE = 6, 64
H = 8192
HOSTS = (1, 2)
TRIALS = tuple(range(8))
CONDITIONS = ("gen", "fresh")
POLICIES = ("S", "M")
MAX_REFS = 64
CEIL_NS = 32_000_000
CAP = 262_144
BUDGETS = (1_500_000_000, 45_000_000_000)
WEIGHTS = {12: 414, 1: 160, 6: 153, 9: 148, 8: 146, 4: 139, 7: 138, 5: 125, 13: 20, 10: 8, 2: 2, 3: 0, 11: 0}
TOTAL = 1453
REACHED = tuple(sorted(c for c, w in WEIGHTS.items() if w))
RARE = (2, 10)
DECIDING = 13
ACTIONS = "RPGUDAX"
OUTCOMES = "GULD"
TRACE_HEADER = ("arm,policy,t,action,anchor,ref,key,comparisons,outcomes,compared,attempts,cmp_ns,y,active,"
                "active_n,active_y,work_ns,elapsed_ns,A,B,C,c0")
END_HEADER = "host,trial,arm,policy,limit_ns,draws,actual_ns,reason"
PAR = np.array([bin(v).count("1") & 1 for v in range(256)], dtype=np.int64)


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
        files = man["hosts"][str(h)]
        folder = JOBS / f"host{h}"
        need(sorted(p.name for p in folder.iterdir()) == sorted(files), f"bundle host{h} holds other files")
        for name, digest in files.items():
            if data_file(name):
                need(sha((folder / name).read_bytes()) == digest, f"bundle file host{h}/{name} differs")
                sent += 1
    for name, digest in man["local_oracle_sha256"].items():
        need(sha((JOBS / name).read_bytes()) == digest, f"label file {name} differs")
    enum = json.loads((TG / "input_manifest.json").read_text())
    for name in ("accepted.bin", "tables.bin", "classify.csv"):
        need(sha((V1 / name).read_bytes()) == enum["v1_raw_sha256"][name], f"enumeration record {name} differs")
    need(enum["v1_raw_sha256"]["accepted.bin"] ==
         man["read_only_sources_sha256"]["4.6-other-class-laws/trim-generator/output/v1/accepted.bin"],
         "accepted.bin is pinned differently in the two manifests")
    note(f"hashes: {len(sources)} read-only data sources, {len(man['pre_freeze_outputs_sha256'])} "
         f"pre-freeze table, {sent} sent data files and {len(man['local_oracle_sha256'])} label files match "
         "input_manifest.json; accepted.bin, tables.bin and classify.csv match the enumeration manifest")


def check_metadata(man):
    env = {}
    for h in HOSTS:
        lines = (EXP / f"server{h}_metadata.txt").read_text().splitlines()
        need(lines[0] == f"server{h}", f"server{h} metadata host name")
        hashes = {}
        for line in lines[4:]:
            parts = line.split()
            if len(parts) == 2 and len(parts[0]) == 64:
                hashes[parts[1]] = parts[0]
        need(hashes == man["hosts"][str(h)], f"server{h} metadata hash lines differ from the manifest")
        start = [x for x in lines if x.startswith("start ")]
        end = [x for x in lines if x.startswith("end ")]
        need(len(start) == len(end) == 1 and len(lines) == 4 + len(hashes) + 2, f"server{h} metadata layout")
        same = lines[:4] == (TABLE5 / f"server{h}_metadata.txt").read_text().splitlines()[:4]
        env[h] = dict(lines=lines[1:4], start=start[0], end=end[0], same_as_table5=same)
        note(f"server{h}: {' | '.join(lines[1:4])}; same kernel, g++ and CPU lines as Table 5: {same}; "
             f"{start[0]}; {end[0]}; {len(hashes)} hash lines equal input_manifest.json hosts.{h}")
    return env


def load_catalog(name, n, count):
    rows = [[int(v, 16) for v in line.strip().split(",") if v]
            for line in (DATA / name).read_text(encoding="ascii").splitlines() if line.strip()]
    table = np.array(rows, dtype=np.int64)
    need(table.shape == (count, 1 << n) and table.min() >= 0 and table.max() < (1 << n), f"{name} shape")
    return table


def ddt_max(luts, n, chunk=2048):
    size = 1 << n
    f_all = np.asarray(luts, dtype=np.int64)
    x = np.arange(size)
    a = np.arange(1, size)
    out = []
    for s in range(0, len(f_all), chunk):
        f = f_all[s:s + chunk]
        k = len(f)
        diff = f[:, x[None, :] ^ a[:, None]] ^ f[:, None, :]
        cell = (np.arange(k * (size - 1)).reshape(k, size - 1, 1) * size + diff).ravel()
        out.append(np.bincount(cell, minlength=k * (size - 1) * size).reshape(k, -1).max(axis=1))
    return np.concatenate(out)


def degree(luts, n):
    size = 1 << n
    f = np.asarray(luts, dtype=np.int64)
    k = len(f)
    anf = ((f[:, None, :] >> np.arange(n)[None, :, None]) & 1).astype(np.uint8).copy()
    for i in range(n):
        s = 1 << i
        view = anf.reshape(k, n, size // (2 * s), 2, s)
        view[:, :, :, 1, :] ^= view[:, :, :, 0, :]
    weight = np.array([bin(m).count("1") for m in range(size)])
    monomials = anf.any(axis=1)
    return np.max(np.where(monomials, weight[None, :], -1), axis=1)


def low(m):
    return (m & -m).bit_length() - 1


def phi(alpha):
    p = low(alpha)
    u = np.arange(SIZE)
    r = (u & ((1 << p) - 1)) | ((u >> p) << (p + 1))
    return r | (PAR[r & alpha] << p)


def quotient(betas, v):
    betas = np.atleast_1d(np.asarray(betas, dtype=np.int64))
    p = np.array([low(int(b)) for b in betas])[:, None]
    v = np.asarray(v, dtype=np.int64)[None, :]
    w = np.where((v >> p) & 1, v ^ betas[:, None], v)
    return (w & ((1 << p) - 1)) | ((w >> (p + 1)) << p)


def check_charts():
    u = np.arange(SIZE)
    for a in range(1, 128):
        img = phi(a)
        need(len(set(img.tolist())) == SIZE and not np.any(PAR[img & a]), f"phi_{a} is not onto H_alpha")
        need(np.array_equal(img[u[:, None] ^ u[None, :]], img[:, None] ^ img[None, :]), f"phi_{a} is not linear")
    v = np.arange(128)
    q = quotient(np.arange(1, 128), v)
    for b in range(1, 128):
        row = q[b - 1]
        need(np.array_equal(row[v[:, None] ^ v[None, :]], row[:, None] ^ row[None, :]), f"q_{b} is not linear")
        need(sorted(set(row.tolist())) == list(range(SIZE)) and np.flatnonzero(row == 0).tolist() == [0, b],
             f"q_{b} is not onto with kernel {{0, beta}}")


def _hyperplanes():
    masks = np.zeros(SIZE - 1, dtype=np.uint64)
    for m in range(1, SIZE):
        bits = 0
        for v in range(SIZE):
            if not PAR[m & v]:
                bits |= 1 << v
        masks[m - 1] = np.uint64(bits)
    order = np.argsort(masks)
    return masks[order], np.arange(1, SIZE)[order]


HYPER, NORMAL = _hyperplanes()


def odds(luts, chunk=2048):
    f_all = np.asarray(luts, dtype=np.int64)
    x = np.arange(SIZE)
    d = np.arange(1, SIZE)
    out = []
    one = np.uint64(1)
    for s in range(0, len(f_all), chunk):
        f = f_all[s:s + chunk]
        k = len(f)
        img = f[:, x[None, :] ^ d[:, None]] ^ f[:, None, :] ^ f[:, d][:, :, None] ^ f[:, :1][:, :, None]
        occ = np.bitwise_or.reduce(np.left_shift(one, img.astype(np.uint64)), axis=2)
        pos = np.minimum(np.searchsorted(HYPER, occ), len(HYPER) - 1)
        need(np.array_equal(HYPER[pos], occ), "an image of z -> B(d, z) is not a hyperplane")
        pi = np.zeros((k, SIZE), dtype=np.int64)
        pi[:, 1:] = NORMAL[pos]
        vals = pi[:, x[None, :] ^ d[:, None]] ^ pi[:, None, :]
        cell = (np.arange(k * (SIZE - 1)).reshape(k, SIZE - 1, 1) * SIZE + vals).ravel()
        counts = np.bincount(cell, minlength=k * (SIZE - 1) * SIZE).reshape(k, SIZE - 1, SIZE)
        need(not np.any(counts & 1), "odd pair count in the ODDS")
        bins = SIZE // 2 + 1
        hist = np.bincount((np.arange(k).reshape(k, 1, 1) * bins + counts // 2).ravel(), minlength=k * bins)
        out.append(hist.reshape(k, bins))
    res = np.concatenate(out)
    need(np.all(res.sum(axis=1) == (SIZE - 1) * SIZE), "ODDS mass")
    return res


def fnv(values):
    h = 1469598103934665603
    for v in values:
        for b in range(4):
            h ^= (int(v) >> (8 * b)) & 255
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def gf2_rank(vectors):
    basis = {}
    for v in vectors:
        v = int(v)
        while v:
            top = v.bit_length() - 1
            if top in basis:
                v ^= basis[top]
            else:
                basis[top] = v
                break
    return len(basis)


def apply_columns(cols, x):
    bits = ((x[None, :, None] >> np.arange(NB)[None, None, :]) & 1).astype(bool)
    return np.bitwise_xor.reduce(np.where(bits, np.asarray(cols, dtype=np.int64)[:, None, :], 0), axis=2)


def parse_columns(text):
    need(len(text) == 2 * NB, f"bad column string {text!r}")
    return [int(text[2 * i:2 * i + 2], 16) for i in range(NB)]


def check_maps(sources, targets, a_cols, b_cols, c_cols, c0):
    x = np.arange(SIZE)
    rank = np.array([gf2_rank(a) == NB and gf2_rank(b) == NB for a, b in zip(a_cols, b_cols)])
    ax, cx = apply_columns(a_cols, x), apply_columns(c_cols, x)
    bf = apply_columns(b_cols, x)
    lhs = np.take_along_axis(np.asarray(targets, dtype=np.int64), ax, axis=1)
    rhs = np.take_along_axis(bf, np.asarray(sources, dtype=np.int64), axis=1) ^ cx ^ np.asarray(c0)[:, None]
    return rank & np.all(lhs == rhs, axis=1)


def recount(parents):
    x = np.arange(128)
    alphas = np.arange(1, 128)
    hsets = np.array([np.sort(phi(int(a))) for a in alphas])
    need(np.all(hsets[:, 0] == 0), "0 lies in every H_alpha")
    rows = np.arange(len(alphas))[:, None]
    accepted = []
    for i, f in enumerate(parents):
        bil = f[x[:, None] ^ x[None, :]] ^ f[x][:, None] ^ f[x][None, :] ^ f[0]
        img = bil[hsets[:, 1:, None], hsets[:, None, :]].reshape(len(alphas), -1)
        hit = np.zeros((len(alphas), 128), dtype=bool)
        hit[rows, img] = True
        ai, bi = np.nonzero(~hit[:, 1:])
        accepted += [(i, int(alphas[a]), int(b) + 1) for a, b in zip(ai, bi)]
    return accepted


def direct_sample(parents, accepted, rows=range(0, 488, 61)):
    acc = set(accepted)
    betas = np.arange(1, 128)
    tested = agree = 0
    for i in rows:
        tabs = np.concatenate([quotient(betas, parents[i][phi(a)]) for a in range(1, 128)])
        apn = ddt_max(tabs, NB) == 2
        mine = np.array([(i, a, b) in acc for a in range(1, 128) for b in range(1, 128)])
        tested += len(apn)
        agree += int(np.sum(apn == mine))
    return tested, agree, len(list(rows))


def build_law(man):
    cat6 = load_catalog("QAPN-6-6", 6, 13)
    cat7 = load_catalog("QAPN-7-7", 7, 488)
    need(np.all(ddt_max(cat7, 7) == 2) and np.all(degree(cat7, 7) == 2), "a QAPN-7-7 row is not quadratic APN")
    need(np.all(ddt_max(cat6, 6) == 2) and np.all(degree(cat6, 6) == 2), "a QAPN-6-6 row is not quadratic APN")
    check_charts()
    raw = np.frombuffer((V1 / "accepted.bin").read_bytes(), dtype=np.uint8).reshape(-1, 4 + SIZE)
    parent = raw[:, 0].astype(np.int64) | (raw[:, 1].astype(np.int64) << 8)
    alpha, beta = raw[:, 2].astype(np.int64), raw[:, 3].astype(np.int64)
    tables = raw[:, 4:].astype(np.int64)
    need(len(raw) == TOTAL, "number of accepted records")
    records = list(zip(parent.tolist(), alpha.tolist(), beta.tolist()))
    acc = recount(cat7)
    need(acc == records, f"derivative-image recount ({len(acc)} accepts) differs from accepted.bin")
    tested, agree, nparents = direct_sample(cat7, acc)
    need(agree == tested, f"direct DDT test disagrees with the recount on {tested - agree} proposals")
    for i in range(TOTAL):
        need(np.array_equal(quotient([beta[i]], cat7[parent[i]][phi(int(alpha[i]))])[0], tables[i]),
             f"record {i}: table is not the trim of its parent")
    need(np.all(ddt_max(tables, NB) == 2) and np.all(degree(tables, NB) == 2), "accepted table not quadratic APN")
    prop = list(csv.DictReader(io.StringIO(gzip.decompress(
        (TG / "trim76" / "proposals.csv.gz").read_bytes()).decode("ascii"))))
    need([(int(r["parent_qapn7_class"]) - 1, int(r["alpha"]), int(r["beta"])) for r in prop] == records,
         "proposals.csv.gz order differs from accepted.bin")
    need(all(r["table_sha256"] == sha(tables[i].astype(np.uint8).tobytes()) for i, r in enumerate(prop)),
         "proposals.csv.gz table hashes")
    labels = np.array([int(r["class"]) for r in prop], dtype=np.int64)
    cat_odds = odds(cat6)
    spectra = [tuple(r) for r in cat_odds.tolist()]
    need(len(set(spectra)) == 13, "QAPN-6-6 ODDS are not pairwise distinct")
    class_hash = {c: fnv(s) for c, s in enumerate(spectra, 1)}
    need(man["catalog_odds_fnv1a64"] == {str(c): v for c, v in class_hash.items()}, "catalog ODDS hashes")
    tab_odds = odds(tables)
    need([spectra.index(tuple(r)) + 1 for r in tab_odds.tolist()] == labels.tolist(), "label differs from ODDS class")
    distinct = np.frombuffer((V1 / "tables.bin").read_bytes(), dtype=np.uint8).reshape(-1, SIZE).astype(np.int64)
    cls = list(csv.DictReader(io.StringIO((V1 / "classify.csv").read_text(encoding="ascii"))))
    need(len(distinct) == len(cls) == 1451 and [int(r["table"]) for r in cls] == list(range(1451)), "classify.csv rows")
    need(all(r["status"] == "W" for r in cls), "a distinct table without a witness")
    reps = cat6[np.array([int(r["class"]) for r in cls]) - 1]
    ok = check_maps(distinct, reps, [parse_columns(r["A"]) for r in cls], [parse_columns(r["B"]) for r in cls],
                    [parse_columns(r["C"]) for r in cls], np.array([int(r["c0"]) for r in cls]))
    need(bool(np.all(ok)), f"{int((~ok).sum())} enumeration witnesses fail")
    where = {row.astype(np.uint8).tobytes(): j for j, row in enumerate(distinct)}
    need(len(where) == 1451, "tables.bin rows are not distinct")
    need(all(int(cls[where[t.astype(np.uint8).tobytes()]]["class"]) == labels[i] for i, t in enumerate(tables)),
         "witnessed class differs from the label")
    counts = Counter(labels.tolist())
    need({c: counts.get(c, 0) for c in WEIGHTS} == WEIGHTS, "class counts differ from the registered law")
    need(man["law"]["total"] == TOTAL and man["law"]["weights"] == {str(c): w for c, w in WEIGHTS.items()},
         "manifest law")
    with (TG / "trim76" / "law.csv").open(newline="") as fh:
        law_csv = {int(r["class"]): int(r["accepted_proposals"]) for r in csv.DictReader(fh)}
    need(law_csv == WEIGHTS, "trim76/law.csv")
    mult = Counter(t.astype(np.uint8).tobytes() for t in tables)
    byte_rep = sum(v * v for v in mult.values()) / TOTAL ** 2
    class_rep = sum(w * w for w in WEIGHTS.values()) / TOTAL ** 2
    g = man["generator"]
    need(g["accepted_proposals"] == TOTAL and g["distinct_tables"] == len(mult) == 1451, "generator facts")
    need(abs(g["byte_repeat_probability"] - byte_rep) < 1e-15 and abs(g["class_repeat_probability"] - class_rep) < 1e-15,
         "repeat probabilities")
    eu = {n: sum(Fraction(w, TOTAL) * Fraction(TOTAL - w, TOTAL) ** n for w in WEIGHTS.values()) for n in (16, 64, 256)}
    n1 = next(n for n in range(1, 10000)
              if sum(Fraction(w, TOTAL) * Fraction(TOTAL - w, TOTAL) ** n for w in WEIGHTS.values()) <= Fraction(1, 100))
    need([round(100 * float(eu[n]), 3) for n in (16, 64, 256)] == [14.903, 1.175, 0.27] and n1 == 76,
         "expected unseen masses differ from the protocol")
    note(f"law: 488 QAPN-7-7 parents and 13 QAPN-6-6 representatives are APN (direct DDT) of degree 2; the "
         f"derivative-image recount over 7,870,952 proposals gives exactly the {TOTAL:,} records of accepted.bin "
         f"(same order); a direct DDT test of all {tested:,} proposals of {nparents} parents agrees with it; every "
         f"accepted table is the trim of its parent, APN and of degree 2; the 13 catalog ODDS are pairwise distinct "
         f"and every label equals the ODDS class; all 1,451 enumeration EA witnesses (classify.csv) verify on 64 inputs; "
         f"class counts {dict(sorted(WEIGHTS.items()))} out of {TOTAL}; byte-repeat probability {byte_rep:.4e}, "
         f"class-repeat probability {class_rep:.4f}; E U_n = {100 * float(eu[16]):.3f}%, {100 * float(eu[64]):.3f}%, "
         f"{100 * float(eu[256]):.3f}% at n = 16, 64, 256, first <= 1% at n = {n1}")
    need(len(set(class_hash.values())) == 13, "two catalog classes share a key hash")
    note("keys: the runner prints FNV-1a 64 of the ODDS with the offset basis 1469598103934665603 (the standard "
         "FNV-1a 64 basis is 14695981039346656037); recomputed with the runner's constant, the 13 class hashes are "
         "distinct and equal input_manifest.json catalog_odds_fnv1a64; the hash only labels keys in the trace, and "
         "references are indexed by the full ODDS vector in the runner and in this replay")
    prop_odds = [tuple(s) for s in tab_odds.tolist()]
    prop_hash = [fnv(s) for s in prop_odds]
    return dict(tables=tables, labels=labels, spectra=spectra, class_hash=class_hash, prop_odds=prop_odds,
                prop_hash=prop_hash)


def sample_gl(gen, count):
    span = np.zeros((count, SIZE), dtype=np.uint8)
    hit = np.zeros((count, SIZE), dtype=bool)
    hit[:, 0] = True
    rows = np.arange(count)
    for j in range(NB):
        x = gen.integers(SIZE, size=count, dtype=np.uint8)
        bad = hit[rows, x]
        while np.any(bad):
            x[bad] = gen.integers(SIZE, size=int(bad.sum()), dtype=np.uint8)
            bad = hit[rows, x]
        width = 1 << j
        v = span[:, :width] ^ x[:, None]
        span[:, width:2 * width] = v
        hit[rows[:, None], v] = True
    return span


def sample_affine(gen, count):
    masks = gen.integers(SIZE, size=(count, NB + 1), dtype=np.uint8)
    return (apply_columns(masks[:, :NB], np.arange(SIZE)) ^ masks[:, NB, None]).astype(np.uint8)


def regenerate(man, law):
    streams = {}
    labels_by_odds = 0
    hcache = {}
    for h in HOSTS:
        files = man["hosts"][str(h)]
        for tr in TRIALS:
            def rng(cond, comp):
                return np.random.default_rng(np.random.SeedSequence([SEED, cond, h, tr, comp]))
            k = rng(0, 0).integers(TOTAL, size=H)
            labels = law["labels"][k]
            gen = law["tables"][k].astype(np.uint8)
            a, b, r = sample_gl(rng(1, 1), H), sample_gl(rng(1, 2), H), sample_affine(rng(1, 3), H)
            inner = np.take_along_axis(gen, a.astype(np.intp), axis=1)
            fresh = (np.take_along_axis(b, inner.astype(np.intp), axis=1) ^ r).astype(np.uint8)
            need(sha(labels.astype(np.uint8).tobytes()) == man["local_oracle_sha256"][f"oracle-{h}-{tr}.bin"],
                 f"labels {h}-{tr}")
            need(sha(k.astype("<u2").tobytes()) == man["local_oracle_sha256"][f"proposals-{h}-{tr}.bin"],
                 f"proposal indices {h}-{tr}")
            need(sha(gen.tobytes()) == files[f"gen-{tr}.bin"], f"regenerated stream gen-{tr} of host {h}")
            need(sha(fresh.tobytes()) == files[f"fresh-{tr}.bin"], f"regenerated stream fresh-{tr} of host {h}")
            spec = [tuple(s) for s in odds(fresh).tolist()]
            cls_of = {s: c for c, s in enumerate(law["spectra"], 1)}
            fresh_cls = np.array([cls_of.get(s, 0) for s in spec])
            need(np.array_equal(fresh_cls, labels), f"a fresh table of {h}-{tr} has the ODDS of another class")
            labels_by_odds += len(fresh_cls)
            for s in spec:
                if s not in hcache:
                    hcache[s] = fnv(s)
            keys = {"gen": [law["prop_hash"][i] for i in k.tolist()], "fresh": [hcache[s] for s in spec]}
            full = {"gen": [law["prop_odds"][i] for i in k.tolist()], "fresh": spec}
            streams[(h, tr)] = dict(k=k, labels=labels, gen=gen, fresh=fresh, keys=keys, full=full)
    distinct_gen = len({t.tobytes() for s in streams.values() for t in s["gen"]})
    distinct_fresh = len({t.tobytes() for s in streams.values() for t in s["fresh"]})
    dt = man["distinct_tables"]
    need(dt["gen"]["distinct"] == distinct_gen and dt["fresh"]["distinct"] == distinct_fresh, "distinct tables")
    note(f"streams: {2 * len(streams)} regenerated stream files and {2 * len(streams)} label files reproduce the "
         f"committed SHA-256; {distinct_gen:,} distinct gen tables and {distinct_fresh:,} distinct fresh tables; the ODDS "
         f"of all {labels_by_odds:,} fresh tables (computed from their own bytes) equals the ODDS of the labelled class")
    return streams


class Capital:
    def __init__(self):
        self.num, self.den, self.n, self.k = [1, 1, 1], 1, 0, 0

    def update(self, y):
        self.n += 1
        self.k += y
        self.den *= 396
        if y:
            self.num = [0, self.num[1] * 99, self.num[2] * 198]
        else:
            self.num = [self.num[0] * 400, self.num[1] * 399, self.num[2] * 398]

    def crossed(self):
        return sum(self.num) >= 600 * self.den

    def log10_sum(self):
        s = sum(self.num)
        return math.log10(s) - math.log10(self.den)


def read_csv(path, header):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    text = raw.decode("ascii")
    need(text.split("\n", 1)[0] == header, f"{path.name}: header")
    return list(csv.DictReader(io.StringIO(text)))


def ints(text):
    return [int(v) for v in text.split("|")] if text else []


def replay(h, tr, cond, policy, rows, ends, stream):
    tables, labels, keys, full = stream[cond], stream["labels"], stream["keys"][cond], stream["full"][cond]
    raw, refs, index = set(), [], {}
    cap, zero, first, prev_elapsed = Capital(), 0, None, 0
    seen, first_seen, unseen = set(), {}, TOTAL
    cnt = Counter()
    maps, costs, work, scores = [], [], [], []
    margins = {}
    eps = []
    snap_prev = None
    stop = None

    def snapshot():
        return dict(unseen=unseen, seen=frozenset(seen), first_seen=dict(first_seen), cnt=Counter(cnt),
                     n=cap.n, k=cap.k, refs=len(refs), keys=len(index),
                     max_key=max((len(v) for v in index.values()), default=0))

    for idx, r in enumerate(rows):
        t = idx + 1
        need(r["arm"] == cond and r["policy"] == policy and int(r["t"]) == t, f"{h}-{tr} {cond}/{policy}: row {t}")
        c = int(labels[idx])
        old = c in seen
        if not old:
            seen.add(c)
            first_seen[c] = t
            unseen -= WEIGHTS[c]
        tb = tables[idx].tobytes()
        dup = tb in raw
        raw.add(tb)
        act = r["action"]
        outs = r["outcomes"].split("|") if r["outcomes"] else []
        comp, att, cns = ints(r["compared"]), ints(r["attempts"]), ints(r["cmp_ns"])
        m = int(r["comparisons"])
        wns, elapsed = int(r["work_ns"]), int(r["elapsed_ns"])
        ref, anchor = int(r["ref"]), int(r["anchor"])
        tag = f"{h}-{tr} {cond}/{policy} t={t}"
        need(len(outs) == len(comp) == len(att) == len(cns) == m and set(outs) <= set(OUTCOMES), f"{tag}: fields")
        need(act in ACTIONS, f"{tag}: action {act}")
        if dup:
            need(act == "R" and m == 0 and r["key"] == "" and ref == -1 and anchor == -1, f"{tag}: raw repeat")
            y = 0
        else:
            need(act != "R", f"{tag}: R without a raw repeat")
            need(r["key"] == keys[idx], f"{tag}: key {r['key']} != FNV of the draw's ODDS {keys[idx]}")
            kk = full[idx]
            if act == "D" and m == 0:
                need(wns > CEIL_NS and ref == -1 and anchor == -1, f"{tag}: D before any comparison within 32 ms")
                y = 1
            elif kk not in index:
                need(act == "P" and m == 0 and ref == len(refs) and anchor == -1, f"{tag}: promotion")
                refs.append(dict(source=t, label=c))
                index[kk] = [len(refs) - 1]
                y = 1
            else:
                ids = index[kk]
                need(m >= 1 and comp == ids[:m], f"{tag}: compared {comp} != archive order {ids[:m]}")
                need("G" not in outs[:-1], f"{tag}: comparison after a verified map")
                if outs[-1] == "G":
                    j = comp[-1]
                    need(act == "G" and ref == j and anchor == refs[j]["source"], f"{tag}: matched reference")
                    need(refs[j]["label"] == c, f"{tag}: map joins two classes")
                    y = 0
                    ids.remove(j)
                    ids.insert(0, j)
                    maps.append((idx, refs[j]["source"] - 1, r))
                else:
                    need(m == len(ids) and anchor == -1, f"{tag}: not every reference compared")
                    y = 1
                    if policy == "S":
                        need(act == ("D" if outs[-1] == "D" else "U") and ref == -1, f"{tag}: S failure action")
                    elif len(ids) >= MAX_REFS:
                        need(act == "X" and ref == -1, f"{tag}: archive cap")
                    else:
                        need(act == "A" and ref == len(refs), f"{tag}: archive")
                        refs.append(dict(source=t, label=c))
                        ids.insert(0, len(refs) - 1)
        need(y == int(r["y"]), f"{tag}: score {r['y']} != {y}")
        need(y == 1 or old, f"{tag}: zero score on a first visit of class {c}")
        need(all(a <= CAP for a in att) and all(a == CAP for o, a in zip(outs, att) if o == "L"), f"{tag}: attempts")
        need(all(ns > CEIL_NS for o, ns in zip(outs, cns) if o == "D"), f"{tag}: D outcome within 32 ms")
        need(sum(cns) <= wns and wns <= elapsed - prev_elapsed, f"{tag}: CPU accounting")
        prev_elapsed = elapsed
        for pos, (o, a, ns) in enumerate(zip(outs, att, cns)):
            cnt["cmp_" + o] += 1
            costs.append((cond, policy, "first" if pos == 0 else "later", o, a, ns))
        cnt["comparisons"] += m
        cnt["act_" + act] += 1
        if y == 0:
            cnt["zero_" + act] += 1
        if old:
            cnt["old"] += 1
            cnt["old_y1"] += y
        work.append((act, wns))
        active = t > 32 and zero >= 64
        if active:
            cap.update(y)
        zero = 0 if y else zero + 1
        need((int(r["active"]), int(r["active_n"]), int(r["active_y"])) == (int(active), cap.n, cap.k), f"{tag}: gate")
        scores.append(y)
        if t % 16 == 0 and first is None:
            margins[t] = cap.log10_sum() if cap.n else math.log10(3)
            if cap.crossed():
                first = t
        snap = snapshot()
        while len(eps) < 2 and elapsed > BUDGETS[len(eps)]:
            eps.append(dict(draws=t - 1, actual=elapsed, reason="cpu",
                            state=snap_prev if snap_prev is not None else dict(
                                unseen=TOTAL, seen=frozenset(), first_seen={}, cnt=Counter(), n=0, k=0, refs=0,
                                keys=0, max_key=0)))
        if len(eps) == 2:
            stop = t
            break
        if first == t or t == H:
            while len(eps) < 2:
                eps.append(dict(draws=t, actual=elapsed, reason="crossing" if first == t else "horizon", state=snap))
            stop = t
            break
        snap_prev = snap
    need(stop == len(rows), f"{h}-{tr} {cond}/{policy}: ledger length {len(rows)} vs rebuilt end {stop}")
    graded = []
    for i, (e, end) in enumerate(zip(eps, ends)):
        need((int(end["host"]), int(end["trial"]), end["arm"], end["policy"], int(end["limit_ns"])) ==
             (h, tr, cond, policy, BUDGETS[i]), f"{h}-{tr} {cond}/{policy}: end row identity")
        need((int(end["draws"]), int(end["actual_ns"]), end["reason"]) == (e["draws"], e["actual"], e["reason"]),
             f"{h}-{tr} {cond}/{policy}: end row {dict(end)} != rebuilt {e['draws'], e['actual'], e['reason']}")
        s = e["state"]
        correct = e["reason"] == "crossing" and 100 * s["unseen"] <= TOTAL
        prev = margins.get(e["draws"] - 16) if e["reason"] == "crossing" else None
        graded.append(dict(
            host=h, trial=tr, condition=cond, policy=policy, limit_ns=BUDGETS[i], reason=e["reason"],
            draws=e["draws"], correct=int(correct), false=int(e["reason"] == "crossing" and not correct),
            unseen_weight=s["unseen"], unseen_mass_pct=round(100 * s["unseen"] / TOTAL, 4),
            unseen_classes=";".join(str(c) for c in REACHED if c not in s["seen"]), classes_seen=len(s["seen"]),
            first_c13=s["first_seen"].get(DECIDING, ""), first_c10=s["first_seen"].get(10, ""),
            first_c2=s["first_seen"].get(2, ""), actual_cpu_ms=e["actual"] / 1e6,
            old=s["cnt"]["old"], old_with_one=s["cnt"]["old_y1"], zero_raw=s["cnt"]["zero_R"],
            zero_map=s["cnt"]["zero_G"], active=s["n"], active_y=s["k"],
            **{a: s["cnt"]["act_" + a] for a in ACTIONS},
            refs_observed=s["refs"], refs_max_key=s["max_key"], keys=s["keys"], comparisons=s["cnt"]["comparisons"],
            **{f"cmp_{o}": s["cnt"][f"cmp_{o}"] for o in OUTCOMES},
            posthoc_log10_capital_sum=round(margins[e["draws"]], 6) if e["reason"] == "crossing" else "",
            posthoc_log10_capital_sum_prev=round(prev, 6) if prev is not None else ""))
    return graded, maps, costs, work, scores, [(r["action"], r["y"], r["anchor"], r["ref"], r["key"], r["comparisons"],
                                                r["outcomes"], r["compared"]) for r in rows]


def control(labels, units):
    seen_u, drawn, unseen = set(), set(), TOTAL
    cap, zero, ys = Capital(), 0, []
    for t in range(1, H + 1):
        c = int(labels[t - 1])
        if c not in drawn:
            drawn.add(c)
            unseen -= WEIGHTS[c]
        u = units[t - 1]
        y = int(u not in seen_u)
        seen_u.add(u)
        ys.append(y)
        if t > 32 and zero >= 64:
            cap.update(y)
        zero = 0 if y else zero + 1
        if t % 16 == 0 and cap.crossed():
            ok = 100 * unseen <= TOTAL
            return dict(draws=t, reason="crossing", correct=int(ok), false=int(not ok), unseen_weight=unseen,
                        unseen_mass_pct=round(100 * unseen / TOTAL, 4),
                        unseen_classes=";".join(str(c) for c in REACHED if c not in drawn)), ys
    return dict(draws=H, reason="horizon", correct=0, false=0, unseen_weight=unseen,
                unseen_mass_pct=round(100 * unseen / TOTAL, 4),
                unseen_classes=";".join(str(c) for c in REACHED if c not in drawn)), ys


def score_all(man, streams):
    graded, ctrl, costs, work, pairs_ss = [], [], [], defaultdict(list), {}
    witnesses = decisions = 0
    ctrl_scores, ledger_scores, ledgers = {}, {}, {}
    for h in HOSTS:
        for tr in TRIALS:
            st = streams[(h, tr)]
            rows = read_csv(EXP / f"server{h}_trace-{tr}.csv.gz", TRACE_HEADER)
            ends = read_csv(EXP / f"server{h}_end-{tr}.csv", END_HEADER)
            order = [(CONDITIONS[(tr + h + i) % 2], POLICIES[(tr + h + j) % 2]) for i in range(2) for j in range(2)]
            groups = []
            for r in rows:
                if not groups or groups[-1][0] != (r["arm"], r["policy"]):
                    groups.append(((r["arm"], r["policy"]), []))
                groups[-1][1].append(r)
            need([g for g, _ in groups] == order, f"{h}-{tr}: campaign order {[g for g, _ in groups]} != {order}")
            need([(e["arm"], e["policy"]) for e in ends] == [g for g in order for _ in range(2)], f"{h}-{tr}: end order")
            for (cond, policy), grp in groups:
                mine = [e for e in ends if (e["arm"], e["policy"]) == (cond, policy)]
                g, maps, cst, wk, ys, led = replay(h, tr, cond, policy, grp, mine, st)
                graded += g
                costs += cst
                work[(cond, policy)] += wk
                decisions += len(grp)
                ledger_scores[(h, tr, cond, policy)] = ys
                ledgers[(h, tr, cond, policy)] = led
                if maps:
                    src = np.stack([st[cond][i] for i, _, _ in maps])
                    tgt = np.stack([st[cond][j] for _, j, _ in maps])
                    need(all(st["labels"][i] == st["labels"][j] for i, j, _ in maps), "map joins two labels")
                    ok = check_maps(src, tgt, [parse_columns(r["A"]) for _, _, r in maps],
                                    [parse_columns(r["B"]) for _, _, r in maps],
                                    [parse_columns(r["C"]) for _, _, r in maps],
                                    np.array([int(r["c0"]) for _, _, r in maps]))
                    need(bool(np.all(ok)), f"{h}-{tr} {cond}/{policy}: {int((~ok).sum())} witnesses fail")
                    witnesses += len(maps)
            for cond in CONDITIONS:
                res, _ = control(st["labels"], [t.tobytes() for t in st[cond]])
                ctrl.append(dict(host=h, trial=tr, condition=cond, control="bytes_only", **res))
            res, ys = control(st["labels"], st["labels"].tolist())
            ctrl.append(dict(host=h, trial=tr, condition="both", control="all_classes", **res))
            ctrl_scores[(h, tr)] = ys
    need(len(graded) == len(HOSTS) * len(TRIALS) * 2 * 2 * 2, "endpoint count")
    note(f"ledgers: {len(graded) // 2} campaigns in the registered order; {decisions:,} ledger decisions replayed "
         "(raw repeats, reference archives and comparison order, actions, anchors, scores, gate, active counts, exact "
         "capitals updated draw by draw, inspections, first crossings) and all "
         f"{len(graded)} server endpoint rows (draws, thread CPU, reason) rebuilt exactly; every zero score is a repeat "
         "of an already drawn class; CPU accounting consistent on every draw")
    note(f"witnesses: {witnesses:,} returned verified maps valid on {witnesses * SIZE:,} input identities (A and B of "
         "rank 6 by GF(2) elimination); every map joins a draw and a reference with the same label")
    return dict(graded=graded, ctrl=ctrl, costs=costs, work=work, witnesses=witnesses, decisions=decisions,
                ctrl_scores=ctrl_scores, ledger_scores=ledger_scores, ledgers=ledgers)


def binom_le(k, n, p):
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp
                                 + (n - i) * lq) for i in range(k + 1)))


def bisect(f):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2
    lower = 0.0 if k == 0 else bisect(lambda p: (1 - binom_le(k - 1, n, p)) - a)
    upper = 1.0 if k == n else bisect(lambda p: a - binom_le(k, n, p))
    return lower, upper


def two_host(k1, n1, k2, n2):
    l1, u1 = clopper_pearson(k1, n1, 0.975)
    l2, u2 = clopper_pearson(k2, n2, 0.975)
    return (l1 + l2) / 2, (u1 + u2) / 2


def mcnemar(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def quantile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def self_test():
    worst = 0.0
    try:
        from scipy.stats import beta
        for n in (8, 16, 32, 100):
            for k in range(n + 1):
                lo, hi = clopper_pearson(k, n)
                rlo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
                rhi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
                worst = max(worst, abs(lo - rlo), abs(hi - rhi))
        need(worst < 1e-9, f"Clopper-Pearson differs from scipy by {worst}")
        msg = f"Clopper-Pearson bounds agree with scipy.stats.beta to {worst:.1e}"
    except ImportError:
        msg = "scipy not installed; Clopper-Pearson checked only against the Table 5 intervals"
    lo, hi = clopper_pearson(15, 16)
    clo, chi = two_host(8, 8, 7, 8)
    need((round(100 * lo, 2), round(100 * hi, 2), round(100 * clo, 2), round(100 * chi, 2)) == (69.77, 99.84, 50.14, 99.92),
         "Table 5 intervals not reproduced")
    need(mcnemar(0, 2) == 0.5 and mcnemar(0, 0) == 1.0, "McNemar")
    note(f"statistics self-test: {msg}; Table 5 intervals 69.77-99.84% (15/16) and 50.14-99.92% (8/8, 7/8) reproduced")


def decl_stats(dec):
    return dict(decl_draws_mean=round(mean(x["draws"] for x in dec), 2) if dec else "",
                decl_draws_median=median(x["draws"] for x in dec) if dec else "",
                decl_unseen_none=sum(x["unseen_weight"] == 0 for x in dec),
                decl_correct_rare_unseen=sum(1 for x in dec if x["correct"] and x["unseen_weight"] > 0),
                decl_unseen_c2=sum("2" in x["unseen_classes"].split(";") for x in dec),
                decl_unseen_c10=sum("10" in x["unseen_classes"].split(";") for x in dec),
                decl_unseen_mass_max_pct=max((x["unseen_mass_pct"] for x in dec), default=""))


def intervals(rs, field):
    k = [sum(x[field] for x in rs if x["host"] == h) for h in HOSTS]
    n = [sum(1 for x in rs if x["host"] == h) for h in HOSTS]
    lo, hi = clopper_pearson(sum(k), sum(n))
    l1, u1 = clopper_pearson(k[0], n[0])
    l2, u2 = clopper_pearson(k[1], n[1])
    cl, cu = two_host(k[0], n[0], k[1], n[1])
    p = "" if field == "correct" else field + "_"
    return {f"{p}cp95_low": round(lo, 4), f"{p}cp95_high": round(hi, 4),
            f"{field}_host1": k[0], f"{p}host1_cp95_low": round(l1, 4), f"{p}host1_cp95_high": round(u1, 4),
            f"{field}_host2": k[1], f"{p}host2_cp95_low": round(l2, 4), f"{p}host2_cp95_high": round(u2, 4),
            f"{p}two_host_conservative95_low": round(cl, 4), f"{p}two_host_conservative95_high": round(cu, 4)}


def summarize(graded, ctrl):
    out = []
    for cond in CONDITIONS:
        for pol in POLICIES:
            for limit in BUDGETS:
                rs = [x for x in graded if (x["condition"], x["policy"], x["limit_ns"]) == (cond, pol, limit)]
                dec = [x for x in rs if x["reason"] == "crossing"]
                old = sum(x["old"] for x in rs)
                ones = sum(x["old_with_one"] for x in rs)
                ci = intervals(rs, "correct")
                fi = intervals(rs, "false")
                row = dict(condition=cond, policy=pol, limit_s=limit / 1e9, streams=len(rs),
                           correct=sum(x["correct"] for x in rs), cp95_low=ci["cp95_low"], cp95_high=ci["cp95_high"],
                           correct_host1=ci["correct_host1"], correct_host2=ci["correct_host2"],
                           false=sum(x["false"] for x in rs), cpu=sum(x["reason"] == "cpu" for x in rs),
                           horizon=sum(x["reason"] == "horizon" for x in rs),
                           mean_draws=round(mean(x["draws"] for x in rs), 2),
                           mean_cpu_ms=round(mean(x["actual_cpu_ms"] for x in rs), 3), **decl_stats(dec),
                           decl_cpu_ms_mean=round(mean(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
                           decl_cpu_ms_median=round(median(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
                           old=old, old_with_one=ones, old_with_one_fraction=round(ones / old, 8) if old else "",
                           zero_raw=sum(x["zero_raw"] for x in rs), zero_map=sum(x["zero_map"] for x in rs),
                           refs_max_key=max(x["refs_max_key"] for x in rs),
                           refs_observed=sum(x["refs_observed"] for x in rs), keys_max=max(x["keys"] for x in rs),
                           active=sum(x["active"] for x in rs), active_y=sum(x["active_y"] for x in rs),
                           comparisons=sum(x["comparisons"] for x in rs),
                           **{f"cmp_{o}": sum(x[f"cmp_{o}"] for x in rs) for o in OUTCOMES},
                           **{f"action_{a}": sum(x[a] for x in rs) for a in ACTIONS},
                           **{k: v for k, v in ci.items() if k not in ("cp95_low", "cp95_high", "correct_host1",
                                                                      "correct_host2")},
                           false_cp95_high=fi["false_cp95_high"], false_host1_cp95_high=fi["false_host1_cp95_high"],
                           false_host2_cp95_high=fi["false_host2_cp95_high"],
                           decl_cpu_ms_max=round(max(x["actual_cpu_ms"] for x in dec), 3) if dec else "",
                           decl_draws_min=min(x["draws"] for x in dec) if dec else "",
                           decl_draws_max=max(x["draws"] for x in dec) if dec else "")
                out.append(row)
    for control_name, cond in (("all_classes", "both"), ("bytes_only", "gen"), ("bytes_only", "fresh")):
        rs = [x for x in ctrl if x["control"] == control_name and x["condition"] == cond]
        dec = [x for x in rs if x["reason"] == "crossing"]
        ci = intervals(rs, "correct")
        out.append(dict(condition=cond, policy="ideal_" + control_name, limit_s="draws only", streams=len(rs),
                        correct=sum(x["correct"] for x in rs), cp95_low=ci["cp95_low"], cp95_high=ci["cp95_high"],
                        correct_host1=ci["correct_host1"], correct_host2=ci["correct_host2"],
                        false=sum(x["false"] for x in rs), horizon=sum(x["reason"] == "horizon" for x in rs),
                        mean_draws=round(mean(x["draws"] for x in rs), 2), **decl_stats(dec),
                        **{k: v for k, v in ci.items() if k not in ("cp95_low", "cp95_high", "correct_host1",
                                                                   "correct_host2")},
                        decl_draws_min=min(x["draws"] for x in dec) if dec else "",
                        decl_draws_max=max(x["draws"] for x in dec) if dec else ""))
    return out


def paired_tables(graded, ctrl):
    by = defaultdict(dict)
    for x in graded:
        by[(x["condition"], x["policy"], x["limit_ns"])][(x["host"], x["trial"])] = x
    ideal = {(x["host"], x["trial"]): x for x in ctrl if x["control"] == "all_classes"}
    plan = []
    for limit in BUDGETS:
        for cond in CONDITIONS:
            plan.append(("S_vs_M", cond, "S", "M", by[(cond, "S", limit)], by[(cond, "M", limit)], limit))
        for pol in POLICIES:
            plan.append(("gen_vs_fresh", pol, "gen", "fresh", by[("gen", pol, limit)], by[("fresh", pol, limit)], limit))
        for cond in CONDITIONS:
            for pol in POLICIES:
                plan.append(("policy_vs_ideal", f"{cond}/{pol}", pol, "ideal_all_classes", by[(cond, pol, limit)],
                             ideal, limit))
    table, decl = [], []
    for kind, within, a, b, first, second, limit in plan:
        common = sorted(set(first) & set(second))
        cell = Counter((first[s]["correct"], second[s]["correct"]) for s in common)
        table.append(dict(comparison=kind, within=within, limit_s=limit / 1e9, first=a, second=b, streams=len(common),
                          both=cell[1, 1], first_only=cell[1, 0], second_only=cell[0, 1], neither=cell[0, 0],
                          mcnemar_p=mcnemar(cell[1, 0], cell[0, 1])))
        if kind == "policy_vs_ideal":
            continue
        both = [(first[s], second[s]) for s in common if first[s]["reason"] == second[s]["reason"] == "crossing"]
        d = [x["draws"] - y["draws"] for x, y in both]
        ms = [x["actual_cpu_ms"] - y["actual_cpu_ms"] for x, y in both]
        decl.append(dict(comparison=kind, within=within, limit_s=limit / 1e9, first=a, second=b,
                         both_declared=len(both), first_earlier=sum(v < 0 for v in d),
                         second_earlier=sum(v > 0 for v in d), same_draw=sum(v == 0 for v in d),
                         draws_diff_mean=round(mean(d), 2) if d else "", draws_diff_median=median(d) if d else "",
                         cpu_ms_diff_mean=round(mean(ms), 3) if ms else "",
                         cpu_ms_diff_median=round(median(ms), 3) if ms else "",
                         cpu_first_lower=sum(v < 0 for v in ms), cpu_second_lower=sum(v > 0 for v in ms)))
    return table, decl


def cost_tables(costs, work):
    groups = defaultdict(list)
    for cond, pol, pos, o, a, ns in costs:
        groups[(cond, pol, pos, o)].append((a, ns))
    comp = []
    for key in sorted(groups, key=lambda k: (CONDITIONS.index(k[0]), POLICIES.index(k[1]), k[2], k[3])):
        v = groups[key]
        att = [a for a, _ in v]
        ms = [ns / 1e6 for _, ns in v]
        comp.append(dict(condition=key[0], policy=key[1], position=key[2], outcome=key[3], comparisons=len(v),
                         attempts_median=float(quantile(att, .5)), attempts_p90=float(quantile(att, .9)),
                         attempts_max=max(att), cpu_ms_median=round(quantile(ms, .5), 4),
                         cpu_ms_p90=round(quantile(ms, .9), 4), cpu_ms_max=round(max(ms), 4)))
    draw = []
    for cond in CONDITIONS:
        for pol in POLICIES:
            v = work[(cond, pol)]
            acts = defaultdict(list)
            for act, ns in v:
                acts["all"].append(ns / 1e6)
                acts[act].append(ns / 1e6)
            for act in ["all"] + sorted(a for a in acts if a != "all"):
                x = acts[act]
                draw.append(dict(condition=cond, policy=pol, action=act, draws=len(x), mean_ms=round(sum(x) / len(x), 4),
                                 median_ms=round(quantile(x, .5), 4), p90_ms=round(quantile(x, .9), 4),
                                 max_ms=round(max(x), 4)))
    return comp, draw


def stream_table(streams, graded, ctrl):
    out = []
    for h in HOSTS:
        for tr in TRIALS:
            lab = streams[(h, tr)]["labels"].tolist()
            first = {}
            for t, c in enumerate(lab, 1):
                first.setdefault(c, t)
            rs = [x for x in graded if (x["host"], x["trial"]) == (h, tr)]
            draws = sorted({x["draws"] for x in rs})
            cx = [x for x in ctrl if (x["host"], x["trial"], x["control"]) == (h, tr, "all_classes")][0]
            dec = [x for x in rs if x["reason"] == "crossing"]
            out.append(dict(host=h, trial=tr, endpoint_draws="|".join(map(str, draws)), endpoints=len(rs),
                            declared=len(dec), correct=sum(x["correct"] for x in rs),
                            unseen_weight_at_decl="|".join(sorted({str(x["unseen_weight"]) for x in dec})),
                            unseen_mass_pct_at_decl="|".join(sorted({str(x["unseen_mass_pct"]) for x in dec})),
                            unseen_classes_at_decl="|".join(sorted({x["unseen_classes"] for x in dec})),
                            all_classes_control_draws=cx["draws"],
                            **{f"first_c{c}": first.get(c, "") for c in REACHED},
                            classes_drawn_in_8192=len(first)))
    return out


def posthoc(res, streams, expectations):
    rows = []
    same_sm = sum(res["ledgers"][(h, tr, cond, "S")] == res["ledgers"][(h, tr, cond, "M")]
                  for h in HOSTS for tr in TRIALS for cond in CONDITIONS)
    rows.append(dict(item="S and M ledgers identical draw by draw (action, score, anchor, ref id, key, comparisons, "
                          "outcomes, compared)", value=f"{same_sm} of {len(HOSTS) * len(TRIALS) * len(CONDITIONS)} "
                          "(stream, condition) pairs"))
    equal = 0
    for (h, tr, cond, pol), ys in res["ledger_scores"].items():
        equal += ys == res["ctrl_scores"][(h, tr)][:len(ys)]
    rows.append(dict(item="ledger scores equal the all_classes control on every ledger draw",
                     value=f"{equal} of {len(res['ledger_scores'])} campaigns"))
    same_draw = 0
    for h in HOSTS:
        for tr in TRIALS:
            d = {x["draws"] for x in res["graded"] if (x["host"], x["trial"]) == (h, tr)}
            c = [x for x in res["ctrl"] if (x["host"], x["trial"], x["control"]) == (h, tr, "all_classes")][0]["draws"]
            same_draw += d == {c}
    rows.append(dict(item="all 8 endpoints of a stream (2 conditions x 2 policies x 2 budgets) at the all_classes "
                          "control's crossing draw", value=f"{same_draw} of {len(HOSTS) * len(TRIALS)} streams"))
    dec = [x for x in res["graded"] if x["reason"] == "crossing"]
    at = [x["posthoc_log10_capital_sum"] for x in dec]
    prev = [x["posthoc_log10_capital_sum_prev"] for x in dec if x["posthoc_log10_capital_sum_prev"] != ""]
    rows.append(dict(item="capital sum at the first crossing (exact; 600 = 10^2.778)",
                     value=f"10^{min(at):.3f} to 10^{max(at):.3f}"))
    rows.append(dict(item="capital sum at the inspection 16 draws before the crossing",
                     value=f"10^{min(prev):.3f} to 10^{max(prev):.3f}"))
    cells = [x for x in dec if x["condition"] == "fresh" and x["policy"] == "M" and x["limit_ns"] == BUDGETS[1]]
    first13 = [x["first_c13"] for x in cells]
    rows.append(dict(item="draw of the first class-13 table (1.376%) in the 16 streams",
                     value=f"{min(first13)} to {max(first13)}, median {median(first13)}"))
    rows.append(dict(item="fresh/M 45 s declarations made while class 2 (2/1,453 = 0.1376%) was unseen",
                     value=f"{sum('2' in x['unseen_classes'].split(';') for x in cells)} of {len(cells)}; "
                           f"class 10 unseen: {sum('10' in x['unseen_classes'].split(';') for x in cells)}"))
    gen_cells = [x for x in res["graded"] if x["condition"] == "gen" and x["policy"] == "M"
                 and x["limit_ns"] == BUDGETS[1]]
    raw, old_gen = sum(x["zero_raw"] for x in gen_cells), sum(x["old"] for x in gen_cells)
    rows.append(dict(item="M 45 s: zero scores from exact byte repeats among draws of an already drawn class",
                     value=f"gen {raw} of {old_gen} ({100 * raw / old_gen:.2f}%); fresh "
                           f"{sum(x['zero_raw'] for x in cells)} of {sum(x['old'] for x in cells)}"))
    e = {r["rule"]: r for r in expectations}
    allc = e["all_classes"]
    decl = sorted(x["draws"] for x in cells)
    rows.append(dict(item="pre-freeze expectation (all_classes, 20,000 simulated streams) vs observed fresh/M 45 s",
                     value=f"declaration draw p10/median/p90 {allc['declaration_draw_p10']}/"
                           f"{allc['declaration_draw_median']}/{allc['declaration_draw_p90']} expected vs observed "
                           f"min/median/max {decl[0]}/{median(decl)}/{decl[-1]}; correct with class 2 unseen "
                           f"{100 * float(allc['correct_with_c2_unseen']):.1f}% expected vs "
                           f"{sum('2' in x['unseen_classes'].split(';') for x in cells)}/16 observed"))
    return rows


def same(mine, theirs):
    if str(mine) == theirs:
        return True
    try:
        a, b = float(mine), float(theirs)
    except (TypeError, ValueError):
        return False
    digits = len(theirs.split(".")[1]) if "." in theirs and "e" not in theirs.lower() else 0
    return abs(a - b) <= 1.01 * 10 ** (-digits) * (1 if digits else 0) + 1e-9 * max(1.0, abs(b))


def crosscheck(name, mine, keys):
    path = EXP / name
    if not path.exists():
        return dict(file=f"../{name}", rows="missing", values_compared=0, mismatches="", examples="")
    theirs = list(csv.DictReader(path.open(newline="")))
    index = {tuple(str(r[k]) for k in keys): r for r in mine}
    need(len(index) == len(mine), f"{name}: duplicate keys in my table")
    compared = bad = 0
    examples = []
    for r in theirs:
        key = tuple(r[k] for k in keys)
        m = index.get(key)
        if m is None:
            bad += 1
            examples.append(f"row {key} missing")
            continue
        for col, val in r.items():
            if col in keys or col not in m:
                continue
            compared += 1
            if not same(m[col], val):
                bad += 1
                if len(examples) < 5:
                    examples.append(f"{key} {col}: mine {m[col]} theirs {val}")
    need(len(theirs) == len(mine), f"{name}: {len(theirs)} rows vs {len(mine)}")
    return dict(file=f"../{name}", rows=len(theirs), values_compared=compared, mismatches=bad,
                examples="; ".join(examples))


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="ascii") as f:
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    need(sys.flags.dont_write_bytecode, "run as python -B")
    man = json.loads((EXP / "input_manifest.json").read_text())
    check_hashes(man)
    check_metadata(man)
    law = build_law(man)
    streams = regenerate(man, law)
    res = score_all(man, streams)
    self_test()
    graded = sorted(res["graded"], key=lambda x: (x["host"], x["trial"], CONDITIONS.index(x["condition"]),
                                                  POLICIES.index(x["policy"]), x["limit_ns"]))
    summary = summarize(graded, res["ctrl"])
    paired, decl = paired_tables(graded, res["ctrl"])
    comp, draw = cost_tables(res["costs"], res["work"])
    streams_rows = stream_table(streams, graded, res["ctrl"])
    with (EXP / "expectations.csv").open(newline="") as fh:
        expectations = list(csv.DictReader(fh))
    post = posthoc(res, streams, expectations)
    for r in post:
        note(f"post hoc: {r['item']}: {r['value']}")
    keyed = [dict(x, limit_s=x["limit_s"]) for x in summary]
    for x in keyed:
        x["limit_s"] = str(x["limit_s"])
    checks = [crosscheck("graded_endpoints.csv", [dict(x, limit_ns=str(x["limit_ns"])) for x in graded],
                         ("host", "trial", "condition", "policy", "limit_ns")),
              crosscheck("ideal_label_control.csv", res["ctrl"], ("host", "trial", "condition", "control")),
              crosscheck("summary.csv", keyed, ("condition", "policy", "limit_s")),
              crosscheck("paired.csv", [dict(x, limit_s=str(x["limit_s"])) for x in paired],
                         ("comparison", "within", "limit_s")),
              crosscheck("declaration_pairs.csv", [dict(x, limit_s=str(x["limit_s"])) for x in decl],
                         ("comparison", "within", "limit_s")),
              crosscheck("comparison_costs.csv", comp, ("condition", "policy", "position", "outcome")),
              crosscheck("draw_cpu.csv", draw, ("condition", "policy", "action"))]
    total = sum(c["values_compared"] for c in checks)
    bad = sum(c["mismatches"] or 0 for c in checks if c["rows"] != "missing")
    need(bad == 0, f"cross-check with ../score.py: {bad} mismatches: {[c['examples'] for c in checks if c['mismatches']]}")
    note(f"cross-check with the outputs of the pre-registered ../score.py: {total:,} shared values in "
         f"{sum(c['rows'] != 'missing' for c in checks)} files, 0 mismatches")
    primary = [x for x in summary if (x["condition"], x["policy"], x["limit_s"]) == ("fresh", "M", 45.0)][0]
    note(f"PRIMARY fresh/M 45 s: {primary['correct']}/{primary['streams']} correct (Clopper-Pearson 95% "
         f"{100 * primary['cp95_low']:.2f}-{100 * primary['cp95_high']:.2f}%; host1 {primary['correct_host1']}/8, "
         f"host2 {primary['correct_host2']}/8; conservative two-host 95% "
         f"{100 * primary['two_host_conservative95_low']:.2f}-{100 * primary['two_host_conservative95_high']:.2f}%), "
         f"false {primary['false']}, abstained cpu {primary['cpu']}, horizon {primary['horizon']}")
    note("ALL CHECKS PASSED")
    save("graded_endpoints.csv", graded)
    save("summary.csv", summary)
    save("paired.csv", paired)
    save("declaration_pairs.csv", decl)
    save("ideal_label_control.csv", res["ctrl"])
    save("streams.csv", streams_rows)
    save("posthoc.csv", post)
    save("comparison_costs.csv", comp)
    save("draw_cpu.csv", draw)
    save("crosscheck.csv", checks)


if __name__ == "__main__":
    try:
        main()
    except Reject as exc:
        print(f"REJECT: {exc}", file=sys.stderr)
        sys.exit(1)
