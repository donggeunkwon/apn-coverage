import sys

sys.dont_write_bytecode = True

import csv
import gzip
import hashlib
import io
import json
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
TG = D.parent
Q = D.parents[2]
ROOT = Q
NBIT = Q / "4.5-spectral-collision/nbit"
GOLD = Q / "4.5-spectral-collision/gold-collision"
JOBS = ROOT / "build/trim-stopping"
ACCEPTED = ROOT / "4.6-other-class-laws/trim-generator/output/v1/accepted.bin"
PROPOSALS = TG / "trim76/proposals.csv.gz"
LAW = TG / "trim76/law.csv"
if str(NBIT) not in sys.path:
    sys.path.insert(0, str(NBIT))
import present as P

SEED = 2026121302
SMOKE_SEED = 2026121392
EXPECTATION_SEED = 2026121393
NB = 6
M = 7
H = 8192
TRIALS = 8
HOSTS = (1, 2)
CONDITIONS = ("gen", "fresh")
POLICIES = ("S", "M")
MAX_REFS = 64
SENT_CODE = ("ea.hpp", "runner.cpp", "host.sh")
ANALYSIS = ("prepare.py", "score.py", "run_hosts.py", "expectations.py")

ACCEPTED_SHA = "83ae8829dc4e0e4310088396e9404f53c06983399255551b0b4368fa2a30be6e"
PROPOSALS_SHA = "0a2ba2c2aa179cf243d38ee9c98babe7ab22ebee3e3c0ba314cee16caee3e3c0"
LAW_SHA = "92cb72bbee5d78338550de3b73d3111d92117b2b3855ad3ecfcecf82af21ee3b"
EA_HPP_SHA = "acffa69b5615b0473bf236afff34402ce9dea63aebf26cd7b1a64d689f808214"
RUNNER_SHA = "83945f22286a0909b58a6c647f4682f7c3a97c353342bcdce559d28692419bb0"

WEIGHTS = {1: 160, 2: 2, 3: 0, 4: 139, 5: 125, 6: 153, 7: 138, 8: 146, 9: 148, 10: 8, 11: 0, 12: 414, 13: 20}
TOTAL = 1453
CLASSES = tuple(range(1, 14))

READ_ONLY = (
    "4.6-other-class-laws/trim-generator/output/v1/accepted.bin",
    "4.6-other-class-laws/trim-generator/trim76/proposals.csv.gz",
    "4.6-other-class-laws/trim-generator/trim76/law.csv",
    "4.6-other-class-laws/trim-generator/trim76/summary.json",
    "4.6-other-class-laws/trim-generator/input_manifest.json",
    "4.6-other-class-laws/trim-generator/output_manifest.json",
    "data/qapn/QAPN-6-6",
    "data/qapn/QAPN-7-7",
    "4.5-spectral-collision/nbit/ea.hpp",
    "4.5-spectral-collision/nbit/present.py",
    "4.5-spectral-collision/gold-collision/runner.cpp",
    "4.4-fresh-coordinates/reference-policies/runner.cpp",
    "4.4-fresh-coordinates/reference-policies/host.sh",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def trim(parent, alpha, beta):
    half = 1 << (M - 1)
    par = P.parity_table(1 << M).astype(np.int64)
    p = (alpha & -alpha).bit_length() - 1
    u = np.arange(half)
    r = (u & ((1 << p) - 1)) | ((u >> p) << (p + 1))
    phi = r | (par[r & alpha] << p)
    v = np.asarray(parent, dtype=np.int64)[phi]
    pb = (beta & -beta).bit_length() - 1
    w = np.where((v >> pb) & 1, v ^ beta, v)
    return ((w & ((1 << pb) - 1)) | ((w >> (pb + 1)) << pb)).astype(np.uint8)


@lru_cache(maxsize=1)
def catalog_odds():
    cat = P.load_catalog(NB)
    spectra = [tuple(int(v) for v in P.odds(row, NB)) for row in cat]
    need(len(set(spectra)) == len(cat) == 13, "QAPN-6-6 ODDS are not pairwise distinct")
    return cat, spectra


@lru_cache(maxsize=1)
def generator():
    raw = ACCEPTED.read_bytes()
    need(sha(raw) == ACCEPTED_SHA, "accepted.bin differs from the frozen enumeration record")
    need(sha(PROPOSALS.read_bytes()) == PROPOSALS_SHA, "trim76/proposals.csv.gz differs from the frozen output")
    need(sha(LAW.read_bytes()) == LAW_SHA, "trim76/law.csv differs from the frozen output")
    rec = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4 + (1 << NB))
    parent = rec[:, 0].astype(np.int64) | (rec[:, 1].astype(np.int64) << 8)
    alpha, beta, tables = rec[:, 2].astype(np.int64), rec[:, 3].astype(np.int64), rec[:, 4:].copy()
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(PROPOSALS.read_bytes()).decode("ascii"))))
    need(len(rows) == len(tables) == TOTAL, "number of accepted proposals")
    classes = np.array([int(r["class"]) for r in rows], dtype=np.uint8)
    for i, r in enumerate(rows):
        need((int(r["parent_qapn7_class"]), int(r["alpha"]), int(r["beta"])) ==
             (int(parent[i]) + 1, int(alpha[i]), int(beta[i])), f"proposal {i}: record order")
        need(r["table_sha256"] == sha(tables[i].tobytes()), f"proposal {i}: table hash")
    counts = np.bincount(classes, minlength=14)
    need({c: int(counts[c]) for c in CLASSES} == WEIGHTS and counts[0] == 0, "class counts differ from the law")
    with LAW.open(newline="") as fh:
        law = {int(r["class"]): int(r["accepted_proposals"]) for r in csv.DictReader(fh)}
    need(law == WEIGHTS, "trim76/law.csv differs from the registered weights")
    parents = P.load_catalog(M)
    for i in range(len(tables)):
        need(np.array_equal(trim(parents[parent[i]], int(alpha[i]), int(beta[i])), tables[i]),
             f"proposal {i}: table is not the trim of its parent")
    _, spectra = catalog_odds()
    distinct, first = np.unique(tables, axis=0, return_index=True)
    for t in distinct:
        need(P.ddt_max(t, NB) == 2 and P.algebraic_degree(t, NB) == 2, "accepted table not quadratic APN")
    for i in range(len(tables)):
        s = tuple(int(v) for v in P.odds(tables[i], NB))
        need(spectra.index(s) + 1 == int(classes[i]), f"proposal {i}: label differs from the ODDS class")
    keys = [tables[i].tobytes() for i in range(len(tables))]
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    shared = [v for v in groups.values() if len(v) > 1]
    for v in shared:
        need(len({int(classes[i]) for i in v}) == 1, "identical tables with different labels")
    facts = {"accepted_proposals": int(len(tables)), "distinct_tables": int(len(distinct)),
             "proposals_sharing_a_table": [[int(i) for i in v] for v in shared],
             "byte_repeat_probability": float(sum(len(v) ** 2 for v in groups.values())) / TOTAL ** 2,
             "class_repeat_probability": float(sum(w * w for w in WEIGHTS.values())) / TOTAL ** 2,
             "checks": ["accepted.bin, proposals.csv.gz and law.csv equal the frozen enumeration files",
                        "records and labels in the same order; class counts equal the law",
                        "every table rebuilt from its QAPN-7-7 parent with the generator charts",
                        "every table APN (ddt_max 2) and of algebraic degree 2",
                        "every label equals the unique QAPN-6-6 class with the same ODDS"]}
    return {"tables": tables, "classes": classes, "facts": facts}


def rng(seed, condition, host, trial, component):
    return np.random.default_rng(np.random.SeedSequence([seed, condition, host, trial, component]))


def make(host, trial, horizon=H, seed=SEED):
    g = generator()
    k = rng(seed, 0, host, trial, 0).integers(TOTAL, size=horizon)
    gen = g["tables"][k]
    fresh, _, _, _ = P.fresh(gen, NB, rng(seed, 1, host, trial, 1), rng(seed, 1, host, trial, 2),
                             rng(seed, 1, host, trial, 3))
    return k, g["classes"][k], {"gen": gen, "fresh": fresh}


def stream_name(condition, trial):
    return f"{condition}-{trial}.bin"


def code_files():
    files = {"ea.hpp": (NBIT / "ea.hpp").read_bytes(), "runner.cpp": (GOLD / "runner.cpp").read_bytes(),
             "host.sh": (D / "host.sh").read_bytes()}
    need(sha(files["ea.hpp"]) == EA_HPP_SHA, "nbit/ea.hpp differs from the toolkit version")
    need(sha(files["runner.cpp"]) == RUNNER_SHA, "gold-collision/runner.cpp differs from the frozen Gold runner")
    return files


def build(jobs, seed=SEED, horizon=H):
    code = code_files()
    out = {"hosts": {}, "local_oracle_sha256": {}}
    jobs.mkdir(parents=True, exist_ok=True)
    stats = {c: {"tables": 0, "digests": {}, "per_stream": []} for c in CONDITIONS}
    for host in HOSTS:
        path = jobs / f"host{host}"
        if path.exists():
            shutil.rmtree(path)
        path.mkdir()
        files = dict(code)
        for trial in range(TRIALS):
            k, classes, tables = make(host, trial, horizon=horizon, seed=seed)
            for name, data in ((f"oracle-{host}-{trial}.bin", classes.astype(np.uint8).tobytes()),
                               (f"proposals-{host}-{trial}.bin", k.astype("<u2").tobytes())):
                (jobs / name).write_bytes(data)
                out["local_oracle_sha256"][name] = sha(data)
            for cond in CONDITIONS:
                t = tables[cond]
                need(t.shape == (horizon, 1 << NB) and int(t.max()) < (1 << NB), "stream table shape")
                files[stream_name(cond, trial)] = t.tobytes()
                rows = {r.tobytes() for r in t}
                s = stats[cond]
                s["tables"] += len(t)
                s["per_stream"].append(len(rows))
                for r in rows:
                    s["digests"][r] = s["digests"].get(r, 0) + 1
        for name, data in files.items():
            (path / name).write_bytes(data)
        out["hosts"][str(host)] = {name: sha(data) for name, data in files.items()}
    out["distinct_tables"] = {c: {"tables": s["tables"], "distinct": len(s["digests"]),
                                  "min_distinct_per_stream": min(s["per_stream"]),
                                  "max_distinct_per_stream": max(s["per_stream"]),
                                  "tables_in_more_than_one_stream": sum(v > 1 for v in s["digests"].values())}
                              for c, s in stats.items()}
    return out


def pre_freeze_outputs():
    return [f for f in [D / "expectations.csv"] if f.exists()]


def manifest_for(jobs, seed=SEED, horizon=H):
    g = generator()
    manifest = {"experiment": "q09-coverage/r3-review-20261213/trim-generator/stopping", "seed": seed,
                "smoke_seed": SMOKE_SEED, "expectation_seed": EXPECTATION_SEED, "bits": NB, "horizon": horizon,
                "trials_per_host": TRIALS, "conditions": list(CONDITIONS), "policies": list(POLICIES),
                "max_refs": MAX_REFS,
                "seed_layout": "proposals: SeedSequence([seed, 0, host, trial, 0]) shared by both conditions; "
                               "fresh A, B, R: SeedSequence([seed, 1, host, trial, 1|2|3])",
                "law": {"total": TOTAL, "weights": {str(c): w for c, w in WEIGHTS.items()}},
                "generator": g["facts"],
                "catalog_odds_fnv1a64": {str(c): key_hash(s) for c, s in enumerate(catalog_odds()[1], 1)},
                "analysis_sha256": {n: sha((D / n).read_bytes()) for n in ANALYSIS if (D / n).exists()},
                "read_only_sources_sha256": {p: sha((ROOT / p).read_bytes()) for p in READ_ONLY},
                "pre_freeze_outputs_sha256": {f.name: sha(f.read_bytes()) for f in pre_freeze_outputs()}}
    manifest.update(build(jobs, seed, horizon))
    return manifest


def key_hash(values):
    h = 1469598103934665603
    for v in values:
        for b in range(4):
            h ^= (int(v) >> (8 * b)) & 255
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def main():
    need(sys.flags.dont_write_bytecode, "run as python -B")
    target = D / "input_manifest.json"
    need(not target.exists(), "input_manifest.json exists; the freeze is written once")
    manifest = manifest_for(JOBS)
    target.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("ascii"))
    print("bundles:", JOBS)
    print("generator:", {k: v for k, v in manifest["generator"].items() if k != "checks"})
    print("distinct tables:", manifest["distinct_tables"])
    print("protocol sha256:", manifest["protocol_sha256"])
    print("input_manifest.json sha256:", sha(target.read_bytes()))


if __name__ == "__main__":
    main()
