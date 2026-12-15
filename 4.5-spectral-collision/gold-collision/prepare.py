import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
ROOT = Q
NBIT = Q / "4.5-spectral-collision/nbit"
JOBS = ROOT / "build/gold-collision"
if str(NBIT) not in sys.path:
    sys.path.insert(0, str(NBIT))
import present as P

SEED = 2026121301
CALIBRATION_SEED = 2026121398
SMOKE_SEED = 2026121399
NB = 7
H = 8192
TRIALS = 8
HOSTS = (1, 2)
LAWS = ("L2", "L16", "L256")
G_PER_256 = (128, 16, 1)
POLICIES = ("S", "M", "T")
EXPONENTS = (3, 9)
MAX_REFS = 64
SENT_CODE = ("ea.hpp", "runner.cpp", "host.sh")
ANALYSIS = ("prepare.py", "score.py", "expectations.py")
READ_ONLY = ("4.5-spectral-collision/nbit/ea.hpp",
             "4.5-spectral-collision/nbit/present.py",
             "4.4-fresh-coordinates/reference-policies/runner.cpp",
             "4.4-fresh-coordinates/reference-policies/score.py",
             "4.4-fresh-coordinates/reference-policies/host.sh",
             "4.4-fresh-coordinates/reference-policies/input_manifest.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def generator(seed, law, host, trial, component):
    return np.random.default_rng(np.random.SeedSequence([seed, law, host, trial, component]))


def bases():
    return np.stack([P.power_table(NB, e) for e in EXPONENTS])


def weights(law):
    g = G_PER_256[law]
    return (256 - g, g)


def make(law, host, trial, horizon=H, seed=SEED):
    u = generator(seed, law, host, trial, 0).integers(256, size=horizon)
    classes = (u < G_PER_256[law]).astype(np.uint8)
    tables, _, _, _ = P.fresh(bases()[classes], NB, generator(seed, law, host, trial, 1),
                              generator(seed, law, host, trial, 2), generator(seed, law, host, trial, 3))
    return classes, tables


def stream_name(law, trial):
    return f"{LAWS[law]}-{trial}.bin"


def base_facts():
    b = bases()
    facts = {}
    for c, lut in enumerate(b):
        assert P.ddt_max(lut, NB) == 2 and P.algebraic_degree(lut, NB) == 2
        pi = P.ortho(lut, NB)
        td = P.td(pi, NB)
        facts[f"class{c}"] = {"exponent": EXPONENTS[c], "sha256": sha(lut.tobytes()),
                              "odds_cells": P.odds_cells(P.odds_from_ortho(pi, NB)),
                              "td_values": sorted(set(int(v) for v in td))}
    assert facts["class0"]["odds_cells"] == facts["class1"]["odds_cells"]
    assert facts["class0"]["td_values"] == [6258] and facts["class1"]["td_values"] == [6090]
    return facts


def build(jobs, seed=SEED, horizon=H):
    code = {"ea.hpp": (NBIT / "ea.hpp").read_bytes(), "runner.cpp": (D / "runner.cpp").read_bytes(),
            "host.sh": (D / "host.sh").read_bytes()}
    out = {"hosts": {}, "local_oracle_sha256": {}}
    jobs.mkdir(parents=True, exist_ok=True)
    digests, per_stream = {}, []
    for host in HOSTS:
        path = jobs / f"host{host}"
        if path.exists():
            shutil.rmtree(path)
        path.mkdir()
        files = dict(code)
        for law in range(len(LAWS)):
            for trial in range(TRIALS):
                classes, tables = make(law, host, trial, horizon=horizon, seed=seed)
                files[stream_name(law, trial)] = tables.tobytes()
                label = f"oracle-{host}-{LAWS[law]}-{trial}.bin"
                (jobs / label).write_bytes(classes.tobytes())
                out["local_oracle_sha256"][label] = sha(classes.tobytes())
                rows = {t.tobytes() for t in tables}
                per_stream.append(len(rows))
                for t in rows:
                    digests[t] = digests.get(t, 0) + 1
        for name, data in files.items():
            (path / name).write_bytes(data)
        out["hosts"][str(host)] = {name: sha(data) for name, data in files.items()}
    out["distinct_tables"] = {"tables": len(HOSTS) * len(LAWS) * TRIALS * horizon, "distinct": len(digests),
                              "min_distinct_per_stream": min(per_stream),
                              "tables_in_more_than_one_stream": sum(v > 1 for v in digests.values())}
    return out


def pre_freeze_outputs():
    return sorted(D.glob("calibration_*.csv")) + [f for f in [D / "expectations.csv"] if f.exists()]


def manifest_for(jobs, seed=SEED, horizon=H):
    manifest = {"experiment": "q09-coverage/r3-review-20261213/gold-collision", "seed": seed,
                "calibration_seed": CALIBRATION_SEED, "smoke_seed": SMOKE_SEED, "bits": NB, "horizon": horizon,
                "trials_per_host": TRIALS, "laws": list(LAWS), "g_per_256": list(G_PER_256),
                "policies": list(POLICIES), "max_refs": MAX_REFS, "bases": base_facts(),
                "analysis_sha256": {n: sha((D / n).read_bytes()) for n in ANALYSIS if (D / n).exists()},
                "read_only_sources_sha256": {p: sha((ROOT / p).read_bytes()) for p in READ_ONLY},
                "pre_freeze_outputs_sha256": {f.name: sha(f.read_bytes()) for f in pre_freeze_outputs()}}
    manifest.update(build(jobs, seed, horizon))
    return manifest


def main():
    assert sys.flags.dont_write_bytecode, "run as python -B"
    manifest = manifest_for(JOBS)
    (D / "input_manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("ascii"))
    print("bundles:", JOBS)
    print("distinct tables:", manifest["distinct_tables"])
    print("input_manifest.json sha256:", sha((D / "input_manifest.json").read_bytes()))


if __name__ == "__main__":
    main()
