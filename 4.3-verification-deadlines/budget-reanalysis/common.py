import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q09 = HERE.parents[1]
ROOT = Q09
PC = Q09 / "4.3-verification-deadlines"
LIVE = PC / "live-search"
CENSUS = PC / "candidate-census"
DEADLINE = PC / "isolated-cpu"
GROWING = PC / "untimed-replay"
RARE = Q09 / "data/qam/rare-manifest.json"
BANK = ROOT / "data/qam/bank"
SCRATCH = ROOT / "build/budget-reanalysis"

HOSTS = (1, 2)
ARMS = (8, 32)
TRIALS = 32
HORIZON = 2048
SEED_MASTER = 2026121257
PRIMARY_BUDGETS = (750_000_000, 1_500_000_000)
REFERENCE_CLASSES = tuple(k for k in range(27) if k not in (0, 9, 18))

INPUTS = [
    *(LIVE / f"server{h}_{s}" for h in HOSTS for s in ("draws.csv.gz", "endpoints.csv", "metadata.txt")),
    LIVE / "input_manifest.json", LIVE / "runner.cpp", LIVE / "timing.csv",
    LIVE / "audit/endpoints.csv", LIVE / "audit/summary.csv", LIVE / "audit/paired.csv",
    LIVE / "audit/verification.json",
    LIVE / "profile-comparison/paths.csv", LIVE / "profile-comparison/summary.csv",
    CENSUS / "candidates.csv", CENSUS / "proofs.csv", CENSUS / "census.json",
    *(DEADLINE / f"server{h}_pass{p}.csv" for h in HOSTS for p in (1, 2)),
    DEADLINE / "servers_timing.csv",
    GROWING / "summary.csv",
    RARE,
    BANK / "blind-lut.bin", BANK / "refs.bin", BANK / "oracle.u8",
]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def rows(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(path, records, fields=None):
    fields = fields or list(records[0])
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_manifest():
    manifest = read_json(HERE / "input_manifest.json")
    for path in INPUTS:
        require(manifest["inputs"][rel(path)] == sha256_file(path), f"input changed: {rel(path)}")
    return manifest
