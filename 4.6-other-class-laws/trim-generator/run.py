import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]
ROOT = Q
NBIT = Q / "4.5-spectral-collision" / "nbit"
TMP = ROOT / "4.6-other-class-laws/trim-generator/output"
REFS = ROOT / "data/qam/bank/refs.bin"
BUILD = TMP / "build-win"
EXE = BUILD / "trim.exe"
FLAGS = ["-std=c++20", "-O3", "-DNDEBUG", "-static", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
CAP = 1 << 30
THREADS = 16

sys.path.insert(0, str(NBIT))
import present as P


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd):
    print(" ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    done = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    print(done.stdout, end="")
    print(done.stderr, end="", file=sys.stderr)
    if done.returncode:
        raise SystemExit(f"command failed with exit code {done.returncode}")
    return {"cmd": [str(c) for c in cmd], "stdout": done.stdout, "wall_s": round(time.time() - t0, 3)}


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    gxx = shutil.which("g++")
    version = subprocess.run([gxx, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    run([gxx, *FLAGS, "-I", NBIT, HERE / "trim.cpp", "-o", EXE])
    return {"compiler": version, "flags": FLAGS, "exe_sha256": sha(EXE.read_bytes()),
            "trim_cpp_sha256": sha((HERE / "trim.cpp").read_bytes()),
            "ea_hpp_sha256": sha((NBIT / "ea.hpp").read_bytes())}


def inputs():
    folder = TMP / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in (6, 7):
        data = P.load_catalog(n).tobytes()
        (folder / f"catalog{n}.bin").write_bytes(data)
        out[f"catalog{n}.bin"] = sha(data)
    return folder, out


def generator(name, folder):
    if name == "v1":
        return {"m": 7, "parents": folder / "catalog7.bin", "catalog": folder / "catalog6.bin"}
    return {"m": 8, "parents": REFS, "catalog": folder / "catalog7.bin"}


def read_accepted(path, m):
    size = 1 << (m - 1)
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if raw.size % (4 + size):
        raise ValueError("accepted.bin size")
    rec = raw.reshape(-1, 4 + size)
    parent = rec[:, 0].astype(np.int64) | (rec[:, 1].astype(np.int64) << 8)
    return parent, rec[:, 2].astype(np.int64), rec[:, 3].astype(np.int64), rec[:, 4:].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("generator", choices=("v1", "main"))
    args = parser.parse_args()
    info = {"generator": args.generator, "build": build()}
    folder, info["inputs_sha256"] = inputs()
    gen = generator(args.generator, folder)
    info["parents_file"] = str(gen["parents"].relative_to(ROOT).as_posix())
    info["parents_sha256"] = sha(gen["parents"].read_bytes())
    work = TMP / args.generator
    work.mkdir(parents=True, exist_ok=True)
    accepted, stats = work / "accepted.bin", work / "stats.csv"
    info["enum"] = run([EXE, "enum", gen["m"], gen["parents"], accepted, stats])
    parent, alpha, beta, tables = read_accepted(accepted, gen["m"])
    _, first, inverse = np.unique(tables, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    distinct = tables[first[order]]
    (work / "tables.bin").write_bytes(distinct.tobytes())
    info["accepted"] = int(len(tables))
    info["distinct_tables"] = int(len(distinct))
    if len(distinct):
        info["classify"] = run([EXE, "classify", gen["m"] - 1, work / "tables.bin", gen["catalog"], CAP, THREADS,
                                work / "classify.csv"])
    info["sha256"] = {p.name: sha(p.read_bytes()) for p in sorted(work.iterdir()) if p.is_file() and p.suffix != ".json"}
    (work / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: info[k] for k in ("generator", "accepted", "distinct_tables")}, indent=2))


if __name__ == "__main__":
    main()
