import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from prepare import ROOT


def linear_table(basis):
    assert len(basis) == 8 and all(0 <= v < 256 for v in basis)
    t = [0]
    for v in basis:
        t.extend([x ^ v for x in t])
    return t


def orthogonal_spectra(sbox):
    ortho = [0]
    for a in range(1, 256):
        cols = [sbox[0] ^ sbox[a] ^ sbox[1 << i] ^ sbox[a ^ (1 << i)] for i in range(8)]
        u, = [u for u in range(1, 256) if all((u & col).bit_count() % 2 == 0 for col in cols)]
        ortho.append(u)
    differential, walsh = Counter(), Counter()
    for a in range(1, 256):
        derivative = Counter(ortho[x] ^ ortho[x ^ a] for x in range(256))
        differential.update(derivative.values())
        differential[0] += 256 - len(derivative)
    for b in range(1, 256):
        values = [1 - 2 * ((b & x).bit_count() % 2) for x in ortho]
        for k in range(8):
            half = 1 << k
            for i in range(0, 256, 2 * half):
                for j in range(i, i + half):
                    lo, hi = values[j], values[j + half]
                    values[j], values[j + half] = lo + hi, lo - hi
        walsh.update(map(abs, values))
    return tuple(sorted(differential.items())), tuple(sorted(walsh.items()))


def get_data(cache):
    raw = (cache / "data/apn_all.json").read_bytes()
    audit = json.loads((ROOT / "audit.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == audit["source_sha256"]["data/apn_all.json"]
    by_hash = {r["hash"]: r["sbox"] for r in json.loads(raw)["functions"]}
    groups = defaultdict(list)
    with (ROOT / "observations.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            groups[r["class_id"]].append(r["function_hash"])
    return groups, by_hash


def generate(groups, by_hash, executable):
    lines = [str(len(groups))]
    for members in groups.values():
        ref, *others = members
        lines.append(" ".join(map(str, by_hash[ref])))
        lines.append(str(len(others)))
        for h in others:
            lines.append(h + " " + " ".join(map(str, by_hash[h])))
    produced = {}
    with tempfile.TemporaryFile(mode="w+", encoding="ascii") as temp:
        temp.write("\n".join(lines) + "\n")
        temp.seek(0)
        with subprocess.Popen([executable], stdin=temp, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                key, *values = line.split()
                produced[key] = list(map(int, values))
                if len(produced) % 100 == 0:
                    print(f"Found {len(produced)} maps", flush=True)
            if proc.wait() != 0:
                raise RuntimeError(f"Witness search exited with {proc.returncode}")
    return produced


def verify(groups, by_hash, witnesses):
    checked = 0
    signatures = {}
    protos = []
    for label, members in groups.items():
        ref, *others = members
        source = by_hash[ref]
        signatures[ref] = orthogonal_spectra(source)
        differential = " ".join(f"{v}={n}" for v, n in signatures[ref][0])
        protos.append([label, ref, str(len(members)), differential])
        for key in others:
            ab, target = witnesses[key], by_hash[key]
            assert len(ab) == 16
            a, b = linear_table(ab[:8]), linear_table(ab[8:])
            assert len(set(a)) == len(set(b)) == 256
            difference = [target[a[x]] ^ b[source[x]] for x in range(256)]
            c0 = difference[0]
            c = linear_table([difference[1 << i] ^ c0 for i in range(8)])
            assert all(difference[x] == (c[x] ^ c0) for x in range(256)), key
            checked += 1
    assert checked == len(witnesses)
    assert len(set(signatures.values())) == len(groups)
    assert len({sig[0] for sig in signatures.values()}) == len(groups)
    return checked, protos


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--generate", type=Path, help="Path to compiled find_witness")
    args = p.parse_args()
    groups, by_hash = get_data(args.cache)
    path = ROOT / "ea_witnesses.csv"
    if args.generate:
        witnesses = generate(groups, by_hash, args.generate.resolve())
    else:
        with path.open(newline="") as f:
            witnesses = {r[0]: list(map(int, r[1:])) for r in list(csv.reader(f))[1:]}
    checked, prototypes = verify(groups, by_hash, witnesses)
    if args.generate:
        with path.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["function_hash", *[f"A{i}" for i in range(8)], *[f"B{i}" for i in range(8)]])
            w.writerows([key, *value] for key, value in witnesses.items())
    print(f"{checked} EA witnesses verified at all 256 inputs")
    rep_path = ROOT / "ea_classes.csv"
    header = ["group", "prototype_hash", "size", "ortho_differential_spectrum_value=count"]
    if args.generate:
        with rep_path.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([header, *prototypes])
    else:
        with rep_path.open(newline="") as f:
            assert list(csv.reader(f)) == [header, *prototypes]
