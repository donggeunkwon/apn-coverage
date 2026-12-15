import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
Q09 = HERE.parents[1]
CROSSWALK = Q09 / "3-controls/witnesses"
sys.path.insert(0, str(CROSSWALK))
from verify import EXTERNAL, Map, UNIT_BASIS, generate, historical_luts


ROWS = {
    "A": ("2.1", "2.1", 4),
    "B": ("1.5", "1.3", 7),
    "C": ("1.3", "1.2", 5),
    "D": ("1.4", "1.11", 6),
    "E": ("1.1", "1.1", 1),
    "F": ("1.2", "1.15", 2),
}
SOURCE_SHA = "63fee0e355a01550f5301cf887d18722a4b8966544f487ca8c5e472a8af2cba2"
WITNESS_SHA = "674bb24b8e5f843bbb7e992075bfb463f72f0c45274d80017b359e0e3cb9a9f9"
GOLD_SPECTRUM = {0: 35700, 2: 26520, 4: 3060}
SWITCHED_SPECTRUM = {0: 38004, 2: 22614, 4: 4008, 6: 630, 10: 24}


def sha(raw):
    return hashlib.sha256(bytes(raw)).hexdigest()


def multiply(a, b):
    product = 0
    while b:
        if b & 1:
            product ^= a
        a = (a << 1) ^ (0x11D if a & 128 else 0)
        b >>= 1
    return product


def power(x, exponent):
    result = 1
    while exponent:
        if exponent & 1:
            result = multiply(result, x)
        exponent >>= 1
        x = multiply(x, x)
    return result


def trace(x):
    value = 0
    for _ in range(8):
        value ^= x
        x = multiply(x, x)
    assert value in (0, 1)
    return value


def later_luts():
    targets = {group: [] for group in ROWS}
    u = [power(2, i) for i in range(255)]
    for x in range(256):
        x3, x9 = power(x, 3), power(x, 9)

        def correction(coefficient, p, q):
            bit = trace(multiply(u[p], x3) ^ multiply(u[q], x9))
            return u[coefficient] if bit else 0

        r11 = x3
        r12 = r11 ^ correction(0, 48, 0)
        r13 = r11 ^ correction(1, 63, 252)
        r15 = r12 ^ correction(51, 253, 102)
        r18 = r15 ^ correction(68, 153, 51)
        r111 = r18 ^ correction(85, 243, 170)
        r115 = r111 ^ correction(102, 6, 119)
        r21 = x3 ^ power(x, 17) ^ multiply(u[16], power(x, 18) ^ power(x, 33)) ^ multiply(u[15], power(x, 48))
        for group, value in zip("ABCDEF", (r21, r13, r12, r111, r11, r115)):
            targets[group].append(value)
    return targets


def ortho_spectrum(lut):
    normals = [0]
    for a in range(1, 256):
        offset = lut[0] ^ lut[a]
        image = {lut[x] ^ lut[x ^ a] ^ offset for x in range(256)}
        assert len(image) == 128 and 0 in image
        normal = sum(1 << i for i in range(8) if 1 << i not in image)
        assert normal and all((normal & y).bit_count() % 2 == 0 for y in image)
        normals.append(normal)
    histogram = Counter()
    for a in range(1, 256):
        row = [0] * 256
        for x in range(256):
            row[normals[x] ^ normals[x ^ a]] += 1
        histogram.update(row)
    assert sum(histogram.values()) == 255 * 256
    return dict(sorted(histogram.items()))


def make_bridges(early, later):
    identity = Map(UNIT_BASIS, UNIT_BASIS, [0] * 8, 0)
    jobs = {}
    originals = {}
    for group, (early_row, _, _) in ROWS.items():
        source = early[early_row]
        if source != later[group]:
            jobs[group] = [group + "_early", group + "_late"]
            originals[group + "_early"] = source
            originals[group + "_late"] = later[group]
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        binary = Path(temp) / ("edition.exe" if sys.platform == "win32" else "edition")
        flags = ["-static"] if sys.platform == "win32" else []
        subprocess.run(["g++", "-O2", "-std=c++20", *flags, str(EXTERNAL / "find_witness.cpp"),
                        "-o", str(binary)], check=True)
        found = generate(jobs, originals, binary)
    return {
        group: asdict(Map.recover(found[group + "_late"], early[row], later[group])
                      if group in jobs else identity)
        for group, (row, _, _) in ROWS.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate-bridges", action="store_true")
    args = parser.parse_args()
    early = historical_luts()
    later = later_luts()
    bridge_path = HERE / "edition_bridges.json"
    if args.regenerate_bridges:
        bridges = make_bridges(early, later)
    else:
        bridges = json.loads(bridge_path.read_bytes())
    raw = (Q09 / "data/kuznetsov/apn_all.json").read_bytes()
    assert sha(raw) == SOURCE_SHA
    tables = {sha(r["sbox"]): r["sbox"] for r in json.loads(raw)["functions"]}
    assert len(tables) == 566
    with (EXTERNAL / "observations.csv").open(newline="", encoding="ascii") as f:
        public_groups = {r["function_hash"]: (r["class_id"], r["sig_hash"]) for r in csv.DictReader(f)}
    assert len(public_groups) == len(tables)
    witness_path = CROSSWALK / "composed.csv"
    assert sha(witness_path.read_bytes()) == WITNESS_SHA
    groups_by_row = {early_row: group for group, (early_row, _, _) in ROWS.items()}
    details = []
    for group, (early_row, late_row, stable) in ROWS.items():
        Map(**bridges[group]).check(early[early_row], later[group])
        first_spectrum = ortho_spectrum(early[early_row])
        assert ortho_spectrum(later[group]) == first_spectrum
        details.append({"group": group, "eprint_row": early_row, "later_row": late_row,
                        "bdkm_no": stable, "target_sha256_eprint": sha(early[early_row]),
                        "target_sha256_later": sha(later[group]), "odds": first_spectrum})
    assert early["1.2"] == [power(x, 9) for x in range(256)]
    assert details[2]["odds"] == SWITCHED_SPECTRUM and details[5]["odds"] == GOLD_SPECTRUM
    sizes, identities, seen = Counter(), 0, set()
    with witness_path.open(newline="", encoding="ascii") as f:
        for rec in csv.DictReader(f):
            key, early_row = rec["source_sha256"], rec["ep_row"]
            assert key not in seen
            seen.add(key)
            table, group = tables[key], groups_by_row[early_row]
            source_group, source_signature = public_groups[key[:16]]
            assert rec["group"] == source_group
            assert (group == "F") == (source_signature == "d15183d1bdf9a1b4")
            direct = Map(*[[int(rec[f"{name}{i}"]) for i in range(8)] for name in "ABC"], int(rec["c0"]))
            assert rec["target_sha256"] == sha(early[early_row])
            direct.check(table, early[early_row])
            direct.then(Map(**bridges[group])).check(table, later[group])
            sizes[group] += 1
            identities += 256
            if group == "F":
                assert ortho_spectrum(table) == GOLD_SPECTRUM
    assert seen == set(tables) and sizes == dict(zip("ABCDEF", (362, 72, 36, 30, 36, 30)))
    assert identities == 144896
    if args.regenerate_bridges:
        bridge_path.write_text(json.dumps(bridges, indent=2) + "\n", encoding="ascii")
    result = dict(groups=details, sizes=dict(sizes), checks_per_edition=identities,
                  group_f_checks_per_edition=sizes["F"] * 256,
                  group_f_spectra_checked=sizes["F"],
                  seven_bit_growing_sup_false_probability=(1 - 0.01)**624)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
