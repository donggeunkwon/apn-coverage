import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_SHA256 = "63fee0e355a01550f5301cf887d18722a4b8966544f487ca8c5e472a8af2cba2"


def multiply(x, y):
    product = 0
    while y:
        if y & 1:
            product ^= x
        x <<= 1
        if x & 0x100:
            x ^= 0x11d
        y >>= 1
    return product


def power(x, k):
    result = 1
    while k:
        if k & 1:
            result = multiply(result, x)
        x = multiply(x, x)
        k >>= 1
    return result


def trace(x):
    result = 0
    for _ in range(8):
        result ^= x
        x = multiply(x, x)
    assert result in (0, 1)
    return result


def paper_values(x):
    def term(k, d):
        return multiply(power(2, k), power(x, d))
    x3, x9 = power(x, 3), power(x, 9)
    return {
        "1.1": x3, "1.2": x9, "1.3": x3 ^ trace(x9), "1.4": x9 ^ trace(x3),
        "1.5": x3 ^ term(245, 33) ^ term(183, 66) ^ term(21, 144),
        "2.1": x3 ^ power(x, 17) ^ multiply(power(2, 16), power(x, 18) ^ power(x, 33))
               ^ term(15, 48),
    }


def apply_columns(columns):
    result = []
    for x in range(256):
        value = 0
        for k, column in enumerate(columns):
            if x >> k & 1:
                value ^= column
        result.append(value)
    return result


def bellini_checker():
    import numpy as np
    path = ROOT.parent / "bellini/upstream/lib/apnsearch/equivalence.py"
    source = path.read_bytes()
    assert hashlib.sha256(source).hexdigest() == "122145108be8bdfa45421169493d9a50e8af0021999353da0905409d3d74b775"
    tree = ast.parse(source, filename=str(path))
    names = {"check_certificate", "rank", "is_affine", "apply"}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in tree.body} == names
    namespace = {"np": np}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["check_certificate"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path, nargs="?", default=ROOT.parents[1] / "data/kuznetsov")
    parser.add_argument("--bellini", action="store_true", help="also run Bellini's published NumPy checker")
    args = parser.parse_args()
    check_certificate = bellini_checker() if args.bellini else None
    source = (args.cache / "apn_all.json").read_bytes()
    assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
    raw_luts = [bytes(r["sbox"]) for r in json.loads(source)["functions"]]
    expected = {hashlib.sha256(lut).hexdigest(): lut for lut in raw_luts}
    assert len(expected) == len(raw_luts) == 566
    paper = [paper_values(x) for x in range(256)]
    targets = {row: bytes(table[row] for table in paper) for row in paper[0]}
    seen = set()
    with (ROOT / "composed.csv").open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            key = row["source_sha256"]
            assert key not in seen
            seen.add(key)
            target = targets[row["ep_row"]]
            assert row["target_sha256"] == hashlib.sha256(target).hexdigest()
            source = expected[key]
            a, b, c = [apply_columns([int(row[f"{name}{j}"]) for j in range(8)])
                       for name in "ABC"]
            assert len(set(a)) == len(set(b)) == 256
            assert all(target[a[x]] == (b[source[x]] ^ c[x] ^ int(row["c0"]))
                       for x in range(256)), key
            if check_certificate is not None:
                l1 = [b[1 << i] for i in range(8)]
                l2 = [a.index(1 << i) for i in range(8)]
                assert check_certificate(list(source), list(target), 8, l1, l2), key
    assert seen == set(expected)
    print(f"Direct CSV and original polynomial evaluation agree on all {len(seen)*256:,} pairs.")
    if args.bellini:
        print(f"Bellini's independent checker accepted {len(seen)} source-to-history certificates.")


if __name__ == "__main__":
    main()
