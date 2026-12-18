"""Verify the release labels in Table 1 and the four EA maps from Table VII."""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import runpy
import urllib.request


HERE = Path(__file__).resolve().parent
PAPER = "https://arxiv.org/html/2606.11967v2"
DATA = ("https://raw.githubusercontent.com/KuznetsovKarazin/apn-gb-search/"
        "c63864cff55a78449397e12c78abcfaaaa7c06dc/data/")
REPORT = "found_apn_classes_report.json"
REPORT_HASH = "f918e33a0d2b3c191114d67cddaffa582f466ae75fa12bcc8759cde8c461ce68"
# Table 1 groups, release identifiers and rows in the July 2008 Table 9.
GROUPS = {
    "A": ("CLASS-001", "2.1"),
    "B": ("CLASS-004", "1.5"),
    "C": ("CLASS-006", "1.3"),
    "D": ("CLASS-003", "1.4"),
    "E": ("CLASS-005", "1.1"),
    "F": ("CLASS-002", "1.2"),
}


def require(ok, message):
    if not ok:
        raise SystemExit(f"Verification failed: {message}")


def read_input(local, url):
    if local is not None:
        return local.read_bytes()
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def rows_from_paper(text, table_id, labels):
    # The versioned arXiv HTML uses td for VI's labels and th for VII's.
    _, marker, tail = text.partition(f'id="{table_id}"')
    require(marker, f"missing figure {table_id} in arXiv HTML")
    table = tail.split("</figure>", 1)[0]
    rows = {}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table, re.S):
        cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.S)
        values = [html.unescape(re.sub(r"<[^>]+>", "", s)).strip() for s in cells]
        if values and values[0].startswith("CLASS-"):
            key = values[0].removeprefix("CLASS-")
            require(key not in rows, f"duplicate row {key} in {table_id}")
            rows[key] = values[1:]
    require(set(rows) == set(labels), f"unexpected labels in {table_id}")
    return rows


def verify_release(source, report, signatures, witness_dir, checker):
    require(hashlib.sha256(source).hexdigest() == checker["SOURCE_SHA256"], "release hash")
    require(hashlib.sha256(report).hexdigest() == REPORT_HASH, "classification report hash")
    tables = {}
    for row in json.loads(source)["functions"]:
        lut = bytes(row["sbox"])
        digest = hashlib.sha256(lut).hexdigest()
        require(len(lut) == 256 and row["hash"] == digest[:16], f"table {row['id']}")
        require(digest[:16] not in tables, "duplicate release key")
        tables[digest[:16]] = (digest, lut)
    require(len(tables) == 566, "release size")
    groups = json.loads(report)["classes"]
    by_id = {group["class_id"]: group for group in groups}
    require(len(groups) == len(by_id) == 6, "release group count")
    assignments = {}
    for label, (identifier, ep_row) in GROUPS.items():
        group = by_id[identifier]
        size, signature = signatures[label][:2]
        require(signature == group["ortho_sig_hash"], f"Table VI signature for {label}")
        require(int(size) == group["size"] == len(group["members"]), f"size of {label}")
        for member in group["members"]:
            digest, lut = tables[member["hash"]]
            require(digest not in assignments, f"duplicate assignment for {digest}")
            require(lut[:8] == bytes(member["first8"]), f"prefix for {digest}")
            assignments[digest] = (identifier, ep_row)
        print(f"Table VI {label} -> {identifier} ({size} tables) -> 2008 row {ep_row}")
    require(len(assignments) == 566, "missing release assignments")
    with (witness_dir / "composed.csv").open(encoding="ascii", newline="") as src:
        for row in csv.DictReader(src):
            pair = assignments.pop(row["source_sha256"], None)
            require(pair == (row["group"], row["ep_row"]), "release certificate assignment")
    require(not assignments, "missing certificate assignments")
    return {lut for _, lut in tables.values()}


def verify_printed(printed, released, checker):
    with (HERE / "table-vii.csv").open(encoding="ascii", newline="") as src:
        witnesses = list(csv.DictReader(src))
    require([row["printed_group"] for row in witnesses] == list("ABCD"), "certificate order")
    for row in witnesses:
        label = row["printed_group"]
        lut = bytes(map(int, printed[label][0].split(",")))
        require(len(lut) == 256, f"Table VII length for {label}")
        require(hashlib.sha256(lut).hexdigest() == row["source_sha256"], f"hash for {label}")
        require(lut not in released, f"byte-identical release match for {label}")
        target = row["target_group"]
        _, ep_row = GROUPS[target]
        columns = [bytes.fromhex(row[f"{name}_columns"]) for name in "ABC"]
        require(all(len(col) == 8 for col in columns), f"column count for {label}")
        a, b, c = map(checker["apply_columns"], columns)
        require(len(set(a)) == len(set(b)) == 256, f"invertibility for {label}")
        constant = int(row["c0"], 16)
        for x, value in enumerate(lut):
            expected = checker["paper_values"](a[x])[ep_row]
            require(expected == (b[value] ^ c[x] ^ constant), f"Table VII {label}, input {x}")
        print(f"Table VII {label} -> Table 1 {target}, checked 256 inputs")
    print("4 EA witnesses verified, 1,024 equalities, 0 exact matches in the 566 tables.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent, help="base artifact directory")
    parser.add_argument("--html", type=Path, help="local copy of the versioned arXiv HTML")
    parser.add_argument("--report", type=Path, help="local copy of the classification report")
    parser.add_argument("--release", type=Path, help="local copy of apn_all.json")
    args = parser.parse_args()
    witness_dir = args.root / "3-controls/witnesses"
    checker = runpy.run_path(str(witness_dir / "check_direct.py"))
    cached = args.root / "data/kuznetsov/apn_all.json"
    local = args.release
    if local is None and cached.is_file():
        local = cached
    source = read_input(local, DATA + "apn_all.json")
    report = read_input(args.report, DATA + REPORT)
    text = read_input(args.html, PAPER).decode("utf-8")
    signatures = rows_from_paper(text, "A1.T6", "ABCDEF")
    printed = rows_from_paper(text, "A1.T7", "ABCD")
    released = verify_release(source, report, signatures, witness_dir, checker)
    verify_printed(printed, released, checker)


if __name__ == "__main__":
    main()
