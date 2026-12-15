import argparse
import base64
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
COMMIT = "c63864cff55a78449397e12c78abcfaaaa7c06dc"
PROJECT = "KuznetsovKarazin/apn-gb-search"
SOURCE = (
    "data/apn_all.json", "data/found_apn_classes_report.json",
    "seeds/batch_003_centers.json", "seeds/batch_004_centers.json",
)


def fetch(cache, offline):
    docs, hashes = {}, {}
    for name in SOURCE:
        path = cache / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            url = f"https://api.github.com/repos/{PROJECT}/contents/{name}?ref={COMMIT}"
            req = Request(url, headers={"User-Agent": "q09-data-reproduction"})
            with urlopen(req, timeout=30) as response:
                content = base64.b64decode(json.load(response)["content"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        content = path.read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        docs[name] = json.loads(content)
    return docs, hashes


def check_lut(sbox):
    assert len(sbox) == 256 and all(0 <= x < 256 for x in sbox)
    anf = list(sbox)
    for k in range(8):
        bit = 1 << k
        for index in range(256):
            if index & bit:
                anf[index] ^= anf[index ^ bit]
    assert max(i.bit_count() for i, coefficient in enumerate(anf) if coefficient) == 2
    for a in range(1, 256):
        assert len({sbox[x] ^ sbox[x ^ a] for x in range(256) if x < (x ^ a)}) == 128
    return "".join(str(anf[(1 << p) | (1 << q)] >> j & 1)
                   for p in range(5) for q in range(p + 1, 8) for j in range(8))


def export(cache, offline):
    docs, checksums = fetch(cache, offline)
    functions = docs[SOURCE[0]]["functions"]
    report = docs[SOURCE[1]]
    lookup, signature = {}, {}
    for group in report["classes"]:
        label = group["class_id"]
        signature[label] = group["ortho_sig_hash"]
        assert group["size"] == len(group["members"])
        for member in group["members"]:
            key = member["hash"]
            assert key not in lookup
            lookup[key] = (label, member)
    present, tag_rows = set(), defaultdict(list)
    columns = ["batch", "tag", "solution", "total", "function_hash", "class_id", "sig_hash"]
    rows = []
    for record in functions:
        key = record["hash"]
        assert key not in present and key == hashlib.sha256(bytes(record["sbox"])).hexdigest()[:16]
        present.add(key)
        label, member = lookup[key]
        assert member["id"] == f"APN-{record['id']:04d}"
        assert all(member[k] == record[k] for k in ("tag", "batch", "sol", "total"))
        fixed = check_lut(record["sbox"])
        tag_rows[record["batch"], record["tag"]].append(
            (record["sol"], record["total"], fixed, tuple(record["sbox"][:8])))
        rows.append([record["batch"], record["tag"], record["sol"], record["total"],
                     key, label, signature[label]])
    assert present == set(lookup)
    metadata = {}
    all_slices = set()
    for name in SOURCE[2:]:
        batch = Path(name).name[:9]
        doc = docs[name]
        tags = [(tag, rs) for (part, tag), rs in tag_rows.items() if part == batch]
        centers = {int(c["idx"]): c for c in doc["centers"]}
        assert len(tags) == len(centers) == doc["count"]
        tag_indices = set()
        for tag, rs in tags:
            idx = int(tag.rsplit("_", 1)[-1])
            tag_indices.add(idx)
            center = centers[idx]
            assert sorted(r[0] for r in rs) == list(range(1, len(rs) + 1))
            assert all(r[1] == len(rs) for r in rs)
            fixed = {r[2] for r in rs}
            assert fixed == {center["sig"]} and center["sig"] not in all_slices
            all_slices.add(center["sig"])
            assert tuple(center["sbox_first8"]) in {r[3] for r in rs}
        assert tag_indices == set(centers)
        metadata[batch] = dict(centers=len(tags), rows=sum(len(x) for _, x in tags),
                               generated_at=doc["generated_at"], random_seed=doc["random_seed"])
    assert len(all_slices) == len(tag_rows)
    assert all(pair["ccz"] is True for pair in report["pairwise"])
    parent = {member["id"]: member["id"] for _, member in lookup.values()}
    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node
    for pair in report["pairwise"]:
        parent[root(pair["a"])] = root(pair["b"])
    for group in report["classes"]:
        assert len({root(member["id"]) for member in group["members"]}) == 1
    assert len({root(i) for i in parent}) == len(report["classes"]) == len(set(signature.values()))
    with (ROOT / "observations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(sorted(rows))
    audit = dict(project=PROJECT, commit=COMMIT, source_sha256=checksums, batches=metadata,
                 distinct_slice_signatures=len(all_slices), audited_quadratic_apn_luts=len(rows),
                 assumed_positive_edges=len(report["pairwise"]),
                 author_exact_ccz_tests=report["exact_ccz_tests"], distinct_signature_groups=len(signature))
    (ROOT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    export(args.cache, args.offline)
