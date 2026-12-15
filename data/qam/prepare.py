import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


PIN = "c13952d2458cb692171816b483f4e8ac0c62455a"
BLIND_SEED = 202612120961
EXPONENTS = [e for e in range(256) if e.bit_count() == 2]
TOKENS = {
    f"{prefix}x^{e}".encode(): (i, c)
    for i, e in enumerate(EXPONENTS)
    for c, prefix in enumerate(("", "a^85*", "a^170*"), start=1)
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def powers_of_alpha():
    powers = [1]
    for _ in range(254):
        v = powers[-1] << 1
        powers.append(v ^ 0x11D if v & 0x100 else v)
    if set(powers) != set(range(1, 256)):
        raise ValueError("primitive polynomial check failed")
    return np.array(powers, dtype=np.uint8)


def evaluation_blocks():
    alpha = powers_of_alpha()
    logs = np.zeros(256, dtype=np.int32)
    logs[alpha] = np.arange(255)
    blocks = []
    for start in range(0, len(EXPONENTS), 4):
        block = np.zeros((256, 256), dtype=np.uint8)
        for j, e in enumerate(EXPONENTS[start:start + 4]):
            choices = np.zeros((4, 256), dtype=np.uint8)
            for c, k in enumerate((0, 85, 170), start=1):
                choices[c, 1:] = alpha[(logs[1:] * e + k) % 255]
            block ^= choices[(np.arange(256) >> (2*j)) & 3]
        blocks.append(block)
    return blocks


def parse_list(raw):
    compact = b"".join(raw.split())
    if not compact.startswith(b"[") or not compact.endswith(b"]"):
        raise ValueError("Magma list brackets")
    polynomials = compact[1:-1].split(b",")
    codes = np.zeros((len(polynomials), 7), dtype=np.uint8)
    for row, poly in enumerate(polynomials):
        packed = [0] * 7
        for term in poly.split(b"+"):
            index, coefficient = TOKENS[term]
            group, offset = divmod(index, 4)
            shift = 2 * offset
            if (packed[group] >> shift) & 3:
                raise ValueError("repeated term")
            packed[group] |= coefficient << shift
        codes[row] = packed
    return codes


def prepare(source, output, summary):
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN or subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"]):
        raise ValueError("unexpected archive version or dirty upstream")
    output.mkdir(parents=True, exist_ok=True)
    blocks = evaluation_blocks()
    all_luts, all_labels, refs, stats = [], [], [], []
    owners = {}
    cross_class_duplicates = 0
    for label in range(27):
        path = source / f"rep{label+1}.txt"
        raw = path.read_bytes()
        git_blob = subprocess.check_output(["git", "-C", str(source), "show", "HEAD:"+path.name])
        if raw.replace(b"\r\n", b"\n") != git_blob.replace(b"\r\n", b"\n"):
            raise ValueError("working copy differs from Git blob")
        codes = parse_list(raw)
        luts = np.zeros((len(codes), 256), dtype=np.uint8)
        for group, block in enumerate(blocks):
            luts ^= block[codes[:, group]]
        for row in luts:
            key = row.tobytes()
            owner = owners.setdefault(key, label)
            cross_class_duplicates += (owner != label)
        all_luts.append(luts)
        all_labels.append(np.full(len(codes), label, dtype=np.uint8))
        refs.append(luts[0].copy())
        stats.append(dict(file=path.name,rows=len(codes),unique_luts=len(set(map(bytes, luts))),
                          git_blob_sha256=digest(git_blob)))
    if cross_class_duplicates:
        raise ValueError("identical functions in multiple source classes")
    labels = np.concatenate(all_labels)
    order = np.random.Generator(np.random.PCG64(BLIND_SEED)).permutation(len(labels))
    records = np.concatenate(all_luts)[order]
    objects = {"blind-lut.bin": records, "oracle.u8": labels[order], "refs.bin": np.array(refs)}
    hashes = {}
    for filename, obj in objects.items():
        obj.tofile(output / filename)
        hashes[filename] = digest(obj.tobytes())
    metadata = dict(repository="https://github.com/Simon-Berg/thesis", commit=PIN,
                    primitive_polynomial="0x11d", coefficient_powers=[0,85,170],
                    blinding_seed=BLIND_SEED, n=len(labels), unique_luts=len(owners),
                    identical_luts_across_classes=cross_class_duplicates, classes=stats, sha256=hashes)
    summary.write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf8")
    print(f"{len(labels)} rows; {len(owners)} distinct LUTs; output {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output, args.summary)
