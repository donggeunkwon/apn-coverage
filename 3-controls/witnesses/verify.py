import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT.parent / "witness-search"
sys.path.insert(0, str(EXTERNAL))
from witness import generate, get_data, linear_table, orthogonal_spectra


POLYNOMIALS = {
    "1.1": [(0, 3)],
    "1.2": [(0, 9)],
    "1.3": [(0, 3), *((0, 9 * 2**i) for i in range(8))],
    "1.4": [(0, 9), *((0, 3 * 2**i) for i in range(8))],
    "1.5": [(0, 3), (245, 33), (183, 66), (21, 144)],
    "2.1": [(0, 3), (0, 17), (16, 18), (16, 33), (15, 48)],
}
LABELS = {
    "CLASS-001": ("A", "2.1"), "CLASS-002": ("F", "1.2"),
    "CLASS-003": ("D", "1.4"), "CLASS-004": ("B", "1.5"),
    "CLASS-005": ("E", "1.1"), "CLASS-006": ("C", "1.3"),
}
UNIT_BASIS = [1 << i for i in range(8)]


def historical_luts():
    powers = [1]
    for _ in range(255):
        high = powers[-1] & 128
        powers.append((powers[-1] << 1) ^ (0x11D if high else 0))
    assert len(set(powers[:-1])) == 255 and powers[-1] == 1
    result = {}
    for row, terms in POLYNOMIALS.items():
        lut = [0] * 256
        for i, x in enumerate(powers[:-1]):
            for coefficient_power, exponent in terms:
                lut[x] ^= powers[(coefficient_power + exponent * i) % 255]
        result[row] = lut
    return result


def sha(lut):
    return hashlib.sha256(bytes(lut)).hexdigest()


@dataclass
class Map:
    A: list
    B: list
    C: list
    c0: int

    @classmethod
    def recover(cls, columns, source, target):
        assert len(columns) == 16
        a, b = linear_table(columns[:8]), linear_table(columns[8:])
        d = [target[a[x]] ^ b[source[x]] for x in range(256)]
        return cls(columns[:8], columns[8:], [d[i] ^ d[0] for i in UNIT_BASIS], d[0])

    def tables(self):
        a, b, c = map(linear_table, [self.A, self.B, self.C])
        assert len(set(a)) == len(set(b)) == 256
        return a, b, c

    def check(self, source, target):
        a, b, c = self.tables()
        assert all(target[a[x]] == (b[source[x]] ^ c[x] ^ self.c0) for x in range(256))

    def inverse(self):
        a, b, c = self.tables()
        ai, bi = [0] * 256, [0] * 256
        for x in range(256):
            ai[a[x]] = x
            bi[b[x]] = x
        return Map([ai[x] for x in UNIT_BASIS], [bi[x] for x in UNIT_BASIS],
                   [bi[c[ai[x]]] for x in UNIT_BASIS], bi[self.c0])

    def then(self, nxt):
        a, b, c = nxt.tables()
        return Map([a[x] for x in self.A], [b[x] for x in self.B],
                   [b[first] ^ c[second] for first, second in zip(self.C, self.A)],
                   b[self.c0] ^ nxt.c0)


def build_bridges(groups, by_hash, old, executable):
    jobs = {g: [members[0], LABELS[g][1]] for g, members in groups.items()}
    basis_pairs = generate(jobs, {**by_hash, **old}, executable)
    bridges = {}
    for group, members in sorted(groups.items()):
        letter, row = LABELS[group]
        proto, target = by_hash[members[0]], old[row]
        bridge = Map.recover(basis_pairs[row], proto, target)
        bridge.check(proto, target)
        bridges[group] = dict(paper_class=letter, ep_table9=row, members=len(members),
                              prototype_sha256=sha(proto), ep_lut_sha256=sha(target),
                              ep_lut_hex=bytes(target).hex(), ea=asdict(bridge))
    return bridges


def check_all(groups, by_hash, old, bridges, export=None):
    with (EXTERNAL / "ea_witnesses.csv").open(newline="") as f:
        rows = list(csv.reader(f))[1:]
        within = {row[0]: list(map(int, row[1:])) for row in rows}
    assert len(rows) == len(within) == 560
    assert set(bridges) == set(groups) == set(LABELS) and len(old) == 6
    seen, spectra, export_rows = set(), set(), []
    total_inputs = 0
    for group, members in sorted(groups.items()):
        record, (letter, row) = bridges[group], LABELS[group]
        proto_key, target = members[0], old[row]
        proto = by_hash[proto_key]
        assert record["paper_class"] == letter and record["ep_table9"] == row
        assert int(record["members"]) == len(members)
        assert record["prototype_sha256"] == sha(proto)
        assert record["ep_lut_sha256"] == sha(target)
        assert bytes.fromhex(record["ep_lut_hex"]) == bytes(target)
        bridge = Map(**record["ea"])
        bridge.check(proto, target)
        sig = orthogonal_spectra(target)
        assert sig == orthogonal_spectra(proto) and sig not in spectra
        spectra.add(sig)
        for key in members:
            member = by_hash[key]
            assert key == sha(member)[:16] and key not in seen
            seen.add(key)
            if key == proto_key:
                direct = bridge
            else:
                inside = Map.recover(within[key], proto, member)
                inside.check(proto, member)
                direct = inside.inverse().then(bridge)
            direct.check(member, target)
            total_inputs += len(member)
            if export:
                columns = [*direct.A, *direct.B, *direct.C, direct.c0]
                export_rows.append([sha(member), group, row, sha(target), *columns])
    assert seen == set(by_hash) and len(seen) == 566 and total_inputs == 144896
    if export:
        with export.open("w", newline="", encoding="ascii") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["source_sha256", "group", "ep_row", "target_sha256",
                             *[f"{name}{i}" for name in "ABC" for i in range(8)], "c0"])
            writer.writerows(export_rows)
    print(f"Verified {len(bridges)} bridges, {len(seen)} direct EA maps, {total_inputs:,} inputs.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path, nargs="?", default=ROOT / "input",
                        help="Kuznetsov cache (default: bundled input)")
    parser.add_argument("--generate", action="store_true", help="regenerate the six bridges using C++20")
    parser.add_argument("--export-composed", type=Path, help="save 566 independently usable EA maps")
    args = parser.parse_args()
    groups, by_hash = get_data(args.cache)
    old = historical_luts()
    certs = ROOT / "bridges.json"
    if args.generate:
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            binary = Path(temp) / ("ea.exe" if sys.platform == "win32" else "ea")
            cmd = ["g++", "-std=c++20", "-O2"]
            if sys.platform == "win32":
                cmd.append("-static")
            subprocess.run([*cmd, str(EXTERNAL / "find_witness.cpp"), "-o", str(binary)], check=True)
            bridges = build_bridges(groups, by_hash, old, binary)
        check_all(groups, by_hash, old, bridges, args.export_composed)
        certs.write_text(json.dumps(bridges, indent=2) + "\n", encoding="ascii")
    else:
        bridges = json.loads(certs.read_text(encoding="ascii"))
        check_all(groups, by_hash, old, bridges, args.export_composed)


if __name__ == "__main__":
    main()
