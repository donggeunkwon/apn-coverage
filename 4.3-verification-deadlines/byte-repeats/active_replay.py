import csv
import gzip
import json
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUN = ROOT / "4.3-verification-deadlines/live-search"
BANK = ROOT / "data/qam/bank"
LIMIT = 1_500_000_000
HORIZON = 2048


def digest(data):
    return sha256(data).hexdigest()


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def load_bank():
    candidates = (BANK / "measured-216.bin").read_bytes()
    full_refs = (BANK / "refs.bin").read_bytes()
    table = {}
    for row in read_rows(RUN.parent / "candidate-census/candidates.csv"):
        if int(row["cap"]) == 262144:
            offset = 256 * int(row["blind_index"])
            raw = candidates[offset:offset + 256]
            assert digest(raw) == row["sha256"]
            table[int(row["blind_index"])] = raw
    refs = [full_refs[k * 256:(k + 1) * 256] for k in range(27) if k not in (0, 9, 18)]
    manifest = json.loads((RUN / "input_manifest.json").read_text())["common_sha256"]
    assert len(set(table.values()) | set(refs)) == 240
    assert digest(b"".join(table[k] for k in range(216))) == manifest["candidates.bin"]
    assert digest(b"".join(refs)) == manifest["references.bin"]
    return table, refs


@lru_cache(maxsize=None)
def verify_witness(raw, ref, a, b, c, c0):
    def apply(columns):
        values = [0]
        for col in bytes.fromhex(columns):
            values += [v ^ col for v in values]
        assert len(values) == 256
        return values
    aa, bb, cc = map(apply, (a, b, c))
    assert len(set(aa)) == len(set(bb)) == 256
    assert all(ref[aa[x]] == bb[raw[x]] ^ cc[x] ^ c0 for x in range(256))


@lru_cache(maxsize=None)
def crosses(n, ones):
    zeros = n - ones
    weight = (400**n if not ones else 0) + 399**zeros * 99**ones + 398**zeros * 198**ones
    return weight >= 600 * 396**n


class Quiet64:
    def __init__(self):
        self.zero_run = self.n = self.ones = self.first = 0

    def step(self, t, y):
        active = t > 32 and self.zero_run >= 64
        if active:
            self.n += 1
            self.ones += y
        self.zero_run = 0 if y else self.zero_run + 1
        if t > 32 and t % 16 == 0 and not self.first and crosses(self.n, self.ones):
            self.first = t
        return active


def replay(rows, endpoint, audit, tables, refs):
    seen, linked = set(), set()
    observed, bytes_only = Quiet64(), Quiet64()
    counts = Counter()
    prefix = int(endpoint["draws"])
    reason = endpoint["reason"]
    ms = int(endpoint["ms"])
    admitted = 0
    for t, row in enumerate(rows, 1):
        assert int(row["t"]) == t
        if t > prefix:
            assert reason == "cpu" and int(row["elapsed_ns"]) > LIMIT
            continue
        assert int(row["elapsed_ns"]) <= LIMIT
        admitted += 1
        raw = tables[int(row["row"])]
        repeated = raw in seen
        action = row["action"]
        assert (action == "R") == repeated
        if repeated:
            y = 0
            category = "active_byte_zero"
        elif action == "W":
            ref = int(row["ref"])
            assert 0 <= ref < len(refs) and int(row["work_ns"]) <= ms * 1_000_000
            verify_witness(raw, refs[ref], *(row[k] for k in "ABC"), int(row["c0"]))
            y = int(ref not in linked)
            category = "active_one" if y else "active_ea_zero"
            linked.add(ref)
        else:
            assert action in {"N", "U", "D"}
            y = 1
            category = "active_one"
        seen.add(raw)
        active = observed.step(t, y)
        if active:
            counts[category] += 1
        assert (y, active, observed.n, observed.ones) == tuple(
            int(row[k]) for k in ("y", "active", "active_n", "active_y")
        )
        if not bytes_only.first:
            bytes_only.step(t, int(not repeated))
    assert admitted == prefix
    assert observed.first == (prefix if reason == "crossing" else 0)
    assert reason != "horizon" or prefix == HORIZON
    assert audit["reason"] == reason and int(audit["draws"]) == admitted
    assert (observed.n, observed.ones) == (int(audit["active_n"]), int(audit["active_y"]))
    assert sum(counts.values()) == observed.n
    return dict(
        host=int(endpoint["host"]), trial=int(endpoint["trial"]), ms=ms, reason=reason, draws=admitted,
        active_updates=observed.n, active_byte_zero=counts["active_byte_zero"],
        active_ea_zero=counts["active_ea_zero"], active_one=counts["active_one"],
        original_crossing_draw=observed.first, byte_only_crossing_draw=bytes_only.first,
    )


def write_csv(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    tables, refs = load_bank()
    verification = json.loads((RUN / "audit/verification.json").read_text())
    audit_path = RUN / "audit/endpoints.csv"
    assert digest(audit_path.read_bytes()) == verification["output_sha256"]["endpoints.csv"]
    audits = {(int(r["host"]), int(r["trial"]), int(r["ms"])): r
              for r in read_rows(audit_path) if int(r["limit_ns"]) == LIMIT}
    runs = []
    for host in (1, 2):
        draw_path = RUN / f"server{host}_draws.csv.gz"
        end_path = RUN / f"server{host}_endpoints.csv"
        hashes = verification["provenance"][str(host)]["sha256"]
        assert digest(draw_path.read_bytes()) == hashes["draws.csv.gz"]
        assert digest(end_path.read_bytes()) == hashes["endpoints.csv"]
        run_key = lambda r: tuple(int(r[k]) for k in ("host", "trial", "ms"))
        ends = {run_key(r): r for r in read_rows(end_path) if int(r["limit_ns"]) == LIMIT}
        for key, rows in groupby(read_rows(draw_path), key=run_key):
            runs.append(replay(rows, ends[key], audits[key], tables, refs))
    assert {(r["host"], r["trial"], r["ms"]) for r in runs} == set(audits) and len(runs) == 128
    runs.sort(key=lambda r: (r["ms"], r["host"], r["trial"]))
    summaries, comparisons = [], []
    for ms in (8, 32):
        policy = [r for r in runs if r["ms"] == ms]
        assert len(policy) == 64
        for group in ("all", "crossing", "abstain"):
            group_rows = [r for r in policy if group == "all" or (group == "crossing") == (r["reason"] == "crossing")]
            summaries.append(dict(
                ms=ms, group=group, campaigns=len(group_rows),
                **{k:sum(r[k] for r in group_rows) for k in
                   ("draws", "active_updates", "active_byte_zero", "active_ea_zero", "active_one")},
                campaigns_with_active_ea_zero=sum(r["active_ea_zero"] > 0 for r in group_rows),
            ))
        paired = Counter((bool(r["original_crossing_draw"]), bool(r["byte_only_crossing_draw"])) for r in policy)
        comparisons.append(dict(ms=ms, campaigns=len(policy), both=paired[True, True],
                                original_only=paired[True, False], byte_only=paired[False, True],
                                neither=paired[False, False]))
    write_csv("per_campaign.csv", runs)
    write_csv("active_updates.csv", summaries)
    write_csv("byte_only_same_prefix.csv", comparisons)
    for r in summaries + comparisons:
        print(r)


if __name__ == "__main__":
    main()
