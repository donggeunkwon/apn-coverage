from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby

import numpy as np

from common import (BANK, CENSUS, HORIZON, HOSTS, LIVE, RARE, REFERENCE_CLASSES, SEED_MASTER, TRIALS,
                    digest, read_json, require, rows)

ALTERNATIVES = (0.0, 0.0025, 0.005)


@lru_cache(maxsize=None)
def crosses(n, ones):
    zeros = n - ones
    total = (400 ** n if ones == 0 else 0) + 399 ** zeros * 99 ** ones + 398 ** zeros * 198 ** ones
    return total >= 600 * 396 ** n


class Gate:
    def __init__(self):
        self.zero_run = 0
        self.n = 0
        self.ones = 0
        self.capital = [1.0, 1.0, 1.0]
        self.float_disagreements = 0

    def step(self, t, y):
        active = t > 32 and self.zero_run >= 64
        if active:
            self.n += 1
            self.ones += y
            for j, a in enumerate(ALTERNATIVES):
                self.capital[j] *= a / .01 if y else (1 - a) / .99
        self.zero_run = 0 if y else self.zero_run + 1
        inspect = t > 32 and t % 16 == 0
        hit = inspect and crosses(self.n, self.ones)
        if inspect and hit != (sum(self.capital) >= 600):
            self.float_disagreements += 1
        return active, hit


def linear(columns_hex):
    columns = bytes.fromhex(columns_hex)
    require(len(columns) == 8, "eight linear-map columns")
    values = [0]
    for c in columns:
        values += [v ^ c for v in values]
    return values


@lru_cache(maxsize=None)
def check_witness(raw, target, a, b, c, c0):
    aa, bb, cc = linear(a), linear(b), linear(c)
    require(len(set(aa)) == 256 and len(set(bb)) == 256 and 0 <= c0 < 256, "non-invertible EA map")
    require(all(target[aa[x]] == bb[raw[x]] ^ cc[x] ^ c0 for x in range(256)), "W witness fails")
    return True


def load_bank():
    census = read_json(CENSUS / "census.json")
    lut = (BANK / "blind-lut.bin").read_bytes()
    oracle = (BANK / "oracle.u8").read_bytes()
    full_refs = (BANK / "refs.bin").read_bytes()
    require(digest(lut) == census["bank_hashes"]["blind-lut.bin"] and digest(oracle) ==
            census["bank_hashes"]["oracle.u8"] and digest(full_refs) == census["bank_hashes"]["refs.bin"],
            "QAM bank digests")
    chosen = sorted((r for r in rows(CENSUS / "candidates.csv") if r["cap"] == "262144"),
                    key=lambda r: int(r["blind_index"]))
    require([int(r["blind_index"]) for r in chosen] == list(range(216)), "blind order")
    tables, labels = [], []
    for r in chosen:
        i = int(r["archive_row"])
        raw = lut[256 * i:256 * (i + 1)]
        require(digest(raw) == r["sha256"] and oracle[i] == int(r["class_id"]), "candidate identity or label")
        tables.append(raw)
        labels.append(oracle[i])
    refs = [full_refs[256 * k:256 * (k + 1)] for k in REFERENCE_CLASSES]
    manifest = read_json(LIVE / "input_manifest.json")["common_sha256"]
    require(digest(b"".join(tables)) == manifest["candidates.bin"], "candidates.bin digest")
    require(digest(b"".join(refs)) == manifest["references.bin"], "references.bin digest")
    require(len(set(tables) | set(refs)) == 240 and Counter(labels) == {k: 8 for k in range(27)},
            "240 distinct LUTs, eight candidates per class")
    weights = {int(k): v for k, v in read_json(RARE)["counts"].items()}
    require(sum(weights.values()) == 194770 and weights[0] == 34 and len(weights) == 27, "rare law")
    return tables, labels, refs, weights


def deep_ledger(labels):
    ledger = {}
    for r in rows(CENSUS / "proofs.csv"):
        if r["cap"] != "262144":
            continue
        i = int(r["blind_index"])
        if labels[i] in REFERENCE_CLASSES:
            require(r["status"] == "W" and REFERENCE_CLASSES[int(r["ref_index"])] == labels[i], "deep W")
            ledger[i] = ("W", int(r["ref_index"]), r["A"], r["B"], r["C"], int(r["c0"]))
        else:
            require(r["status"] == "N", "deep N")
            ledger[i] = ("N", -1, "", "", "", 0)
    require(len(ledger) == 216, "deep ledger coverage")
    return ledger


def stream_for(host, trial, labels, weights):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED_MASTER, host, trial])))
    boundaries = np.cumsum([weights[k] for k in range(27)])
    classes = np.searchsorted(boundaries, rng.integers(sum(weights.values()), size=HORIZON), side="right")
    members = np.asarray([[i for i, label in enumerate(labels) if label == k] for k in range(27)])
    return members[classes, rng.integers(8, size=HORIZON)]


def streams(labels, weights):
    manifest = read_json(LIVE / "input_manifest.json")
    require((manifest["seed_master"], manifest["host_trials"], manifest["horizon"]) ==
            (SEED_MASTER, TRIALS, HORIZON), "stream parameters")
    out = {}
    for h in HOSTS:
        commit = manifest["hosts"][str(h)]
        blobs = []
        for trial in range(TRIALS):
            s = stream_for(h, trial, labels, weights).astype(np.uint8)
            require(digest(s.tobytes()) == commit["trial_sha256"][trial], "per-trial stream SHA-256")
            blobs.append(s.tobytes())
            out[h, trial] = s.astype(int)
        require(digest(b"".join(blobs)) == commit["streams_sha256"], "host stream bundle SHA-256")
    return out


class Run:
    def __init__(self, host, trial, ms, draws, endpoint_rows, bank, stream, counter):
        tables, labels, refs, weights = bank
        self.host, self.trial, self.ms = host, trial, ms
        ends = {int(e["limit_ns"]): e for e in endpoint_rows}
        self.index_ns = int(ends[750_000_000]["index_ns"])
        require(int(ends[1_500_000_000]["index_ns"]) == self.index_ns > 0, "index charge")
        n = len(draws)
        self.row = np.zeros(n, int)
        self.elapsed = np.zeros(n, np.int64)
        self.work = np.zeros(n, np.int64)
        self.action = []
        self.y = np.zeros(n, int)
        self.cls = np.zeros(n, int)
        self.missing_after = np.zeros(n, np.int64)
        self.class0_after = np.zeros(n, bool)
        self.prior_d = np.zeros(n, int)
        self.distinct_after = np.zeros(n, int)
        seen, linked, classes, timeouts = set(), set(), set(), set()
        missing = sum(weights.values())
        gate = Gate()
        self.crossing = 0
        previous = 0
        for k, r in enumerate(draws):
            t = k + 1
            require(int(r["host"]) == host and int(r["trial"]) == trial and int(r["ms"]) == ms
                    and int(r["t"]) == t, "draw key")
            require(self.crossing == 0 and t <= HORIZON, "draw after terminal event")
            i = int(r["row"])
            require(i == stream[k], "row differs from the precommitted stream")
            e, w = int(r["elapsed_ns"]), int(r["work_ns"])
            require(e > previous and 0 <= w <= e - previous, "cumulative CPU")
            previous = e
            action = r["action"]
            raw, cls = tables[i], labels[i]
            require((action == "R") == (raw in seen), "repeat flag equals byte identity")
            self.prior_d[k] = len(timeouts)
            if action == "R":
                require(w == 0 and int(r["attempts"]) == 0 and int(r["ref"]) == -1, "repeat used solver")
                y = 0
            elif action == "W":
                ref = int(r["ref"])
                require(0 <= ref < 24 and REFERENCE_CLASSES[ref] == cls and w <= ms * 1_000_000, "timely true W")
                check_witness(raw, refs[ref], r["A"], r["B"], r["C"], int(r["c0"]))
                counter["W_witnesses_checked"] += 1
                y = int(ref not in linked)
                linked.add(ref)
            else:
                require(action in ("N", "D", "U") and int(r["ref"]) == -1, "unlinked first visit")
                if action == "N":
                    require(cls not in REFERENCE_CLASSES and w <= ms * 1_000_000, "timely true N")
                if action == "D":
                    require(cls in REFERENCE_CLASSES and w > ms * 1_000_000 and int(r["attempts"]) > 0,
                            "genuine timed-out DFS")
                    timeouts.add(i)
                y = 1
            seen.add(raw)
            if cls not in classes:
                require(y == 1, "a true first class visit scored zero")
                classes.add(cls)
                missing -= weights[cls]
            active, hit = gate.step(t, y)
            require([int(r[c]) for c in ("y", "active", "active_n", "active_y")] ==
                    [y, int(active), gate.n, gate.ones], "recorded score or gate")
            self.row[k], self.elapsed[k], self.work[k], self.y[k], self.cls[k] = i, e, w, y, cls
            self.action.append(action)
            self.missing_after[k] = missing
            self.class0_after[k] = 0 in classes
            self.distinct_after[k] = len(seen)
            counter["draws"] += 1
            counter["action_" + action] += 1
            if hit:
                self.crossing = t
        require(gate.float_disagreements == 0, "float and exact crossing tests disagree")
        self.length = n
        self.complete = bool(self.crossing) or n == HORIZON
        require(self.complete, "trajectory truncated by the 1.50 s cap")
        self.action = np.array(self.action)
        if self.crossing:
            k = self.crossing - 1
            self.cross_ns = int(self.elapsed[k])
            self.correct = int(100 * self.missing_after[k] <= sum(weights.values()))
            self.rare = int(self.correct and not self.class0_after[k])
            self.joint = int(self.rare and self.prior_d[k] > 0)
        else:
            self.cross_ns, self.correct, self.rare, self.joint = None, 0, 0, 0
        self.false = int(bool(self.crossing) and not self.correct)

    def endpoint(self, budget):
        admitted = int(np.searchsorted(self.elapsed, budget, side="right"))
        if self.crossing and admitted >= self.crossing:
            k = self.crossing - 1
            return dict(reason="crossing", draws=self.crossing, charged_ns=int(self.elapsed[k]),
                        actual_ns=int(self.elapsed[k]))
        if not self.crossing and admitted >= HORIZON:
            return dict(reason="horizon", draws=HORIZON, charged_ns=int(self.elapsed[-1]),
                        actual_ns=int(self.elapsed[-1]))
        return dict(reason="cpu", draws=admitted, charged_ns=int(budget),
                    actual_ns=int(self.elapsed[admitted]))

    def outcome(self, budget):
        e = self.endpoint(budget)
        k = e["draws"] - 1
        declared = e["reason"] == "crossing"
        e.update(correct=self.correct if declared else 0, false=self.false if declared else 0,
                 rare=self.rare if declared else 0, joint=self.joint if declared else 0,
                 missing_rows=int(self.missing_after[k]) if k >= 0 else 194770,
                 rare_unseen=int(not self.class0_after[k]) if k >= 0 else 1,
                 earlier_D=int(self.prior_d[k]) if declared else None)
        return e


def load_runs(bank, counter):
    tables, labels, refs, weights = bank
    regenerated = streams(labels, weights)
    runs = {}
    for h in HOSTS:
        ends = defaultdict(list)
        for e in rows(LIVE / f"server{h}_endpoints.csv"):
            ends[int(e["trial"]), int(e["ms"])].append(e)
        order = []
        for (trial, ms), group in groupby(rows(LIVE / f"server{h}_draws.csv.gz"),
                                          key=lambda r: (int(r["trial"]), int(r["ms"]))):
            order.append((trial, ms))
            runs[h, trial, ms] = Run(h, trial, ms, list(group), ends[trial, ms], bank,
                                     regenerated[h, trial], counter)
        require(order == [(t, 8 if (h + t + j) % 2 else 32) for t in range(TRIALS) for j in range(2)],
                "alternating policy order")
    require(len(runs) == 128, "128 runs")
    return runs, regenerated


def replay_profile(sequence, status_of, gate_limit=HORIZON):
    seen, linked = set(), set()
    gate = Gate()
    for t, i in enumerate(sequence[:gate_limit], 1):
        i = int(i)
        if i in seen:
            y = 0
        else:
            status, ref = status_of(i)
            if status == "W":
                y = int(ref not in linked)
                linked.add(ref)
            else:
                y = 1
            seen.add(i)
        _, hit = gate.step(t, y)
        if hit:
            return t, gate
    return 0, gate
