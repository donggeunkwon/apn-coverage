import argparse
import csv
import gzip
import hashlib
import io
import json
import struct
import tarfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parents[1] / "data/qam"
RAW = HERE.parents[1] / "4.1-remaining-mass/campaigns"
CAPS = (20616704, 61850112, 123700224)
METHODS = {"screen_quiet": "Resolve", "deferred_mod256_quiet": "Defer"}
HOSTS = ("server1", "server2")
N, K, MAX_DRAWS = 194770, 27, 3744
ALL = (1 << K) - 1
RECORD = struct.Struct("<QIBBBB")
CASES = ("closure", "statistical", "simultaneous", "cpu_cap", "draw_cap")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_rows(data):
    return [{k: v if k in ("method", "reason") else int(v) for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(data.decode("ascii")))]


def write_csv(path, rows):
    with path.open("wb") as raw:
        stream = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(stream, encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def e_value(old, potential):
    return sum(((1 - a) / .99) ** old * (a / .01) ** potential
               for a in (0., .0025, .005)) / 3


def first_reason(close, stat, completed):
    c, s = (t if t and t <= completed else None for t in (close, stat))
    if c is not None and (s is None or c < s):
        return c, "closure"
    if s is not None and (c is None or s < c):
        return s, "statistical"
    if c is not None:
        return c, "simultaneous"
    return completed, "draw_cap" if completed == MAX_DRAWS else "cpu_cap"


def mass_band(missing):
    return "zero" if not missing else ("positive_le_1pct" if 100 * missing <= N else "gt_1pct")


def replay(records, setup, labels, counts, weak_keys, audit):
    times = [r[0] for r in records]
    completed = {cap: bisect_right(times, cap) for cap in CAPS}
    needed = set(completed.values()) | {0}
    method = METHODS[setup["method"]]
    since = {"last_y": 0, "last_pending": -1000, "last_certified_y": -1000}
    pending = strong = active = active_y = active_pending = 0
    blocked = blocked_y = blocked_pending_only = blocked_mixed = 0
    seen = certified = close = statistical = ungated = no_gate_y = 0
    sm = vm = N
    checks = []
    time = setup["setup_ns"]
    buckets = {k: sum(1 << i for i, v in enumerate(weak_keys) if v == k) for k in set(weak_keys)}

    def snapshot():
        return dict(true_missing_rows=sm, certified_missing_rows=vm,
                    true_missing_mask=ALL ^ seen, certified_missing_mask=ALL ^ certified,
                    pending=pending, full_calls=strong, enabled=active, enabled_y=active_y,
                    enabled_pending=active_pending, gate_blocked=blocked, gate_blocked_y=blocked_y,
                    blocked_pending_only=blocked_pending_only, blocked_mixed=blocked_mixed)

    states = {0: snapshot()}
    for t, (ns, row, y, action, cert, gate) in enumerate(records, 1):
        require(time <= ns <= CAPS[-1] and row < N, "record order or row range")
        time = ns
        cls = labels[row]
        bit, bucket = 1 << cls, buckets[weak_keys[cls]]
        true_new = not (seen & bit)
        if true_new:
            seen |= bit
            sm -= counts[cls]
        if bucket.bit_count() == 1:
            expected = 1
        elif not bucket & ~certified:
            expected = 2
        elif method == "Defer" and t > 32 and row % 256 == 0:
            expected = 3
        else:
            expected = 0
        require(action == expected, "screen/deferral mismatch")
        if action in (0, 1):
            new_cert = not (certified & bit)
            require(cert == cls and y == new_cert, "exact/singleton response")
            if new_cert:
                certified |= bit
                vm -= counts[cls]
        else:
            require(cert == 255 and y == (action == 3), "anonymous response")
        require(y >= true_new and not (certified & ~seen), "oracle dominance")
        require(gate == (t > 32 and t - 1 - since["last_y"] >= 64), "gate reconstruction")
        strong += (action == 0)
        pending += (action == 3)
        if gate:
            active += 1
            active_y += y
            active_pending += (action == 3)
        elif t > 32:
            blocked += 1
            blocked_y += y
            if t - since["last_pending"] <= 64:
                if t - since["last_certified_y"] <= 64:
                    blocked_mixed += 1
                else:
                    blocked_pending_only += 1
        if y:
            since["last_y"] = t
            since["last_pending" if action == 3 else "last_certified_y"] = t
            no_gate_y += t > 32
        if action == 3:
            audit["raw_pending"] += 1
            audit["raw_pending_true_new"] += int(true_new)
        if not close and certified == ALL:
            close = t
            needed.add(t)
        if t > 32 and t % 16 == 0:
            value = e_value(active - active_y, active_y)
            checks.append((t, ns, value))
            if not statistical and value >= 200:
                statistical = t
                needed.add(t)
            if not ungated and e_value(t - 32 - no_gate_y, no_gate_y) >= 200:
                ungated = t
                needed.add(t)
        if t in needed:
            states[t] = snapshot()
    require((close, statistical) == (setup["first_all_classes"], setup["first_stat"]), "first crossings")
    require(len(records) <= MAX_DRAWS and time <= setup["last_attempt_ns"], "attempt clock")
    require(statistical == len(records) if statistical else
            len(records) == MAX_DRAWS or setup["last_attempt_ns"] >= CAPS[-1], "raw censoring")
    return times, completed, states, close, statistical, ungated, checks


def score(host, setup, records, bank, original, scored_prior, audit, errors):
    times, completed, states, close, statistical, ungated, checks = replay(records, setup, *bank, audit)
    out = []
    for cap in CAPS:
        done = completed[cap]
        for allow in (0, 1):
            e = original[(cap, allow)]
            used, reason = first_reason(close if allow else None, statistical, done)
            declared = reason in CASES[:3]
            old_reason = {"simultaneous": "all_classes", "closure": "all_classes",
                          "statistical": "e_value"}.get(reason, reason)
            cpu = cap if reason == "cpu_cap" else times[used - 1]
            state = states[used]
            sm, vm = state["true_missing_rows"], state["certified_missing_rows"]
            truth = "correct" if declared and 100 * sm <= N else ("false" if declared else "undecided")
            joint = int(truth == "correct" and sm > 0 and state["pending"] > 0)
            require((e["draws"], e["reason"], e["declared"], e["cpu_ns"], e["unresolved"], e["full_calls"])
                    == (used, old_reason, int(declared), cpu, state["pending"], state["full_calls"]), "raw endpoint")
            key = host, setup["trial"], setup["method"], cap, allow
            reference = scored_prior[key]
            expected = {"seed": setup["seed"], "declared": int(declared), "false": int(truth == "false"),
                        "correct_unseen": int(truth == "correct" and sm > 0),
                        "correct_unresolved": int(truth == "correct" and state["pending"] > 0),
                        "correct_unresolved_unseen": joint, "draws": used, "cpu_ns": cpu,
                        "unresolved": state["pending"], "strong_calls": state["full_calls"],
                        "unseen_rows": sm, "unseen_classes": state["true_missing_mask"].bit_count()}
            require(reference["reason"] == old_reason and all(int(reference[k]) == v for k, v in expected.items()),
                    "original offline score")
            if not allow:
                continue
            off_t, off_reason = first_reason(close, ungated, done)
            off_declared = off_reason in CASES[:3]
            if not off_declared and statistical and times[-1] < cap:
                off_reason = "censored" if len(records) < MAX_DRAWS else "draw_cap"
            off_state = states[off_t]
            off_truth = ("correct" if 100 * off_state["true_missing_rows"] <= N else "false") if off_declared else (
                        "unknown" if off_reason == "censored" else "undecided")
            row = dict(host=host, trial=setup["trial"], seed=setup["seed"], policy=METHODS[setup["method"]],
                       cap_ns=cap, reason=reason, result=truth, draws=used, cpu_ns=cpu, **state,
                       true_band=mass_band(sm), certified_band=mass_band(vm), joint=joint,
                       gate_off_reason=off_reason, gate_off_result=off_truth, gate_off_draws_observed=off_t,
                       gate_off_true_missing_rows_at_prefix=off_state["true_missing_rows"],
                       gate_off_confirmed_first_draw=close if close and close <= done else "",
                       gate_on_stat_first_draw=statistical if statistical and statistical <= done else "",
                       gate_off_stat_first_draw=ungated if ungated and ungated <= done else "")
            out.append(row)
            if truth == "false":
                ids = [i for i in range(K) if state["true_missing_mask"] & (1 << i)]
                errors.append(dict(host=host, trial=setup["trial"], seed=setup["seed"], policy=row["policy"],
                                   cap_ns=cap, draws=used, cpu_ns=cpu, unseen_ids=ids,
                                   unseen_counts=[bank[1][i] for i in ids], preceding=checks[-2], crossing=checks[-1]))
    return out


def read_host(host, bank, prior_scores, audit, errors, source_hashes):
    path = RAW / (host + ".tar.gz")
    with tarfile.open(path, "r|gz") as archive:
        files = {}
        for member in archive:
            if member.isfile():
                name = Path(member.name).name
                require(name not in files, "duplicate member")
                files[name] = archive.extractfile(member).read()
                source_hashes[member.name] = hashlib.sha256(files[name]).hexdigest()
    require(set(files) == {"setup.csv", "traces.bin", "endpoints.csv"}, "unexpected archive contents")
    raw = memoryview(files["traces.bin"])
    setups = read_rows(files["setup.csv"])
    observed = defaultdict(dict)
    for e in read_rows(files["endpoints.csv"]):
        cell = observed[e["trial"], e["method"]]
        key = e["cap_ns"], e["closure_allowed"]
        require(key not in cell, "duplicate endpoint")
        cell[key] = e
    arms = tuple(METHODS)
    order = [(i, arms[(i+j) % 2]) for i in range(768) for j in range(2)]
    require([(s["trial"], s["method"]) for s in setups] == order and set(observed) == set(order), "arm design")
    result, offset = [], 0
    for j, setup in enumerate(setups):
        require(setup["offset_records"] == offset, "trace offsets")
        end = offset + setup["records"]
        records = list(RECORD.iter_unpack(raw[offset * RECORD.size:end * RECORD.size]))
        require(len(records) == setup["records"], "truncated trace")
        key = setup["trial"], setup["method"]
        require(set(observed[key]) == {(c, a) for c in CAPS for a in (0, 1)}, "setup endpoint matrix")
        result.extend(score(host, setup, records, bank, observed[key], prior_scores, audit, errors))
        ids = [r[1] for r in records]
        if j % 2:
            n = min(len(prev_ids), len(ids))
            require(prev_ids[:n] == ids[:n] and prev_seed == setup["seed"], "unpaired candidates")
            audit["paired_prefix_records"] += n
        else:
            prev_ids, prev_seed = ids, setup["seed"]
        offset = end
    require(offset * RECORD.size == len(raw), "unaccounted bytes")
    audit["records"] = offset
    return result


def group(rows, fields):
    cells = defaultdict(list)
    for row in rows:
        for host in (row["host"], "both"):
            cells[(host, *(row[k] for k in fields))].append(row)
    return [(dict(zip(("host", *fields), k)), v) for k, v in sorted(cells.items())]


def aggregates(rows):
    totals, masses, gates, contrasts = [], [], [], []
    for key, cell in group(rows, ("cap_ns", "policy")):
        reasons = Counter(r["reason"] for r in cell)
        results = Counter(r["result"] for r in cell)
        totals.append(dict(**key, campaigns=len(cell), **{k: reasons[k] for k in CASES},
                           correct=results["correct"], false=results["false"], no_decision=results["undecided"],
                           correct_true_unseen=sum(r["result"] == "correct" and r["true_missing_rows"] > 0 for r in cell),
                           joint=sum(r["joint"] for r in cell), mean_cpu_ms=sum(r["cpu_ns"] for r in cell)/len(cell)/1e6))
        flips = Counter((r["reason"], r["result"], r["gate_off_reason"], r["gate_off_result"]) for r in cell)
        for (on, truth, off, off_truth), count in sorted(flips.items()):
            contrasts.append(dict(**key, gate_on=on, on_result=truth, gate_off=off, off_result=off_truth, campaigns=count))
    for key, cell in group(rows, ("cap_ns", "policy", "reason", "result", "true_missing_rows", "certified_missing_rows")):
        masses.append(dict(**key, true_band=cell[0]["true_band"], certified_band=cell[0]["certified_band"],
                           campaigns=len(cell), any_pending=sum(r["pending"] > 0 for r in cell), joint=sum(r["joint"] for r in cell)))
    for key, cell in group(rows, ("cap_ns", "policy", "result", "reason")):
        keys = ("draws", "pending", "enabled", "enabled_y", "enabled_pending", "gate_blocked",
                "gate_blocked_y", "blocked_pending_only", "blocked_mixed")
        gates.append(dict(**key, campaigns=len(cell), campaigns_with_pending=sum(r["pending"] > 0 for r in cell),
                          **{k: sum(r[k] for r in cell) for k in keys}))
    return totals, masses, gates, contrasts


def policy_pairs(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = row["host"], row["cap_ns"], row["trial"]
        pairs[key][row["policy"]] = row["reason"], row["result"]
    counts = Counter()
    for (host, cap, _), policies in pairs.items():
        for stratum in (host, "both"):
            counts[stratum, cap, *policies["Resolve"], *policies["Defer"]] += 1
    fields = ("host", "cap_ns", "resolve_reason", "resolve_result", "defer_reason", "defer_result")
    return [dict(zip(fields, key), pairs=n) for key, n in sorted(counts.items())]


def original_table_check(totals):
    expected = {
        (CAPS[0], "Resolve"): (56, 0, 1480, 0, "20.440"), (CAPS[0], "Defer"): (56, 0, 1480, 0, "20.439"),
        (CAPS[1], "Resolve"): (466, 0, 1070, 0, "57.819"), (CAPS[1], "Defer"): (241, 0, 1295, 11, "58.061"),
        (CAPS[2], "Resolve"): (1532, 1, 3, 0, "72.767"), (CAPS[2], "Defer"): (599, 0, 937, 167, "103.179")}
    for row in totals:
        if row["host"] == "both":
            actual = tuple(row[k] for k in ("correct", "false", "no_decision", "joint")) + (f'{row["mean_cpu_ms"]:.3f}',)
            require(actual == expected[row["cap_ns"], row["policy"]], "published table mismatch")
        if row["cap_ns"] == CAPS[-1] and row["policy"] == "Defer":
            require(row["joint"] == {"both": 167, "server1": 73, "server2": 94}[row["host"]], "Joint")
            if row["host"] == "both":
                require(row["correct_true_unseen"] == 219, "correct with truly unseen classes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=ROOT / "data/qam/rare")
    args = parser.parse_args()
    manifest = json.loads((PRIOR / "rare-manifest.json").read_text(encoding="utf8"))
    known = json.loads((RAW / "verification.json").read_text(encoding="utf8"))
    hashes = {p: sha(args.bank / p) for p in manifest["sha256"]}
    require(hashes == manifest["sha256"] == known["sha256_population"], "bank hashes")
    labels = (args.bank / "oracle.u8").read_bytes()
    counts = Counter(labels)
    require(len(labels) == N and counts == {int(i): n for i, n in manifest["counts"].items()}, "population weights")
    buckets_file = PRIOR / "weak-buckets.json"
    weak = json.loads(buckets_file.read_text(encoding="utf8"))
    require(weak["reference_sha256"] == hashes["refs.bin"], "reference correspondence")
    bank = (labels, counts, weak["image_cardinality_by_class_id"])
    with gzip.open(RAW / "campaign_scores.csv.gz", "rt", encoding="ascii", newline="") as src:
        scores = {(r["host"], int(r["trial"]), r["method"], int(r["cap_ns"]), int(r["closure_allowed"])): r
                  for r in csv.DictReader(src)}
    require(len(scores) == 18432, "previous score matrix")
    rows, errors = [], []
    provenance = {"population": hashes, "archived_members": {}, "archives": {}, "checks": {}}
    for host in HOSTS:
        archive = RAW / (host + ".tar.gz")
        provenance["archives"][host] = sha(archive)
        require(provenance["archives"][host] == known["archives"][host], "archive hash")
        audit = Counter()
        members = {}
        rows.extend(read_host(host, bank, scores, audit, errors, members))
        provenance["archived_members"][host] = members
        provenance["checks"][host] = dict(audit)
        for field, prior_field in (("records", "records"), ("raw_pending", "unresolved_records"),
                                   ("raw_pending_true_new", "unresolved_true_discoveries"),
                                   ("paired_prefix_records", "paired_prefix_draws")):
            require(audit[field] == known["trace_checks"][host][prior_field], "raw diagnostic mismatch")
    require(len(rows) == 9216 and len({r["seed"] for r in rows}) == 1536, "campaign design")
    require(len(errors) == 1 and errors[0]["host"] == "server2" and errors[0]["policy"] == "Resolve"
            and errors[0]["draws"] == 816 and sorted(errors[0]["unseen_counts"]) == [34, 2064]
            and errors[0]["preceding"][2] < 200 <= errors[0]["crossing"][2], "false crossing reproduction")
    totals, masses, gates, contrasts = aggregates(rows)
    original_table_check(totals)
    provenance["output_sha256"] = {}
    for name, output in (("campaigns.csv.gz", rows), ("stop_counts.csv", totals), ("mass_counts.csv", masses),
                         ("gate_counts.csv", gates), ("gate_off_transitions.csv", contrasts),
                         ("policy_pairs.csv", policy_pairs(rows))):
        write_csv(HERE / name, output)
        provenance["output_sha256"][name] = sha(HERE / name)
    provenance.update(raw_endpoint_rows_checked=len(scores), closure_enabled_rows=len(rows),
                      false_events=errors)
    inputs = [Path(__file__).resolve(), buckets_file, PRIOR / "rare-manifest.json", RAW / "campaign_scores.csv.gz"]
    provenance["source_sha256"] = {f.relative_to(ROOT).as_posix(): sha(f) for f in inputs}
    (HERE / "verification.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")
    print("Verified 18,432 original endpoints and all six Table 2 rows.")


if __name__ == "__main__":
    main()
