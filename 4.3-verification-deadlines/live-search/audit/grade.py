import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import beta, binomtest

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
Q09 = RUN.parents[1]
ROOT = Q09
CENSUS = RUN.parent / "candidate-census"
RARE = Q09 / "data/qam/rare-manifest.json"
sys.path.insert(0, str(Q09 / "4.3-verification-deadlines/verifier"))
from score import integer_odds

HOSTS = (1, 2)
POLICIES = (8, 32)
BUDGETS = (750_000_000, 1_500_000_000)
HORIZON = 2048
TRIALS = 32
REFERENCE_CLASSES = tuple(i for i in range(27) if i not in (0, 9, 18))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(name, records):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def bank():
    census = read_json(CENSUS / "census.json")
    source = ROOT / "data/qam/bank"
    data = {name: (source / name).read_bytes() for name in census["bank_hashes"]}
    require(all(digest(raw) == census["bank_hashes"][name] for name, raw in data.items()), "source archive")
    candidate_path = CENSUS / "candidates.csv"
    require(digest(candidate_path.read_bytes()) == census["digests"][candidate_path.name], "candidate key")
    chosen = sorted((r for r in rows(candidate_path) if r["cap"] == "262144"),
                    key=lambda r: int(r["blind_index"]))
    require([int(r["blind_index"]) for r in chosen] == list(range(216)), "candidate order")

    def raw_table(file, i):
        return data[file][256 * i:256 * (i + 1)]

    tables, labels = [], []
    for r in chosen:
        i = int(r["archive_row"])
        raw = raw_table("blind-lut.bin", i)
        label = data["oracle.u8"][i]
        require(digest(raw) == r["sha256"] and label == int(r["class_id"]), "candidate identity/label")
        tables.append(raw)
        labels.append(label)
    refs = [raw_table("refs.bin", k) for k in REFERENCE_CLASSES]
    require(len(set(tables + refs)) == 240 and all(len(t) == 256 for t in tables + refs), "raw uniqueness")
    require(Counter(labels) == {k: 8 for k in range(27)}, "eight candidates per class")
    hashes = census["blind_input_hashes"]
    require(digest(b"".join(tables)) == hashes["candidates.bin"], "blinded bank")
    require(digest(b"".join(refs)) == hashes["references.bin"], "reference bank")

    spectrum = [integer_odds(t) for t in refs]
    masks = [sum(1 << j for j, target in enumerate(spectrum) if target == key)
             for key in map(integer_odds, tables)]
    weights = Counter(data["oracle.u8"])
    require(sum(weights.values()) == 196863 and weights[0] == 2127, "full archive weights")
    weights[0] = 34
    rare = read_json(RARE)
    require(dict(weights) == {int(k): v for k, v in rare["counts"].items()}
            and sum(weights.values()) == 194770 and min(weights.values()) > 0, "rare presentation law")
    return tables, labels, refs, masks, weights


def stream_for(host, trial, labels, weights):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026121257, host, trial])))
    boundaries = np.cumsum([weights[k] for k in range(27)])
    classes = np.searchsorted(boundaries, rng.integers(sum(weights.values()), size=HORIZON), side="right")
    indices = np.asarray([[i for i, label in enumerate(labels) if label == k] for k in range(27)])
    return indices[classes, rng.integers(8, size=HORIZON)]


@lru_cache(maxsize=None)
def verify_witness(raw, target, a, b, c, c0):
    def linear(column_hex):
        columns = bytes.fromhex(column_hex)
        require(len(columns) == 8, "linear map columns")
        result = [0]
        for value in columns:
            result += [v ^ value for v in result]
        return result

    aa, bb, cc = map(linear, (a, b, c))
    require(len(set(aa)) == len(set(bb)) == 256 and 0 <= c0 <= 255, "invalid EA maps")
    require(all(target[aa[x]] == (bb[raw[x]] ^ cc[x] ^ c0) for x in range(256)), "invalid W witness")


@lru_cache(maxsize=None)
def passes(n, positives):
    zeros = n - positives
    numerator = ((400**n if positives == 0 else 0) + 399**zeros * 99**positives
                 + 398**zeros * 198**positives)
    return numerator >= 600 * 396**n


def cp(k, n, alpha=.05):
    return (float(beta.ppf(alpha / 2, k, n - k + 1)) if k else 0.,
            float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.)


def paired_contrast(pairs, outcome):
    strata = defaultdict(list)
    for a, b in pairs:
        strata[a["host"]].append(b[outcome] - a[outcome])
    bounds, all_deltas = [], []
    for deltas in strata.values():
        n = len(deltas)
        pos, neg = deltas.count(1), deltas.count(-1)
        individual_alpha = .05 / (2 * len(strata))
        pos_lo, pos_hi = cp(pos, n, individual_alpha)
        neg_lo, neg_hi = cp(neg, n, individual_alpha)
        bounds.append((pos_lo - neg_hi, pos_hi - neg_lo))
        all_deltas.extend(deltas)
    pos, neg = all_deltas.count(1), all_deltas.count(-1)
    return dict(pairs=len(all_deltas), only_32ms=pos, only_8ms=neg,
                both=sum(a[outcome] and b[outcome] for a, b in pairs),
                neither=sum(not (a[outcome] or b[outcome]) for a, b in pairs),
                diff_pp=100 * mean(map(mean, strata.values())),
                lower95_pp=100 * mean(lo for lo, _ in bounds),
                upper95_pp=100 * mean(hi for _, hi in bounds),
                exact_sign_p=binomtest(pos, pos + neg).pvalue if pos + neg else 1.)


def deep_oracle(tables, labels, refs, masks):
    proof_path = CENSUS / "proofs.csv"
    require(digest(proof_path.read_bytes()) == read_json(CENSUS / "census.json")["digests"][proof_path.name],
            "deep proof ledger")
    ledger = {}
    for r in rows(proof_path):
        if r["cap"] != "262144":
            continue
        i, ref = int(r["blind_index"]), int(r["ref_index"])
        require(i not in ledger and int(r["shortlist_mask"]) == masks[i], "deep shortlist")
        if labels[i] in REFERENCE_CLASSES:
            require(r["status"] == "W" and REFERENCE_CLASSES[ref] == labels[i] and masks[i] & (1 << ref),
                    "deep positive/known class")
            verify_witness(tables[i], refs[ref], *(r[c] for c in "ABC"), int(r["c0"]))
        else:
            require(r["status"] == "N" and ref == -1 and masks[i] == 0, "deep exclusion")
        ledger[i] = int(r["attempts"])
    require(set(ledger) == set(range(216)), "deep oracle coverage")
    return ledger


def audit_path(records, supplied, sequence, inputs, deep, stats):
    tables, labels, refs, masks, weights = inputs
    key = {k: int(supplied[BUDGETS[0]][k]) for k in ("host", "trial", "ms")}
    index = int(supplied[BUDGETS[0]]["index_ns"])
    require(index > 0 and int(supplied[BUDGETS[1]]["index_ns"]) == index, ("reference index charge", key))
    elapsed = index
    seen, linked, seen_classes = set(), set(), set()
    actions = Counter()
    raw_counts = Counter()
    past = deque(maxlen=64)
    distinct_timeout = {}
    previous_timeout_n = active_n = active_y = total_y = 0
    class0_first = None
    missing = sum(weights.values())
    actual_endpoints = {}
    next_cap = iter(BUDGETS)
    limit = next(next_cap)

    def finish(reason, t, charged, actual):
        submitted = supplied[limit]
        require(submitted["reason"] == reason and int(submitted["draws"]) == t
                and int(submitted["charged_ns"]) == charged and int(submitted["actual_ns"]) == actual,
                ("reconstructed endpoint disagrees", key, limit, reason, t, charged, actual))
        declared = reason == "crossing"
        correct = int(declared and 100 * missing <= sum(weights.values()))
        prior = next((detail for draw, detail in distinct_timeout.values() if draw < t), {})
        singleton = next((detail for raw, (draw, detail) in distinct_timeout.items()
                          if draw < t and raw_counts[raw] == 1), {})
        actual_endpoints[limit] = dict(**key, limit_ns=limit, reason=reason, draws=t, charged_ns=charged,
                                      actual_ns=actual, overrun_ns=max(0, actual - limit), index_ns=index,
                                      correct=correct, false=int(declared) - correct, abstain=int(not declared),
                                      missing_rows=missing, missing_classes=27 - len(seen_classes),
                                      rare_unseen=int(class0_first is None), earlier_D=previous_timeout_n,
                                      joint=int(correct and class0_first is None and previous_timeout_n > 0),
                                      joint_singleton=int(correct and class0_first is None and bool(singleton)),
                                      singleton_D_row=singleton.get("row", ""), singleton_D_draw=singleton.get("draw", ""),
                                      active_n=active_n, active_y=active_y, total_y=total_y,
                                      distinct_raw=len(seen),
                                      **{k: actions[k] for k in ("R", "W", "N", "D", "U")},
                                      **{"prior_" + k: prior.get(k, "") for k in
                                         ("draw", "row", "sha256", "class", "attempts", "mask", "work_ns")},
                                      first_class0=class0_first or "",
                                      unseen_ids=" ".join(str(k) for k in range(27) if k not in seen_classes))
        require(bool(prior) == bool(previous_timeout_n), "strictly earlier D witness")

    for t, r in enumerate(records, 1):
        detail = (key, t)
        require(limit is not None and t <= HORIZON, ("draw after terminal event", detail))
        require(all(int(r[k]) == v for k, v in key.items()) and int(r["t"]) == t, ("draw key", detail))
        i = int(r["row"])
        require(i == sequence[t - 1], ("precommitted matched stream", detail))
        work, now = int(r["work_ns"]), int(r["elapsed_ns"])
        require(now > elapsed and 0 <= work <= now - elapsed, ("cumulative CPU", detail))
        while limit is not None and now > limit:
            finish("cpu", t - 1, limit, now)
            limit = next(next_cap, None)

        raw, cls, action = tables[i], labels[i], r["action"]
        attempts, mask, ref = (int(r[k]) for k in ("attempts", "mask", "ref"))
        require((action == "R") == (raw in seen), ("raw duplicate identity", detail))
        if action == "R":
            require((work, attempts, mask, ref) == (0, 0, 0, -1), ("repeat consumed solver evidence", detail))
            y = 0
        else:
            require(work > 0 and mask == masks[i] and 0 <= attempts <= deep[i],
                    ("first-visit proof parameters", detail))
            inside = cls in REFERENCE_CLASSES
            if action == "W":
                require(work <= key["ms"] * 1_000_000 and 0 <= ref < len(refs) and mask & (1 << ref)
                        and REFERENCE_CLASSES[ref] == cls and attempts == deep[i] > 0,
                        ("timely W", detail))
                verify_witness(raw, refs[ref], *(r[k] for k in "ABC"), int(r["c0"]))
                y = int(ref not in linked)
                linked.add(ref)
            else:
                require(ref == -1 and action in ("N", "D", "U"), ("unlinked first visit", detail))
                if action == "N":
                    require(work <= key["ms"] * 1_000_000 and (mask, attempts) == (0, 0) and not inside,
                            ("timely N", detail))
                if action == "D":
                    require(work > key["ms"] * 1_000_000 and mask > 0 and attempts > 0
                            and attempts % 64 == 0 and inside,
                            ("genuine timed-out DFS", detail))
                if action == "U":
                    require(work > key["ms"] * 1_000_000 or attempts == 262144,
                            ("unexplained generic U", detail))
                y = 1
            seen.add(raw)
        if action != "W":
            require(all(not r[k] for k in ("A", "B", "C", "c0")), ("unexpected mapping", detail))

        previous_timeout_n = len(distinct_timeout)
        if action == "D":
            distinct_timeout[raw] = (t, dict(draw=t, row=i, sha256=digest(raw), **{"class": cls},
                                             attempts=attempts, mask=mask, work_ns=work))
        active = t > 32 and len(past) == 64 and sum(past) == 0
        active_n += int(active)
        active_y += active * y
        total_y += y
        require([int(r[k]) for k in ("y", "active", "active_y", "active_n")] == [y, active, active_y, active_n],
                ("immutable raw/gated scores", detail))
        fresh = cls not in seen_classes
        require(y >= int(fresh), ("score failed to cover true discovery", detail))
        if fresh:
            seen_classes.add(cls)
            missing -= weights[cls]
            if cls == 0:
                class0_first = t
        past.append(y)
        raw_counts[raw] += 1
        actions[action] += 1
        stats["logged_draws"] += 1
        stats["logged_" + action] += 1
        elapsed = now

        crossing = t > 32 and t % 16 == 0 and passes(active_n, active_y)
        if crossing or t == HORIZON:
            while limit is not None:
                finish("crossing" if crossing else "horizon", t, now, now)
                limit = next(next_cap, None)
    require(limit is None, ("truncated CPU ledger", key))
    return list(actual_endpoints.values())


def summarize(endpoints):
    summary, contrasts = [], []
    for site in (*HOSTS, "both"):
        sites = HOSTS if site == "both" else (site,)
        for limit in BUDGETS:
            correct_pairs = [(endpoints[h, trial, 8, limit], endpoints[h, trial, 32, limit])
                             for h in sites for trial in range(TRIALS)]
            for outcome in ("correct", "joint", "joint_singleton", "false"):
                contrasts.append(dict(site=site, limit_ns=limit, outcome=outcome,
                                      **paired_contrast(correct_pairs, outcome)))
            for arm in POLICIES:
                group = [endpoints[h, trial, arm, limit] for h in sites for trial in range(TRIALS)]
                reasons = Counter(r["reason"] for r in group)
                counts = {key: sum(r[key] for r in group) for key in
                          ("correct", "false", "abstain", "joint", "joint_singleton")}
                limits = [cp(sum(r["joint"] for r in group if r["host"] == h), TRIALS, .05 / len(sites))
                          for h in sites]
                summary.append(dict(site=site, limit_ns=limit, candidate_ms=arm, n=len(group),
                                    **counts, joint_lower95=mean(x[0] for x in limits),
                                    joint_upper95=mean(x[1] for x in limits), **{k: reasons[k] for k in
                                    ("cpu", "crossing", "horizon")}, correct_with_prior_D=sum(
                                        r["correct"] and r["earlier_D"] > 0 for r in group),
                                    correct_with_rare_unseen=sum(r["correct"] * r["rare_unseen"] for r in group),
                                    mean_charged_ms=mean(r["charged_ns"] for r in group) / 1e6,
                                    mean_actual_ms=mean(r["actual_ns"] for r in group) / 1e6,
                                    max_overrun_ms=max(r["overrun_ns"] for r in group) / 1e6,
                                    mean_draws=mean(r["draws"] for r in group),
                                    **{"admitted_" + k: sum(r[k] for r in group) for k in ("D", "U", "N", "W", "R")}))
    return summary, contrasts


def main():
    manifest = read_json(RUN / "input_manifest.json")
    require((manifest["seed_master"], manifest["host_trials"], manifest["horizon"]) == (2026121257, 32, 2048),
            "stream parameters")
    inputs = bank()
    tables, labels, refs, _, weights = inputs
    deep = deep_oracle(*inputs[:4])
    common = manifest["common_sha256"]
    require(set(common) == {"candidates.bin", "references.bin", "odds.hpp", "polar_search.hpp",
                            "live.cpp", "host.sh", "PROTOCOL.md"}, "blinded payload contents")
    require(common["candidates.bin"] == digest(b"".join(tables)) and common["references.bin"] == digest(b"".join(refs)),
            "input hash")
    streams_seen, endpoints, stats, provenance = set(), {}, Counter(), {}
    for h in HOSTS:
        paths = {f: RUN / f"server{h}_{f}" for f in ("draws.csv.gz", "endpoints.csv", "metadata.txt")}
        metadata = paths["metadata.txt"].read_text(encoding="utf8").splitlines()
        require(metadata[0] == f"server{h}", "physical host identity")
        hashes = {name: value for value, name in (r.split() for r in metadata[4:])}
        logged_outputs = {f: digest(paths[f].read_bytes()) for f in ("draws.csv.gz", "endpoints.csv")}
        host_commit = manifest["hosts"][str(h)]
        require(hashes == {**common, "streams.bin": host_commit["streams_sha256"], **logged_outputs},
                "deployed sources, input and output log digests")
        provenance[str(h)] = dict(host=metadata[:4], sha256=hashes,
                                  metadata_sha256=digest(paths["metadata.txt"].read_bytes()))
        trial_streams = [stream_for(h, t, labels, weights) for t in range(TRIALS)]
        stream_bytes = [s.astype(np.uint8).tobytes() for s in trial_streams]
        ids = list(map(digest, stream_bytes))
        require(ids == host_commit["trial_sha256"] and digest(b"".join(stream_bytes)) == hashes["streams.bin"],
                "individual or bundle stream SHA-256")
        streams_seen.update(ids)
        by_run = defaultdict(dict)
        for r in rows(paths["endpoints.csv"]):
            host, trial, arm, limit = (int(r[k]) for k in ("host", "trial", "ms", "limit_ns"))
            require(host == h and 0 <= trial < TRIALS and arm in POLICIES and limit in BUDGETS
                    and limit not in by_run[trial, arm], "duplicate/unexpected endpoint")
            by_run[trial, arm][limit] = r
        expected_order = [(t, 8 if (h + t + j) % 2 else 32) for t in range(TRIALS) for j in range(2)]
        require(set(by_run) == set(expected_order) and all(set(v) == set(BUDGETS) for v in by_run.values()),
                "full crossed design")
        observed_order = []
        for (trial, arm), draws in groupby(rows(paths["draws.csv.gz"]), lambda r: (int(r["trial"]), int(r["ms"]))):
            observed_order.append((trial, arm))
            for e in audit_path(draws, by_run[trial, arm], trial_streams[trial], inputs, deep, stats):
                endpoints[h, trial, arm, e["limit_ns"]] = e
        require(observed_order == expected_order, "alternating policy execution order")
    require(len(endpoints) == 256 and len(streams_seen) == 64, "experiment size")
    scored = [endpoints[k] for k in sorted(endpoints)]
    summary, contrasts = summarize(endpoints)
    write_csv("endpoints.csv", scored)
    write_csv("summary.csv", summary)
    write_csv("paired.csv", contrasts)
    files = ["endpoints.csv", "summary.csv", "paired.csv"]
    audit = dict(streams=len(streams_seen), runs=128, endpoints=len(scored), counts=dict(stats),
                 source_archive_sha256=read_json(CENSUS / "census.json")["bank_hashes"],
                 distinct_candidate_masks=216, archived_deep_witnesses=192,
                 finite_archive_classes=27, positive_probability_per_raw_candidate=True,
                 input_manifest_sha256=digest((RUN / "input_manifest.json").read_bytes()),
                 script_sha256=digest(Path(__file__).read_bytes()), provenance=provenance,
                 output_sha256={f: digest((OUT / f).read_bytes()) for f in files})
    (OUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    print(f"Verified {stats['logged_draws']:,} raw draw records, 128 runs, and {len(scored)} endpoints.")


if __name__ == "__main__":
    main()
