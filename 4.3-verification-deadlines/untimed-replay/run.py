import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
Q09 = HERE.parents[1]
SOURCE = HERE.parent / "candidate-census"
ROOT = HERE.parents[1]
sys.path.insert(0, str(Q09 / "4.3-verification-deadlines/verifier"))
from score import integer_odds, verify_equality

CAPS = (16384, 262144)
BUDGETS = (1024, 2048, 3744)
H = BUDGETS[-1]
REPS = 2048
MASTERS = {"natural": 1203116817, "rare": 1203116879}
DRAWS = np.arange(1, H + 1)
CHECK = np.arange(47, H, 16)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(file):
    return json.loads(file.read_text(encoding="utf8"))


def read_csv(file):
    with file.open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(file, rows):
    with file.open("wb") as raw:
        stream = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) if file.suffix == ".gz" else raw
        with io.TextIOWrapper(stream, encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def read_inputs():
    census = read_json(SOURCE / "census.json")
    for name, sha in census["digests"].items():
        if name != "PROTOCOL.md":
            check(digest((SOURCE / name).read_bytes()) == sha, name)
    folder = ROOT / "data/qam/bank"
    bank = {f: (folder / f).read_bytes() for f in census["bank_hashes"]}
    check(all(digest(bank[k]) == v for k, v in census["bank_hashes"].items()), "bank hashes")
    anchors = [i for i in range(27) if i not in (0, 9, 18)]
    templates = [bank["refs.bin"][256*i:256*(i+1)] for i in anchors]
    candidates, proofs = read_csv(SOURCE / "candidates.csv"), read_csv(SOURCE / "proofs.csv")
    check(len(candidates) == len(proofs) == 432, "census length")
    tables, labels, by_cap = [], [], {c: [] for c in CAPS}
    reference_keys = [integer_odds(t) for t in templates]
    for i in range(216):
        row = int(candidates[2*i]["archive_row"])
        raw = bank["blind-lut.bin"][256*row:256*(row+1)]
        label = bank["oracle.u8"][row]
        key = integer_odds(raw)
        mask = sum(1 << j for j, rk in enumerate(reference_keys) if rk == key)
        for j, cap in enumerate(CAPS):
            c, p = candidates[2*i+j], proofs[2*i+j]
            check(c["blind_index"] == p["blind_index"] == str(i) and c["cap"] == p["cap"] == str(cap)
                  and c["status"] == p["status"] and c["attempts"] == p["attempts"], "ledger alignment")
            check(c["sha256"] == digest(raw) and int(c["archive_row"]) == row and int(c["class_id"]) == label,
                  "raw identity/oracle alignment")
            check(int(p["shortlist_mask"]) == mask, "screen reconstruction")
            ref = int(p["ref_index"])
            if p["status"] == "W":
                check(0 <= ref < 24 and mask & (1 << ref) and label == anchors[ref], "W target and oracle")
                verify_equality(raw, templates[ref], *(bytes.fromhex(p[k]) for k in "ABC"), int(p["c0"]))
            elif p["status"] == "U":
                check(ref == -1 and mask and int(p["attempts"]) == cap, "genuine timeout")
            elif p["status"] == "N":
                check(ref == -1 and not mask and not int(p["attempts"]), "spectrum exclusion")
            else:
                raise ValueError("unexpected solver status")
            by_cap[cap].append(p)
        tables.append(raw)
        labels.append(label)
    check(len(set(tables)) == 216 and not set(templates).intersection(tables), "distinct raw inputs")
    check(digest(b"".join(tables)) == census["blind_input_hashes"]["candidates.bin"] and
          digest(b"".join(templates)) == census["blind_input_hashes"]["references.bin"], "native job inputs")
    labels = np.asarray(labels)
    check(np.all(np.bincount(labels) == 8), "conditional presentations")
    natural = np.bincount(np.frombuffer(bank["oracle.u8"], dtype=np.uint8))
    rare_manifest = read_json(Q09 / "data/qam/rare-manifest.json")
    rare = np.array([rare_manifest["counts"][str(k)] for k in range(27)])
    check(natural.sum() == 196863 and rare.sum() == 194770 and rare[0] == 34 and
          np.array_equal(natural[1:], rare[1:]), "class law")
    return tables, labels, by_cap, {"natural": natural, "rare": rare}


def score_path(first_raw, proof):
    statuses = np.array([p["status"] for p in proof])
    refs = np.array([int(p["ref_index"]) for p in proof])
    first_anchor = np.full(24, H)
    witnesses = statuses == "W"
    np.minimum.at(first_anchor, refs[witnesses], first_raw[witnesses])
    u_positions = first_raw[statuses == "U"]
    n_positions = first_raw[statuses == "N"]
    u = np.zeros(H + 1, dtype=np.int32)
    n = np.zeros_like(u)
    u[u_positions] = 1
    n[n_positions] = 1
    y = u | n
    y[first_anchor] = 1
    return y[:H], u[:H], n[:H]


def gate_trace(y, gate):
    eligible = DRAWS > 32
    if gate == "quiet64":
        last = np.maximum.accumulate(np.where(y, DRAWS, 0))
        eligible &= DRAWS - 1 - np.r_[0, last[:-1]] >= 64
    active = np.cumsum(eligible)
    active_y = np.cumsum(eligible & (y > 0))
    bad = active_y[CHECK]
    good = active[CHECK] - bad
    capital = sum(((1-a)/.99)**good * (a/.01)**bad for a in (0., .0025, .005))/3
    crossed = CHECK[capital >= 200]
    return (int(crossed[0]) + 1 if crossed.size else None), active, active_y, capital


def endpoints(law, trial, cap, y, u, n, first_class, weights):
    pending_u, pending_n = np.cumsum(u), np.cumsum(n)
    rows = []
    for gate in ("off", "quiet64"):
        stop, active, active_y, capital = gate_trace(y, gate)
        for budget in BUDGETS:
            declared = int(bool(stop and stop <= budget))
            used = stop if declared else budget
            unseen = first_class >= used
            missing = int(weights[unseen].sum())
            rare_absent = int(unseen[0])
            correct = int(bool(declared) and 100*missing <= int(weights.sum()))
            prior_u = int(pending_u[used-2])
            rows.append(dict(law=law, trial=trial, cap=cap, gate=gate, budget=budget, draws=used,
                             declared=declared, correct=correct, false=declared-correct,
                             missing_rows=missing, missing_classes=int(unseen.sum()), rare_never_drawn=rare_absent,
                             pending_u=int(pending_u[used-1]), pending_n=int(pending_n[used-1]),
                             prior_u_count=prior_u, active=int(active[used-1]), active_y=int(active_y[used-1]),
                             joint=int(correct and rare_absent and prior_u > 0),
                             final_e=float(capital[(used-48)//16])))
    return rows


def summarize(rows):
    groups, pairs = defaultdict(list), defaultdict(dict)
    for r in rows:
        groups[r["law"], r["cap"], r["gate"], r["budget"]].append(r)
        pairs[r["law"], r["gate"], r["budget"]].setdefault(r["trial"], {})[r["cap"]] = r["correct"]
    out = []
    for (law, cap, gate, budget), group in groups.items():
        count = lambda key: sum(r[key] for r in group)
        out.append(dict(law=law, cap=cap, gate=gate, budget=budget, campaigns=len(group),
                        correct=count("correct"), false=count("false"), abstain=len(group)-count("declared"),
                        correct_rare_unseen=sum(r["correct"] * r["rare_never_drawn"] for r in group),
                        correct_prior_u=sum(r["correct"] and r["prior_u_count"] > 0 for r in group),
                        correct_with_n=sum(r["correct"] and r["pending_n"] > 0 for r in group),
                        joint=count("joint"), mean_draws=count("draws")/len(group)))
    paired = []
    for (law, gate, budget), group in pairs.items():
        cells = Counter((v[CAPS[0]], v[CAPS[1]]) for v in group.values())
        paired.append(dict(law=law, gate=gate, budget=budget, pairs=len(group), low_only=cells[1,0],
                           deep_only=cells[0,1], both_correct=cells[1,1], neither_correct=cells[0,0],
                           deep_minus_low_correct=(cells[0,1]-cells[1,0])/len(group)))
    return out, paired


def main():
    from check_streams import check_stream
    tables, labels, proofs, weights = read_inputs()
    ids = np.stack([np.flatnonzero(labels == c) for c in range(27)])
    rows, scalar_endpoints, example = [], 0, None
    singleton_checks = []
    for law, master in MASTERS.items():
        w = weights[law]
        cdf = np.cumsum(w)
        for trial in range(REPS):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master, trial])))
            classes = np.searchsorted(cdf, rng.integers(int(cdf[-1]), size=H), side="right")
            draws = ids[classes, rng.integers(8, size=H)]
            first_raw = np.full(len(tables), H)
            np.minimum.at(first_raw, draws, DRAWS - 1)
            first_class = np.full(27, H)
            np.minimum.at(first_class, labels[draws], DRAWS - 1)
            x = np.zeros(H + 1, dtype=bool)
            x[first_class] = True
            for cap in CAPS:
                y, u, n = score_path(first_raw, proofs[cap])
                check(np.all(y >= x[:H]), "pointwise Y>=X")
                out = endpoints(law, trial, cap, y, u, n, first_class, w)
                if trial < 4:
                    check_stream(draws, tables, proofs[cap], labels, w, cap, y, out)
                    scalar_endpoints += len(out)
                for r in out:
                    if (law, cap, r["gate"], r["budget"], r["joint"]) != ("rare", CAPS[0], "quiet64", 2048, 1):
                        continue
                    earlier = np.flatnonzero(u[:r["draws"]-1])
                    raw_counts = np.bincount(draws[:r["draws"]], minlength=len(tables))
                    singletons = earlier[raw_counts[draws[earlier]] == 1]
                    singleton_checks.append(dict(trial=trial, stop=r["draws"], prior_singleton_timeouts=len(singletons),
                                                 first_singleton_draw=int(singletons[0])+1 if len(singletons) else "",
                                                 blind_candidate=int(draws[singletons[0]]) if len(singletons) else ""))
                    if example is None:
                        first = int(earlier[0])
                        i = int(draws[first])
                        evidence = proofs[cap][i]
                        example = dict(**r, master=master, blind_candidate=i, first_timeout_draw=first+1,
                                       raw_sha256=digest(tables[i]), actual_attempts=int(evidence["attempts"]),
                                       shortlist_mask=int(evidence["shortlist_mask"]),
                                       timeout_status=evidence["status"],
                                       subsequent_identical_raw_draws_before_stop=int(np.sum(
                                           draws[first+1:r["draws"]] == i)),
                                       true_unvisited_class_ids=np.flatnonzero(first_class>=r["draws"]).tolist())
                rows.extend(out)
    totals, paired = summarize(rows)
    primary = next(r for r in totals if (r["law"], r["cap"], r["gate"], r["budget"])
                   == ("rare", CAPS[0], "quiet64", 2048))
    k = primary["joint"]
    check(len(rows) == len(MASTERS)*REPS*len(CAPS)*2*len(BUDGETS), "full matrix")
    outputs = {"campaigns.csv.gz": rows, "summary.csv": totals, "paired.csv": paired,
               "primary_raw_repeats.csv": singleton_checks}
    for file, content in outputs.items():
        write_csv(HERE / file, content)
    inputs = [HERE/"run.py", HERE/"check_streams.py", SOURCE/"census.json",
              SOURCE/"proofs.csv", SOURCE/"candidates.csv", Q09/"data/qam/rare-manifest.json"]
    audit = dict(inputs_sha256={p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in inputs},
                 outputs_sha256={file: digest((HERE/file).read_bytes()) for file in outputs},
                 masters=MASTERS, streams=REPS*len(MASTERS), draws_per_stream=H,
                 pointwise_checks=REPS*len(MASTERS)*H*len(CAPS), scalar_endpoints_checked=scalar_endpoints,
                 oracle_from="all raw draws", primary=primary,
                 primary_cp95=[float(beta.ppf(.025,k,REPS-k+1)) if k else 0.,
                               float(beta.ppf(.975,k+1,REPS-k)) if k<REPS else 1.],
                 first_primary_example=example, numpy=np.__version__)
    (HERE/"verification.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf8")
    print(json.dumps(primary), audit["primary_cp95"])


if __name__ == "__main__":
    main()
