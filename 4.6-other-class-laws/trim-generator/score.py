import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]
ROOT = Q
NBIT = Q / "4.5-spectral-collision" / "nbit"
TMP = ROOT / "4.6-other-class-laws/trim-generator/output"
REFS = ROOT / "data/qam/bank/refs.bin"
TRIM6 = Q / "4.6-other-class-laws" / "trim-classes"
REFS_SHA = "e710d2b0a8b254253fc03b96db3f2d8c5792867f24cd983aa60b001468f75004"
GRID = [16 << k for k in range(10)]

sys.path.insert(0, str(NBIT))
import present as P


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(flag, message):
    if not flag:
        raise SystemExit(f"CHECK FAILED: {message}")


def input_columns(alpha, m):
    p = (alpha & -alpha).bit_length() - 1
    cols = []
    for i in range(m - 1):
        s = i if i < p else i + 1
        cols.append((1 << s) | (((alpha >> s) & 1) << p))
    return cols


def output_columns(beta, m):
    p = (beta & -beta).bit_length() - 1
    cols = [0] * m
    for j in range(m):
        if j != p:
            cols[j] = 1 << (j - (j > p))
    for j in range(m):
        if j != p and (beta >> j) & 1:
            cols[p] ^= cols[j]
    return cols


def charts(m):
    size, half = 1 << m, 1 << (m - 1)
    masks = np.arange(1, size)
    phi = P.expand(np.array([input_columns(int(a), m) for a in masks], dtype=np.uint8)).astype(np.int64)
    q = P.expand(np.array([output_columns(int(b), m) for b in masks], dtype=np.uint8)).astype(np.int64)
    par = P.parity_table(size)
    require(phi.shape == (size - 1, half) and q.shape == (size - 1, size), "chart shapes")
    require(np.all(par[phi & masks[:, None]] == 0), "phi image outside H_alpha")
    require(np.all(np.sort(phi, axis=1)[:, 1:] != np.sort(phi, axis=1)[:, :-1]), "phi not injective")
    require(np.all(q < half), "q range")
    zeros = q == 0
    require(np.all(zeros.sum(axis=1) == 2) and np.all(zeros[:, 0]) and np.all(zeros[np.arange(size - 1), masks]),
            "q kernel is not {0, beta}")
    ordered = np.sort(q, axis=1)
    require(np.all(ordered[:, ::2] == np.arange(half)) and np.all(ordered[:, 1::2] == np.arange(half)),
            "q not two-to-one onto F_2^(m-1)")
    return phi, q


def enumerate_numpy(parents, m):
    size, half = 1 << m, 1 << (m - 1)
    phi, q = charts(m)
    q = q.astype(np.uint8)
    n_masks = size - 1
    u = np.arange(half)
    out_p, out_a, out_b, out_t = [], [], [], []
    for index, f in enumerate(parents.astype(np.int64)):
        r = f[phi]
        tables = q[np.arange(n_masks)[None, :, None], r[:, None, :]]
        tables = tables.reshape(-1, half)
        rows = np.arange(len(tables))
        for a in range(1, half):
            if not len(rows):
                break
            reps = u[(u & (a & -a)) == 0]
            d = np.sort(tables[:, reps] ^ tables[:, reps ^ a], axis=1)
            keep = np.all(d[:, 1:] != d[:, :-1], axis=1)
            tables, rows = tables[keep], rows[keep]
        out_p.append(np.full(len(rows), index))
        out_a.append(rows // n_masks + 1)
        out_b.append(rows % n_masks + 1)
        out_t.append(tables.astype(np.uint8))
    return (np.concatenate(out_p), np.concatenate(out_a), np.concatenate(out_b),
            np.concatenate(out_t) if out_t else np.zeros((0, half), np.uint8))


def read_accepted(path, m):
    half = 1 << (m - 1)
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    require(raw.size % (4 + half) == 0, "accepted.bin size")
    rec = raw.reshape(-1, 4 + half)
    parent = rec[:, 0].astype(np.int64) | (rec[:, 1].astype(np.int64) << 8)
    return parent, rec[:, 2].astype(np.int64), rec[:, 3].astype(np.int64), rec[:, 4:]


def odds_key(lut, n):
    return tuple(int(v) for v in P.odds(lut, n))


def quantiles(values):
    if not len(values):
        return None
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "median": float(np.median(v)), "p90": float(np.quantile(v, .9)), "max": float(v.max())}


def write_csv(path, header, rows, compress=False):
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    data = text.getvalue().encode("utf-8")
    if compress:
        data = gzip.compress(data, compresslevel=9, mtime=0)
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("generator", choices=("v1", "main"))
    args = parser.parse_args()
    work = TMP / args.generator
    out_dir = HERE / "trim76" if args.generator == "v1" else HERE
    out_dir.mkdir(exist_ok=True)
    checks = {}

    if args.generator == "main":
        m, parent_label = 8, "parent_qam_class"
        raw = REFS.read_bytes()
        require(sha(raw) == REFS_SHA, "refs.bin SHA-256")
        parents = np.frombuffer(raw, dtype=np.uint8).reshape(27, 256)
        for lut in parents:
            require(P.ddt_max(lut, 8) == 2 and P.algebraic_degree(lut, 8) == 2, "parent not quadratic APN")
        parent_ids = np.arange(27)
    else:
        m, parent_label = 7, "parent_qapn7_class"
        parents = P.load_catalog(7)
        parent_ids = np.arange(1, 489)
    n = m - 1
    catalog = P.load_catalog(n)
    require((TMP / "inputs" / f"catalog{n}.bin").read_bytes() == catalog.tobytes(), "catalog binary differs")
    if args.generator == "v1":
        require((TMP / "inputs" / "catalog7.bin").read_bytes() == parents.tobytes(), "parent binary differs")
    checks["sources_match_tmp_inputs"] = True

    size = 1 << m
    proposals = len(parents) * (size - 1) ** 2
    np_p, np_a, np_b, np_t = enumerate_numpy(parents, m)
    c_p, c_a, c_b, c_t = read_accepted(work / "accepted.bin", m)
    require(np.array_equal(np_p, c_p) and np.array_equal(np_a, c_a) and np.array_equal(np_b, c_b),
            "accepted (parent, alpha, beta) differ between NumPy and C++")
    require(np.array_equal(np_t, c_t), "accepted table bytes differ between NumPy and C++")
    for lut in np_t:
        require(P.ddt_max(lut, n) == 2, "accepted table is not APN (ddt_max)")
    checks["numpy_direct_equals_cpp_accepts"] = True
    checks["accepted_tables_ddt_max_2"] = True

    with (work / "stats.csv").open() as fh:
        stats = list(csv.DictReader(fh))
    require(len(stats) == len(parents), "stats rows")
    per_parent = np.bincount(np_p, minlength=len(parents))
    for row in stats:
        k = int(row["parent"])
        require(int(row["proposals"]) == (size - 1) ** 2, "stats proposals")
        require(int(row["disagreements"]) == 0, f"polar rule disagrees on parent {k}")
        require(int(row["direct_accepts"]) == int(row["polar_accepts"]) == per_parent[k], f"stats counts parent {k}")
    checks["polar_rule_agrees_on_all_proposals"] = True

    shas = [sha(t.tobytes()) for t in np_t]
    first = {}
    for i, h in enumerate(shas):
        first.setdefault(h, i)
    distinct = np_t[sorted(first.values())] if first else np.zeros((0, 1 << n), np.uint8)
    index_of = {h: j for j, h in enumerate(sorted(first, key=first.get))}
    tables_bin = (work / "tables.bin").read_bytes() if (work / "tables.bin").exists() else b""
    require(tables_bin == distinct.tobytes(), "tables.bin is not the list of distinct accepted tables")

    cat_keys = [odds_key(lut, n) for lut in catalog]
    by_key = defaultdict(list)
    for c, key in enumerate(cat_keys):
        by_key[key].append(c + 1)
    groups = {c: "|".join(map(str, v)) for v in by_key.values() if len(v) > 1 for c in v}
    table_keys = [odds_key(lut, n) for lut in distinct]
    ledger = defaultdict(list)
    if len(distinct):
        with (work / "classify.csv").open() as fh:
            for row in csv.DictReader(fh):
                ledger[int(row["table"])].append(row)
    require(sorted(ledger) == list(range(len(distinct))), "classification ledger does not cover every table")
    cls_of_table = np.zeros(len(distinct), dtype=np.int64)
    w_rows, attempts_w, attempts_x, wall_w, wall_x = [], [], [], [], []
    shortlist_sizes = Counter()
    for j in range(len(distinct)):
        rows = ledger[j]
        shortlist = sorted(by_key.get(table_keys[j], []))
        require(shortlist, f"table {j}: ODDS not in the catalog")
        require(sorted(int(r["class"]) for r in rows) == shortlist, f"table {j}: shortlist differs from NumPy ODDS")
        status = [r["status"] for r in rows]
        require(status.count("W") == 1 and status.count("X") == len(rows) - 1,
                f"table {j}: expected one verified map and exhausted others, got {status}")
        shortlist_sizes[len(rows)] += 1
        for r in rows:
            (attempts_w if r["status"] == "W" else attempts_x).append(int(r["attempts"]))
            (wall_w if r["status"] == "W" else wall_x).append(float(r["wall_ms"]))
            if r["status"] == "W":
                cls_of_table[j] = int(r["class"])
                w_rows.append((j, int(r["class"]), P.parse_columns(r["A"], n), P.parse_columns(r["B"], n),
                               P.parse_columns(r["C"], n), int(r["c0"])))
    if w_rows:
        j, c, a, b, cc, c0 = map(np.array, zip(*w_rows))
        ok = P.check_witness(distinct[j], catalog[c - 1], a, b, cc, c0, n)
        require(bool(np.all(ok)), "a witness failed the NumPy check")
    checks["odds_shortlists_match_numpy"] = True
    checks["one_verified_map_per_table_others_exhausted"] = True
    checks["witnesses_checked_by_numpy"] = len(w_rows)

    cls = np.array([cls_of_table[index_of[h]] for h in shas], dtype=np.int64)
    classes = len(catalog)
    count = np.bincount(cls, minlength=classes + 1)[1:]
    accepted = int(count.sum())
    prob = count / accepted if accepted else np.zeros(classes)
    distinct_per_class = np.bincount(cls_of_table, minlength=classes + 1)[1:]
    parents_per_class = np.zeros(classes, dtype=np.int64)
    children = defaultdict(Counter)
    for k, c in zip(np_p, cls):
        children[int(k)][int(c)] += 1
    for k, kids in children.items():
        for c in kids:
            parents_per_class[c - 1] += 1
    write_csv(out_dir / "law.csv",
              ["class", "accepted_proposals", "probability", "distinct_tables", "parents_with_class", "odds_group"],
              [(c + 1, int(count[c]), repr(float(prob[c])), int(distinct_per_class[c]), int(parents_per_class[c]),
                groups.get(c + 1, "")) for c in range(classes)])
    write_csv(out_dir / "proposals.csv.gz", [parent_label, "alpha", "beta", "class", "table_sha256"],
              [(int(parent_ids[k]), int(a), int(b), int(c), h) for k, a, b, c, h in zip(np_p, np_a, np_b, cls, shas)],
              compress=True)
    distinct_per_parent = Counter()
    seen_pairs = set()
    for k, h in zip(np_p, shas):
        if (int(k), h) not in seen_pairs:
            seen_pairs.add((int(k), h))
            distinct_per_parent[int(k)] += 1
    write_csv(out_dir / "parents.csv", [parent_label, "accepted_proposals", "distinct_tables", "classes", "children"],
              [(int(parent_ids[k]), int(per_parent[k]), distinct_per_parent[k], len(children[k]),
                ";".join(f"{c}:{v}" for c, v in sorted(children[k].items()))) for k in range(len(parents))])

    if args.generator == "v1":
        with (TRIM6 / "classes.csv").open() as fh:
            t6 = {int(r["zenodo_row"]): int(r["accepted_triples"]) for r in csv.DictReader(fh)}
        require(all(t6[c + 1] == count[c] for c in range(classes)), "class counts differ from trim6/classes.csv")
        with (TRIM6 / "parents.csv").open() as fh:
            for r in csv.DictReader(fh):
                k = int(r["parent_zenodo_row"]) - 1
                require(int(r["accepted_triples"]) == per_parent[k], f"trim6 parent {k + 1} total")
                for c in range(classes):
                    require(int(r[f"child_{c + 1}"]) == children[k].get(c + 1, 0), f"trim6 parent {k + 1} child {c + 1}")
        checks["trim6_classes_csv_reproduced"] = True
        checks["trim6_parents_csv_reproduced"] = True

    reached = np.flatnonzero(count) + 1
    order = sorted(reached, key=lambda c: (-count[c - 1], c))
    masses = [{"class": int(c), "accepted_proposals": int(count[c - 1]), "probability": float(prob[c - 1])}
              for c in order]
    table_mass = np.array(list(Counter(shas).values())) / accepted if accepted else np.zeros(0)
    reached_groups = defaultdict(list)
    for c in reached:
        reached_groups[cat_keys[c - 1]].append(int(c))
    shared = [v for v in reached_groups.values() if len(v) > 1]
    colliding = sorted(int(c) for c in reached if int(c) in groups)
    p_reached = prob[reached - 1]
    horizon = np.arange(1, 20001)
    expected_unseen = {}
    first_n = None
    if accepted:
        for g in GRID:
            expected_unseen[str(g)] = float(np.sum(p_reached * (1 - p_reached) ** g))
        curve = ((1 - p_reached[None, :]) ** horizon[:, None]) @ p_reached
        hit = np.flatnonzero(curve <= 0.01)
        first_n = int(horizon[hit[0]]) if len(hit) else None
    small = p_reached < 0.01
    summary = {
        "generator": "8->7 trims of the 27 QAM base tables" if args.generator == "main"
                     else "7->6 trims of the 488 QAPN-7-7 classes (trim6 validation, fallback)",
        "parent_law": "uniform over parents, alpha and beta uniform on nonzero masks",
        "proposals": int(proposals),
        "accepted_proposals": accepted,
        "acceptance_rate": accepted / proposals,
        "distinct_accepted_tables": int(len(distinct)),
        "parents_with_accept": int(np.count_nonzero(per_parent)),
        "catalog_classes": int(classes),
        "classes_reached": int(len(reached)),
        "top10": masses[:10],
        "smallest10": masses[::-1][:10],
        "reached_below_1pct": {"classes": int(small.sum()), "total_mass": float(p_reached[small].sum())},
        "reached_classes_sharing_odds": shared,
        "reached_classes_in_catalog_odds_collision_groups": colliding,
        "catalog_odds_collision_groups": sorted({v for v in groups.values()}),
        "expected_unseen_mass_after_n_accepted": expected_unseen,
        "smallest_n_with_expected_unseen_le_0.01": first_n,
        "byte_repeat_probability_sum_table_p2": float(np.sum(table_mass ** 2)),
        "class_repeat_probability_sum_class_p2": float(np.sum(prob ** 2)),
        "classification": {"shortlist_sizes": {str(k): v for k, v in sorted(shortlist_sizes.items())},
                           "attempts_verified": quantiles(attempts_w), "attempts_exhausted": quantiles(attempts_x),
                           "wall_ms_verified_informational": quantiles(wall_w),
                           "wall_ms_exhausted_informational": quantiles(wall_x),
                           "search_cap": 1 << 30, "clock": "none"},
        "feasibility_rule": "usable iff classes_reached >= 3 and accepted_proposals >= 100",
        "usable_for_stopping_experiment": bool(len(reached) >= 3 and accepted >= 100),
        "checks": checks,
        "raw_sha256": json.loads((work / "run.json").read_text())["sha256"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("proposals", "accepted_proposals", "acceptance_rate",
                                                "distinct_accepted_tables", "classes_reached",
                                                "usable_for_stopping_experiment", "checks")}, indent=2))


if __name__ == "__main__":
    main()
