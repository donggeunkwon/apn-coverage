import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import random
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EPSILON, ALPHA, STEP, HORIZON, CAMPAIGNS = 0.01, 0.005, 16, 3744, 1024
ALTERNATIVES = (0.0, EPSILON / 4, EPSILON / 2)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def columns_table(columns):
    values = [0]
    for column in columns:
        values += [x ^ column for x in values]
    return values


def inverse_map(lut):
    if sorted(lut) != list(range(256)):
        raise ValueError("Map is not bijective")
    inv = [0] * 256
    for x, y in enumerate(lut):
        inv[y] = x
    assert all(inv[lut[x]] == x and lut[inv[x]] == x for x in range(256))
    return inv


def verify_eight(inputs):
    checker = inputs / "check_direct.py"
    spec = importlib.util.spec_from_file_location("published_check", checker)
    published = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(published)
    command = [sys.executable, "-B", str(checker), str(inputs / "input")]
    independent_output = subprocess.check_output(command, text=True).strip()
    original = (inputs / "input/apn_all.json").read_bytes()
    assert digest(original) == published.SOURCE_SHA256
    tables = [bytes(row["sbox"]) for row in json.loads(original)["functions"]]
    paper = [published.paper_values(i) for i in range(256)]
    targets = {key: bytes(row[key] for row in paper) for key in paper[0]}
    functions = {digest(lut): lut for lut in tables}
    raw_matches = set(tables) & set(targets.values())
    verified = {}
    counts = Counter()
    with (inputs / "composed.csv").open(encoding="ascii", newline="") as handle:
        for row in csv.DictReader(handle):
            key, target_name = row["source_sha256"], row["ep_row"]
            source, target = functions[key], targets[target_name]
            assert key not in verified and digest(target) == row["target_sha256"]
            a, b, c = (columns_table([int(row[f"{name}{i}"]) for i in range(8)])
                       for name in "ABC")
            a_inv, b_inv = inverse_map(a), inverse_map(b)
            c0 = int(row["c0"])
            for x in range(256):
                assert target[a[x]] == b[source[x]] ^ c[x] ^ c0
            for y in range(256):
                x = a_inv[y]
                assert source[x] == b_inv[target[y] ^ c[x] ^ c0]
            counts[target_name] += 1
            verified[key] = True
    assert set(verified) == set(functions) and len(functions) == len(tables) == 566
    assert len(targets) == len(counts) == 6 and not raw_matches
    return dict(tables=len(tables), targets=dict(counts), forward=566*256, reverse=566*256,
                invertible_coordinate_maps=2*566, raw_byte_matches=len(raw_matches),
                independent_output=independent_output)


def gf7_mul(x, y):
    product = 0
    while y:
        if y & 1:
            product ^= x
        x <<= 1
        if x & 128:
            x ^= 0x83
        y >>= 1
    return product


def gf7_power(x, exponent):
    out = 1
    for _ in range(exponent):
        out = gf7_mul(out, x)
    return out


def gold_signatures(exp):
    lut = [gf7_power(x, exp) for x in range(128)]
    parity = [i.bit_count() % 2 for i in range(128)]
    pi = [0]
    for a in range(1, 128):
        diff = Counter(lut[x ^ a] ^ lut[x] for x in range(128))
        assert len(diff) == 64 and set(diff.values()) == {2}
        shifted = [v ^ lut[a] ^ lut[0] for v in diff]
        normals = [v for v in range(1, 128) if all(not parity[v & y] for y in shifted)]
        assert len(normals) == 1
        pi.extend(normals)
    odds = Counter()
    anchors = []
    for a in range(1, 128):
        d = [pi[x] ^ pi[x ^ a] for x in range(128)]
        counts = Counter(d)
        odds.update(counts.values())
        odds[0] += 128 - len(counts)
        anchor_score = 0
        for b in range(1, 128):
            if b < (a ^ b):
                second_image = {d[x] ^ d[x ^ b] for x in range(128)}
                anchor_score += 128 - len(second_image)
        anchors.append(anchor_score)
    return dict(exponent=exp, odds=dict(sorted(odds.items())), anchors=anchors,
                lut_sha256=digest(bytes(lut)), ortho_sha256=digest(bytes(pi)))


def verify_seven(inputs):
    records = [gold_signatures(exp) for exp in (3, 9)]
    assert records[0]["odds"] == records[1]["odds"]
    with (inputs / "anchor-certificate.csv").open(encoding="ascii", newline="") as handle:
        historical = {(int(r["class_id"]), int(r["direction"])): int(r["zero_multiplicity_cells"])
                      for r in csv.DictReader(handle)}
    for record, identifier in zip(records, (487, 486)):
        anchors = record.pop("anchors")
        assert anchors == [historical[identifier, a] for a in range(1, 128)]
        record.update(anchors=dict(Counter(anchors)), catalog_class=identifier)
    assert set(records[0]["anchors"]).isdisjoint(records[1]["anchors"])
    return records


def crosses(n, k):
    total = 0.
    for alt in ALTERNATIVES:
        if k and alt == 0:
            continue
        log_capital = (n-k) * (math.log1p(-alt) - math.log1p(-EPSILON))
        if k:
            log_capital += k * math.log(alt/EPSILON)
        total += math.exp(log_capital)
    return total / len(ALTERNATIVES) >= 1/ALPHA


def boundaries():
    result = {}
    kmax = -1
    for n in range(STEP, HORIZON+1, STEP):
        while crosses(n, kmax+1):
            kmax += 1
        result[n] = kmax
    return result


def crossing_probability(p, cut):
    max_k = cut[HORIZON]
    active = {0: 1.}
    block = [math.comb(STEP, j)*p**j*(1-p)**(STEP-j) for j in range(STEP+1)]
    hits = []
    for n, threshold in cut.items():
        new = {}
        stopped = []
        for k, prob in active.items():
            for j, transition in enumerate(block):
                count = k + j
                if not transition or count > max_k:
                    continue
                if count <= threshold:
                    stopped.append(prob * transition)
                else:
                    new[count] = new.get(count, 0.) + prob*transition
        hits.append((n, math.fsum(stopped)))
        active = new
    chance = math.fsum(prob for _, prob in hits)
    capped_mean = sum(n*prob for n, prob in hits) + HORIZON*(1.-chance)
    return dict(upper_label_mass=p, finite_horizon_crossing=chance, capped_mean=capped_mean)


def run_paths(generator, cut, out):
    if generator == "eight":
        names = ["all_certificates", "withhold_one", "withhold_six", "raw_identity"]
        seed = 2026121201
    else:
        names = ["full_fixed", "pending_x9_fixed", "weak_merge_fixed", "full_growing"]
        seed = 2026121202
    rng = random.Random(seed)
    summaries = {name: dict(correct=0, false=0, abstained=0, sum_charged=0) for name in names}
    for campaign in range(CAMPAIGNS):
        seen_gold9 = False
        counts = [0] * len(names)
        decisions = {}
        for n in range(1, HORIZON+1):
            if generator == "eight":
                row = rng.randrange(566)
                counts[1] += row < 1
                counts[2] += row < 6
                counts[3] = n
            else:
                rare = rng.randrange(100000) < 1001
                counts[0] += rare
                counts[1] += rare
                seen_gold9 = seen_gold9 or rare
                counts[3] = int(seen_gold9)
            if n % STEP == 0:
                for index, name in enumerate(names):
                    if name not in decisions and counts[index] <= cut[n]:
                        unsafe = generator == "seven" and not (name == "full_growing" and seen_gold9)
                        decisions[name] = ("false" if unsafe else "correct", n)
                if len(decisions) == len(names):
                    break
        for name in names:
            outcome, charge = decisions.get(name, ("abstained", HORIZON))
            summaries[name][outcome] += 1
            summaries[name]["sum_charged"] += charge
            out.writerow((generator, seed, campaign, name, outcome, charge))
    for row in summaries.values():
        row["mean_charged"] = row.pop("sum_charged") / CAMPAIGNS
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src, out = args.inputs.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.process_time()
    result = dict(eight=verify_eight(src), seven=verify_seven(src))
    cut = boundaries()
    n_zero = next(n for n,k in cut.items() if k >= 0)
    result["sequential"] = dict(epsilon=EPSILON, alpha=ALPHA, horizon=HORIZON,
                                cadence=STEP, n_pure_known_stop=n_zero,
                                growing_gold_false_exact=(1-1001/100000)**n_zero,
                                fixed_gold_false=crossing_probability(1001/100000, cut),
                                fixed_gold_unsafe_merge_false=1.,
                                fixed_eight=[crossing_probability(x/566, cut) for x in (0,1,6,566)])
    with (out/"campaigns.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("generator","seed","campaign","method","outcome","charged_draws"))
        result["simulation"] = {name:run_paths(name, cut, writer) for name in ("eight","seven")}
    manifest = [ROOT/"run_controls.py", src/"check_direct.py",
                src/"input/apn_all.json", src/"composed.csv", src/"anchor-certificate.csv"]
    result["runtime"] = dict(host=socket.gethostname(), python=platform.python_version(),
                             operating_system=platform.system(), process_cpu_seconds=time.process_time()-start,
                             sha256={file.name:digest(file.read_bytes()) for file in manifest},
                             ledger_sha256=digest((out/"campaigns.csv").read_bytes()))
    (out/"summary.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
