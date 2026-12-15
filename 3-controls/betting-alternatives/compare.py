import csv
import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
OLD_GRID = HERE.parents[1] / "3-controls/control-probabilities/control_grid.csv"
FIGURE = HERE.parents[1] / "3-controls/betting-alternatives/control-points.csv"
HORIZONS = (3744, 20000)
STRIDE = 16
EPSILON = Fraction(1, 100)
THRESHOLD = 200
GRIDS = {"original3": (0, 5, 10), "extended5": (0, 5, 10, 15, 18), "near2": (15, 18)}


def inspection_boundaries(grid):
    zero = [2000 - x for x in grid]
    one = [99 * x for x in grid]
    block = [x**STRIDE for x in zero]
    limit_block = 1980**STRIDE
    numerators = [1] * len(grid)
    limit = THRESHOLD * len(grid)
    first_survivor = 0
    boundaries = {}
    for n in range(STRIDE, HORIZONS[-1] + 1, STRIDE):
        numerators = [v * b for v, b in zip(numerators, block)]
        limit *= limit_block
        while sum(numerators) >= limit:
            assert first_survivor < n
            numerators = [v // z * o for v, z, o in zip(numerators, zero, one)]
            first_survivor += 1
        boundaries[n] = first_survivor - 1
    return boundaries


def verify_boundaries(grid, bounds):
    epsilon = float(EPSILON)
    log_terms = []
    for x in grid:
        a = x / 2000
        log_zero = math.log1p(-a) - math.log1p(-epsilon)
        log_one = math.log(a / epsilon) if a else -math.inf
        log_terms.append((log_zero, log_one))

    def wealth(n, j):
        return math.fsum(math.exp((n-j)*z + (j*o if j else 0))
                         for z, o in log_terms) / len(grid)

    smallest_margin = math.inf
    for n, j in bounds.items():
        above_j = wealth(n, j+1)
        assert above_j < THRESHOLD
        smallest_margin = min(smallest_margin, THRESHOLD - above_j)
        if j >= 0:
            at_j = wealth(n, j)
            assert at_j >= THRESHOLD
            smallest_margin = min(smallest_margin, at_j - THRESHOLD)
    return smallest_margin


def first_hit_counts(bounds):
    max_j = max(bounds.values())
    alive = [1] + [0] * max_j
    hits = []
    for n in range(1, HORIZONS[-1] + 1):
        for j in range(min(n, max_j), 0, -1):
            alive[j] += alive[j-1]
        if n in bounds:
            for j in range(bounds[n] + 1):
                if alive[j]:
                    hits.append((n, j, alive[j]))
                    alive[j] = 0
    return hits


def verify_hit_counts(bounds, hits):
    previous = -1
    independent = []
    for n, boundary in bounds.items():
        current = []
        for j in range(previous + 1, boundary + 1):
            earlier_crossings = sum(count * math.comb(n-i, j-k)
                                    for i, k, count in independent
                                    if 0 <= j-k <= n-i)
            first = math.comb(n, j) - earlier_crossings
            assert first >= 0
            if first:
                current.append((n, j, first))
        independent.extend(current)
        previous = boundary
    assert independent == hits


def exact_metrics(q, horizon, hits):
    a, d = q.numerator, q.denominator
    b = d - a
    assert b > 0
    previous_n = previous_j = 0
    path_numerator = 1
    total = weighted_time = 0
    for n, j, count in hits:
        if n > horizon:
            break
        delta_n, delta_j = n - previous_n, j - previous_j
        assert delta_j >= 0
        zeros = delta_n - delta_j
        if zeros < 0:
            path_numerator //= b**(-zeros)
        else:
            path_numerator *= b**zeros
        path_numerator *= a**delta_j
        weight = path_numerator * count
        denominator_growth = d**delta_n
        total = total * denominator_growth + weight
        weighted_time = weighted_time * denominator_growth + n * weight
        previous_n, previous_j = n, j

    denominator = d**previous_n
    assert 0 <= total <= denominator
    with localcontext() as ctx:
        ctx.prec = 45
        probability = Decimal(total) / Decimal(denominator)
        mean = Decimal(weighted_time + horizon * (denominator - total)) / Decimal(denominator)
    return probability, mean


def drift(x, q):
    epsilon = float(EPSILON)
    a = x / 2000
    log_zero = math.log1p(-a) - math.log1p(-epsilon)
    if q == 0:
        return log_zero
    if a == 0:
        return -math.inf
    return (1-q) * log_zero + q * math.log(a / epsilon)


def conditions():
    for k in range(9):
        yield "withheld", k, Fraction(0), Fraction(k, 566)
    for q in ("0.0098", "0.01", "0.01001", "0.0125"):
        yield "gold", "", Fraction(q), Fraction(q)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def compare_original(rows):
    select = {(r["control"], str(r["score_one_fraction"])): r for r in rows
              if r["grid"] == "original3" and r["horizon"] == HORIZONS[0]}
    figure_diff = []
    for row in read_csv(FIGURE):
        fresh = select["withheld", str(Fraction(int(row["k"]), 566))]
        figure_diff.append(abs(Decimal(row["percent"]) - 100 * fresh["p_cross"]))
    assert len(figure_diff) == 9 and max(figure_diff) <= Decimal("0.00000000005")
    comparisons = []
    for row in read_csv(OLD_GRID):
        control = "withheld" if row["population"] == "eight" else "gold"
        key = (control, row["potential_new_mass_fraction"])
        if key in select:
            assert Decimal(row["p_declare"]) == select[key]["p_cross"]
            assert Decimal(row["mean_capped_draws"]) == select[key]["mean_capped_draws"]
            comparisons.append(key)
    assert len(comparisons) == 11
    return {"reproduced_figure_points": len(figure_diff),
            "largest_error_in_rounded_figure_percentage_points": str(max(figure_diff)),
            "identical_45_digit_probability_and_mean_pairs": len(comparisons)}


def run():
    rows = []
    audit = {}
    for name, grid in GRIDS.items():
        bounds = inspection_boundaries(grid)
        margin = verify_boundaries(grid, bounds)
        hits = first_hit_counts(bounds)
        verify_hit_counts(bounds, hits)
        audit[name] = {
            "exact_boundaries_checked": len(bounds),
            "smallest_direct_wealth_margin_from_200": margin,
            "independently_verified_first_crossing_states": len(hits),
            "all_zero_first_crossing_draw": hits[0][0],
            "last_crossing_boundary_by_horizon": {h: bounds[h] for h in HORIZONS},
        }
        for control, k, p, q in conditions():
            best = max(grid, key=lambda x: drift(x, float(q)))
            for h in HORIZONS:
                prob, mean = exact_metrics(q, h, hits)
                if p >= EPSILON or q >= EPSILON:
                    assert prob <= Decimal("0.005")
                rows.append({
                    "grid": name, "horizon": h, "control": control, "withheld_rows": k,
                    "true_missing_fraction": str(p), "score_one_fraction": str(q),
                    "p_cross": prob, "p_correct_declare": prob if p <= EPSILON else 0,
                    "p_false_declare": prob if p > EPSILON else 0, "mean_capped_draws": mean,
                    "best_drift_account": best / 2000,
                    "max_expected_log_increment": format(drift(best, float(q)), ".15g"),
                })
    audit["original_comparison"] = compare_original(rows)
    audit["sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (FIGURE, OLD_GRID)}
    with (HERE / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} scores, 3,750 exact boundaries, and all first-crossing counts verified.")


if __name__ == "__main__":
    run()
