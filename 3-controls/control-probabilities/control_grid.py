import argparse
import csv
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "controls"))
import run_controls
from verify_results import one_draw_dp


def active_boundary():
    bounds = run_controls.boundaries()
    def exact_hit(n, k):
        if k < 0 or k > n:
            raise ValueError("invalid count")
        known = n - k
        total = (400**known if k == 0 else 0) + 399**known * 99**k + 398**known * 198**k
        return total >= 600 * 396**n

    for n, threshold in bounds.items():
        if threshold >= 0:
            assert exact_hit(n, threshold)
        assert not exact_hit(n, threshold + 1)
    return bounds


def exact_moments(p, bounds):
    horizon = run_controls.HORIZON
    a, d = p.numerator, p.denominator
    max_count = bounds[horizon]
    alive = [1] + [0] * max_count
    declarations = savings = 0
    for n in range(1, horizon + 1):
        for k in range(max_count, 0, -1):
            alive[k] = (d - a) * alive[k] + a * alive[k - 1]
        alive[0] *= d - a
        declarations *= d
        savings *= d
        if n in bounds:
            for k in range(bounds[n] + 1):
                declarations += alive[k]
                savings += (horizon - n) * alive[k]
                alive[k] = 0
    denominator = d**horizon
    with localcontext() as ctx:
        ctx.prec = 45
        declare = Decimal(declarations) / Decimal(denominator)
        mean = Decimal(horizon * denominator - savings) / Decimal(denominator)
    return declare, mean


def evaluate(population, withheld_count, p, bounds):
    prob, mean = exact_moments(p, bounds)
    coarse = run_controls.crossing_probability(float(p), bounds)
    prob2, mean2 = one_draw_dp(float(p))
    err_p = max(abs(float(prob) - v) for v in (prob2, coarse["finite_horizon_crossing"]))
    err_m = max(abs(float(mean) - v) for v in (mean2, coarse["capped_mean"]))
    assert err_p < 1e-12 and err_m < 1e-8
    true_p = p if population == "seven" else Fraction(0)
    valid = true_p <= Fraction(1, 100)
    return {
        "population": population, "withheld_certificates": withheld_count,
        "true_missing_mass_fraction": str(true_p), "potential_new_mass_fraction": str(p),
        "p_declare": prob, "p_correct_declare": prob if valid else 0,
        "p_false_declare": 0 if valid else prob, "p_abstain": format(1 - prob, ".20f"),
        "mean_capped_draws": mean,
        "naive_merge_p_correct": int(valid) if population == "seven" else "",
        "naive_merge_p_false": int(not valid) if population == "seven" else "",
        "max_absolute_crossing_diff_vs_two_binary64_recursions": f"{err_p:.9g}",
        "max_absolute_mean_draws_diff_vs_two_binary64_recursions": f"{err_m:.9g}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=HERE / "control_grid.csv")
    args = parser.parse_args()
    bounds = active_boundary()
    rows = [evaluate("eight", k, Fraction(k, 566), bounds) for k in range(9)]
    rows.extend(evaluate("seven", "", Fraction(s), bounds) for s in
                ("0.009", "0.01000", "0.01001", "0.01010", "0.011", "0.012", "0.015", "0.020"))
    with args.output.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} exact cases matched two existing recursions, {len(bounds)} exact boundaries")


if __name__ == "__main__":
    main()
