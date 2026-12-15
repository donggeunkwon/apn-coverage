import json
from collections import Counter, defaultdict

import numpy as np

from common import (ARMS, CENSUS, DEADLINE, GROWING, HERE, HORIZON, HOSTS, LIVE, PRIMARY_BUDGETS,
                    REFERENCE_CLASSES, TRIALS, check_manifest, require, rows, sha256_file, write_csv)
from replay import check_witness, deep_ledger, load_bank, load_runs, replay_profile
from stats import (clopper_pearson, mcnemar_exact, newcombe_paired, newcombe_unpaired, r3_conservative,
                   tango)

GRID = np.array([250_000_000 + k * 1_000_000 for k in range(2751)], dtype=np.int64)
SITES = ("both", 1, 2)
OUTCOMES = ("correct", "rare", "joint", "false")


def ms(ns):
    return ns / 1e6


def site_runs(runs, site, arm):
    hosts = HOSTS if site == "both" else (site,)
    return [runs[h, t, arm] for h in hosts for t in range(TRIALS)]


def check_recorded(runs, checks):
    n = 0
    for h in HOSTS:
        for e in rows(LIVE / f"server{h}_endpoints.csv"):
            run = runs[h, int(e["trial"]), int(e["ms"])]
            mine = run.endpoint(int(e["limit_ns"]))
            require((mine["reason"], mine["draws"], mine["charged_ns"], mine["actual_ns"]) ==
                    (e["reason"], int(e["draws"]), int(e["charged_ns"]), int(e["actual_ns"])),
                    ("host endpoint", h, e["trial"], e["ms"], e["limit_ns"]))
            n += 1
    for a in rows(LIVE / "audit/endpoints.csv"):
        run = runs[int(a["host"]), int(a["trial"]), int(a["ms"])]
        mine = run.outcome(int(a["limit_ns"]))
        k = mine["draws"] - 1
        require((mine["reason"], mine["draws"], mine["correct"], mine["false"], mine["joint"],
                 mine["missing_rows"], mine["rare_unseen"], int(run.prior_d[k])) ==
                (a["reason"], int(a["draws"]), int(a["correct"]), int(a["false"]), int(a["joint"]),
                 int(a["missing_rows"]), int(a["rare_unseen"]), int(a["earlier_D"])),
                ("audit endpoint", a["host"], a["trial"], a["ms"], a["limit_ns"]))
        n += 1
    checks["endpoint_rows_matched"] = n


def outcome_matrix(run):
    admitted = np.searchsorted(run.elapsed, GRID, side="right")
    code = np.full(len(GRID), 2)
    draws = admitted.copy()
    charged = GRID.astype(float)
    if run.crossing:
        hit = GRID >= run.cross_ns
        code[hit] = 0
        draws[hit] = run.crossing
        charged[hit] = run.cross_ns
    else:
        done = GRID >= run.elapsed[-1]
        code[done] = 1
        draws[done] = HORIZON
        charged[done] = run.elapsed[-1]
    return code, draws, charged


def budget_curve(runs):
    cache = {key: outcome_matrix(run) for key, run in runs.items()}
    records = []
    for site in SITES:
        hosts = HOSTS if site == "both" else (site,)
        cols = {}
        for arm in ARMS:
            keys = [(h, t, arm) for h in hosts for t in range(TRIALS)]
            code = np.array([cache[k][0] for k in keys])
            declared = code == 0
            for name in OUTCOMES:
                flag = np.array([getattr(runs[k], name) for k in keys])[:, None]
                cols[name, arm] = (declared & (flag == 1)).sum(axis=0)
            cols["cpu", arm] = (code == 2).sum(axis=0)
            cols["horizon", arm] = (code == 1).sum(axis=0)
            cols["draws", arm] = np.array([cache[k][1] for k in keys]).mean(axis=0)
            cols["charged", arm] = np.array([cache[k][2] for k in keys]).mean(axis=0) / 1e6
            cols["ok", arm] = declared & np.array([runs[k].correct for k in keys])[:, None].astype(bool)
        a8, a32 = cols["ok", 8], cols["ok", 32]
        both, only32, only8 = (a8 & a32).sum(0), (a32 & ~a8).sum(0), (a8 & ~a32).sum(0)
        neither = (~a8 & ~a32).sum(0)
        for j, b in enumerate(GRID):
            rec = dict(budget_s=f"{b / 1e9:.3f}", site=site, pairs=len(hosts) * TRIALS)
            for name in ("correct", "rare", "joint", "false"):
                for arm in ARMS:
                    rec[f"{name}_{arm}ms"] = int(cols[name, arm][j])
            for arm in ARMS:
                rec[f"abstain_cpu_{arm}ms"] = int(cols["cpu", arm][j])
                rec[f"abstain_draw_cap_{arm}ms"] = int(cols["horizon", arm][j])
            for arm in ARMS:
                rec[f"mean_admitted_draws_{arm}ms"] = round(float(cols["draws", arm][j]), 4)
                rec[f"mean_charged_cpu_ms_{arm}ms"] = round(float(cols["charged", arm][j]), 6)
            rec.update(correct_both=int(both[j]), correct_only_32ms=int(only32[j]),
                       correct_only_8ms=int(only8[j]), correct_neither=int(neither[j]))
            records.append(rec)
    return records


def step_points(runs):
    out = {}
    for arm in ARMS:
        group = site_runs(runs, "both", arm)
        cross = sorted(r.cross_ns for r in group if r.crossing)
        correct = sorted(r.cross_ns for r in group if r.crossing and r.correct)
        final_any = max(r.elapsed[-1] for r in group)
        out[arm] = dict(declarations=len(cross), correct=len(correct), false=sum(r.false for r in group),
                        first_correct_ns=correct[0] if correct else None,
                        last_correct_ns=correct[-1] if correct else None,
                        last_trajectory_end_ns=int(final_any),
                        rare=sum(r.rare for r in group), joint=sum(r.joint for r in group),
                        correct_cpu_ns=correct)
    c8, c32 = out[8]["correct_cpu_ns"], out[32]["correct_cpu_ns"]
    points = sorted(set(c8) | set(c32))
    f = lambda xs, b: sum(x <= b for x in xs)
    lead32 = next((b for b in points if f(c32, b) > f(c8, b)), None)
    tie_from = next((b for b in points if b >= c8[0] and f(c32, b) >= f(c8, b)), None)
    out["crossover"] = dict(first_budget_32ms_ties_or_leads_ns=tie_from, first_budget_32ms_leads_ns=lead32,
                            final_8ms=f(c8, 10**12), final_32ms=f(c32, 10**12))
    return out


def paired_tests(runs):
    records = []
    for budget in PRIMARY_BUDGETS:
        outs = {k: run.outcome(budget) for k, run in runs.items()}
        for outcome in OUTCOMES:
            for site in SITES:
                hosts = HOSTS if site == "both" else (site,)
                pairs = [(outs[h, t, 8][outcome], outs[h, t, 32][outcome]) for h in hosts for t in range(TRIALS)]
                n = len(pairs)
                a = sum(x and y for x, y in pairs)
                b = sum(y and not x for x, y in pairs)
                c = sum(x and not y for x, y in pairs)
                d = n - a - b - c
                p_exact, p_mid = mcnemar_exact(b, c)
                nc = newcombe_paired(a, b, c, d)
                nc_plain = newcombe_paired(a, b, c, d, adjusted=False)
                tg = tango(b, c, n)
                share = clopper_pearson(b, b + c) if b + c else (None, None)
                strata = [(sum(outs[h, t, 32][outcome] and not outs[h, t, 8][outcome] for t in range(TRIALS)),
                           sum(outs[h, t, 8][outcome] and not outs[h, t, 32][outcome] for t in range(TRIALS)),
                           TRIALS) for h in hosts]
                r3 = r3_conservative(strata)
                unpaired = newcombe_unpaired(a + b, n, a + c, n)
                pct = lambda x: None if x is None else round(100 * x, 2)
                records.append(dict(
                    budget_s=budget / 1e9, outcome=outcome, site=site, pairs=n,
                    count_8ms=a + c, count_32ms=a + b, both=a, only_32ms=b, only_8ms=c, neither=d,
                    diff_pp_32_minus_8=round(100 * (b - c) / n, 4),
                    mcnemar_exact_p=p_exact, mcnemar_midp=p_mid,
                    newcombe10_lo_pp=pct(nc[0]), newcombe10_hi_pp=pct(nc[1]),
                    newcombe10_plainphi_lo_pp=pct(nc_plain[0]), newcombe10_plainphi_hi_pp=pct(nc_plain[1]),
                    tango_lo_pp=pct(tg[0]), tango_hi_pp=pct(tg[1]),
                    discordant_share_32ms=round(b / (b + c), 4) if b + c else None,
                    discordant_share_cp_lo=round(share[0], 4) if share[0] is not None else None,
                    discordant_share_cp_hi=round(share[1], 4) if share[1] is not None else None,
                    r3_conservative_lo_pp=pct(r3[0]), r3_conservative_hi_pp=pct(r3[1]),
                    unpaired_newcombe_lo_pp=pct(unpaired[0]), unpaired_newcombe_hi_pp=pct(unpaired[1])))
    return records


def check_against_archived_pairs(paired, checks):
    mine = {(r["site"] if r["site"] == "both" else str(r["site"]), int(r["budget_s"] * 1e9), r["outcome"]): r
            for r in paired}
    n = 0
    for a in rows(LIVE / "audit/paired.csv"):
        if a["outcome"] == "joint_singleton":
            continue
        m = mine[a["site"], int(a["limit_ns"]), a["outcome"]]
        require((m["only_32ms"], m["only_8ms"], m["both"], m["neither"]) ==
                tuple(int(a[k]) for k in ("only_32ms", "only_8ms", "both", "neither")), "archived paired cells")
        require(abs(m["diff_pp_32_minus_8"] - float(a["diff_pp"])) < 1e-9, "archived paired difference")
        require(abs(m["r3_conservative_lo_pp"] - round(float(a["lower95_pp"]), 2)) < 1e-9 and
                abs(m["r3_conservative_hi_pp"] - round(float(a["upper95_pp"]), 2)) < 1e-9, "archived r3 interval")
        require(abs(m["mcnemar_exact_p"] - float(a["exact_sign_p"])) < 1e-12, "archived sign test")
        n += 1
    checks["archived_paired_rows_matched"] = n


def quantiles(values):
    v = np.asarray(values, dtype=float)
    q = np.quantile(v, [0, .1, .25, .5, .75, .9, 1]) if len(v) else [None] * 7
    return dict(n=len(v), min=q[0], q10=q[1], q25=q[2], median=q[3], q75=q[4], q90=q[5], max=q[6])


def first_visit_work(run, upto):
    acts, work = run.action[:upto], run.work[:upto]
    return {a: int(work[acts == a].sum()) for a in ("W", "N", "D", "U")}


def cpu_distribution(runs):
    records = []
    for arm in ARMS:
        for site in SITES:
            group = site_runs(runs, site, arm)
            declared = [r for r in group if r.crossing]
            horizon = [r for r in group if not r.crossing]
            series = {
                "cpu_at_declaration_ms": [ms(r.cross_ns) for r in declared],
                "draws_at_declaration": [r.crossing for r in declared],
                "distinct_tables_at_declaration": [int(r.distinct_after[r.crossing - 1]) for r in declared],
                "first_visit_cpu_at_declaration_ms": [ms(sum(first_visit_work(r, r.crossing).values()))
                                                      for r in declared],
                "cpu_at_draw_cap_ms (abstentions)": [ms(int(r.elapsed[-1])) for r in horizon],
                "distinct_tables_at_draw_cap (abstentions)": [int(r.distinct_after[-1]) for r in horizon],
            }
            for name, values in series.items():
                q = quantiles(values)
                records.append(dict(candidate_ms=arm, site=site, quantity=name,
                                    **{k: (round(float(v), 3) if v is not None and k != "n" else v)
                                       for k, v in q.items()}))
    return records


def table_category(labels):
    status = {int(r["blind_index"]): r["status"] for r in rows(CENSUS / "candidates.csv") if r["cap"] == "16384"}
    return {i: ("outside" if labels[i] not in REFERENCE_CLASSES else ("hard" if status[i] == "U" else "easy"))
            for i in range(216)}


def first_visit_share(runs, category):
    records = []
    for arm in ARMS:
        group = site_runs(runs, "both", arm)
        for label, budget in (("0.75 s", PRIMARY_BUDGETS[0]), ("1.50 s", PRIMARY_BUDGETS[1]), ("no budget", None)):
            acc = defaultdict(list)
            for r in group:
                if budget is None:
                    upto = r.length
                    charged = int(r.elapsed[-1])
                    inflight = 0
                else:
                    e = r.endpoint(budget)
                    upto, charged = e["draws"], e["charged_ns"]
                    inflight = charged - int(r.elapsed[upto - 1]) if e["reason"] == "cpu" else 0
                byact = first_visit_work(r, upto)
                total = sum(byact.values())
                firsts = r.action[:upto] != "R"
                cats = Counter()
                for i, w, f in zip(r.row[:upto], r.work[:upto], firsts):
                    if f:
                        cats[category[int(i)]] += int(w)
                acc["charged"].append(charged)
                acc["index"].append(r.index_ns)
                acc["first"].append(total)
                for a in ("W", "N", "D", "U"):
                    acc[a].append(byact[a])
                for c in ("easy", "hard", "outside"):
                    acc[c].append(cats[c])
                acc["other"].append(charged - inflight - r.index_ns - total)
                acc["inflight"].append(inflight)
                acc["visits"].append(int(firsts.sum()))
                acc["draws"].append(upto)
                acc["d_count"].append(int((r.action[:upto] == "D").sum()))
            mean = {k: float(np.mean(v)) for k, v in acc.items()}
            records.append(dict(
                candidate_ms=arm, endpoint=label, runs=len(group),
                mean_admitted_draws=round(mean["draws"], 3), mean_first_visits=round(mean["visits"], 3),
                mean_charged_cpu_ms=round(ms(mean["charged"]), 3), mean_index_ms=round(ms(mean["index"]), 3),
                mean_first_visit_cpu_ms=round(ms(mean["first"]), 3),
                mean_W_ms=round(ms(mean["W"]), 3), mean_N_ms=round(ms(mean["N"]), 3),
                mean_D_timeout_ms=round(ms(mean["D"]), 3), mean_U_ms=round(ms(mean["U"]), 3),
                mean_easy_known_ms=round(ms(mean["easy"]), 3), mean_hard_known_ms=round(ms(mean["hard"]), 3),
                mean_outside_ms=round(ms(mean["outside"]), 3),
                mean_other_ms=round(ms(mean["other"]), 3), mean_inflight_excluded_ms=round(ms(mean["inflight"]), 3),
                mean_timeouts=round(mean["d_count"], 4),
                share_first_visit_of_charged=round(sum(acc["first"]) / sum(acc["charged"]), 4),
                share_timeouts_of_charged=round(sum(acc["D"]) / sum(acc["charged"]), 4),
                share_first_visit_of_budget=(round(sum(acc["first"]) / (len(group) * budget), 4)
                                             if budget else None),
                share_budget_unused=(round(1 - sum(acc["charged"]) / (len(group) * budget), 4)
                                     if budget else None)))
    return records


def isolated_profile(host, arm):
    out = {}
    for r in rows(DEADLINE / f"server{host}_pass1.csv"):
        timely = int(r["row_cpu_ns"]) <= arm * 1_000_000
        out[int(r["blind_index"])] = ((r["status"], int(r["ref_index"])) if timely else ("U", -1))
    require(len(out) == 216, "isolated profile coverage")
    return out


def deep_replay(runs, streams, bank, ledger, checks):
    tables, labels, refs, weights = bank
    total = sum(weights.values())
    deep_status = {i: (v[0], v[1]) for i, v in ledger.items()}
    for i, (status, ref, a, b, c, c0) in ledger.items():
        if status == "W":
            check_witness(tables[i], refs[ref], a, b, c, c0)
    checks["deep_ledger_witnesses_checked"] = sum(v[0] == "W" for v in ledger.values())
    same = {h: isolated_profile(h, 32) == deep_status for h in HOSTS}
    checks["isolated_32ms_profile_equals_deep_ledger"] = same
    archived = {(int(r["host"]), int(r["trial"]), int(r["ms"])): r
                for r in rows(LIVE / "profile-comparison/paths.csv")}
    first_calls = Counter()
    disagreements = Counter()
    for (h, t, arm), run in runs.items():
        profile = isolated_profile(h, arm)
        n = run.endpoint(PRIMARY_BUDGETS[1])["draws"]
        first, _ = replay_profile(run.row[:n], profile.get, gate_limit=n)
        a = archived[h, t, arm]
        require(int(a["admitted"]) == n and int(a["frozen_first"]) == first and
                int(a["live_first"]) == (run.crossing if run.crossing and run.crossing <= n else 0),
                ("frozen profile replay", h, t, arm))
        firsts = run.action[:n] != "R"
        first_calls[arm] += int(firsts.sum())
        for i, act in zip(run.row[:n][firsts], run.action[:n][firsts]):
            predicted = profile[int(i)][0]
            observed = "U" if act in ("D", "U") else act
            disagreements[arm] += int(predicted != observed)
    checks["frozen_profile_runs_matched"] = len(runs)
    checks["first_calls_at_1.50s"] = dict(first_calls)
    checks["first_call_disagreements_with_isolated_profile"] = dict(disagreements)
    records = []
    for h in HOSTS:
        for t in range(TRIALS):
            seq = streams[h, t]
            first, gate = replay_profile(seq, deep_status.get)
            upto = first or HORIZON
            visited = {labels[int(i)] for i in seq[:upto]}
            missing = sum(w for k, w in weights.items() if k not in visited)
            correct = int(bool(first) and 100 * missing <= total)
            live = {arm: runs[h, t, arm].outcome(PRIMARY_BUDGETS[1]) for arm in ARMS}
            records.append(dict(host=h, trial=t, deep_crossing_draw=first, deep_correct=correct,
                                deep_false=int(bool(first) and not correct),
                                deep_rare=int(correct and 0 not in visited), deep_joint=0,
                                deep_missing_rows=missing, deep_active_updates=gate.n, deep_active_ones=gate.ones,
                                live8_correct_1p50=live[8]["correct"], live32_correct_1p50=live[32]["correct"],
                                live8_crossing_draw=runs[h, t, 8].crossing, live32_crossing_draw=runs[h, t, 32].crossing))
    return records


def section_checks(runs):
    out = {}
    b = PRIMARY_BUDGETS[1]
    for arm in ARMS:
        group = site_runs(runs, "both", arm)
        adm = rep = active = zr = ea0 = ones = 0
        singleton_joint = 0
        for r in group:
            e = r.endpoint(b)
            n = e["draws"]
            acts, ys = r.action[:n], r.y[:n]
            adm += n
            rep += int((acts == "R").sum())
            zero_run = 0
            for t in range(1, n + 1):
                act = t > 32 and zero_run >= 64
                y = ys[t - 1]
                if act:
                    active += 1
                    if y:
                        ones += 1
                    elif acts[t - 1] == "R":
                        zr += 1
                    else:
                        ea0 += 1
                zero_run = 0 if y else zero_run + 1
            if r.joint and r.crossing <= n:
                k = r.crossing
                d_rows = {int(i) for i, a in zip(r.row[:k - 1], acts[:k - 1]) if a == "D"}
                counts = Counter(int(i) for i in r.row[:k])
                singleton_joint += int(any(counts[i] == 1 for i in d_rows))
        out[arm] = dict(admitted=adm, repeats=rep, repeat_share=round(100 * rep / adm, 2), active=active,
                        active_repeat_zeros=zr, active_ea_zeros=ea0, active_ones=ones,
                        joint_with_singleton_timeout=singleton_joint,
                        mean_timeouts_1p50=round(np.mean([int((r.action[:r.endpoint(b)["draws"]] == "D").sum())
                                                          for r in group]), 6),
                        mean_actual_cpu_ms={str(x): round(np.mean([ms(r.endpoint(x)["actual_ns"]) for r in group]), 3)
                                            for x in PRIMARY_BUDGETS},
                        mean_admitted_draws={str(x): round(np.mean([r.endpoint(x)["draws"] for r in group]), 4)
                                             for x in PRIMARY_BUDGETS},
                        abstentions_reaching_draw_cap_by_0p75=sum(r.endpoint(PRIMARY_BUDGETS[0])["reason"] == "horizon"
                                                                  for r in group))
    return out


def main():
    manifest = check_manifest()
    checks = Counter()
    bank = load_bank()
    tables, labels, refs, weights = bank
    ledger = deep_ledger(labels)
    runs, streams = load_runs(bank, checks)
    checks = dict(checks)
    check_recorded(runs, checks)

    curve = budget_curve(runs)
    steps = step_points(runs)
    paired = paired_tests(runs)
    check_against_archived_pairs(paired, checks)
    cpu = cpu_distribution(runs)
    category = table_category(labels)
    share = first_visit_share(runs, category)
    deep = deep_replay(runs, streams, bank, ledger, checks)
    section = section_checks(runs)

    campaigns = []
    for (h, t, arm), r in sorted(runs.items()):
        e75, e150 = r.outcome(PRIMARY_BUDGETS[0]), r.outcome(PRIMARY_BUDGETS[1])
        campaigns.append(dict(
            host=h, trial=t, candidate_ms=arm, trajectory_end="crossing" if r.crossing else "draw_cap",
            crossing_draw=r.crossing or "", cpu_at_crossing_ms=round(ms(r.cross_ns), 6) if r.crossing else "",
            cpu_at_trajectory_end_ms=round(ms(int(r.elapsed[-1])), 6), correct=r.correct, false=r.false,
            rare=r.rare, joint=r.joint, distinct_tables_at_end=int(r.distinct_after[-1]),
            timeouts_at_end=int((r.action == "D").sum()), index_ms=round(ms(r.index_ns), 6),
            first_visit_cpu_ms=round(ms(sum(first_visit_work(r, r.length).values())), 6),
            reason_0p75=e75["reason"], draws_0p75=e75["draws"], correct_0p75=e75["correct"],
            reason_1p50=e150["reason"], draws_1p50=e150["draws"], correct_1p50=e150["correct"]))

    write_csv(HERE / "budget_curve.csv", curve)
    write_csv(HERE / "paired_tests.csv", paired)
    write_csv(HERE / "campaigns.csv", campaigns)
    write_csv(HERE / "cpu_at_declaration.csv", cpu)
    write_csv(HERE / "first_visit_cpu.csv", share)
    write_csv(HERE / "deep_replay.csv", deep)

    def at(site, budget_s):
        return next(r for r in curve if r["site"] == site and r["budget_s"] == budget_s)

    deep_pairs = {arm: Counter((r["deep_correct"], r[f"live{arm}_correct_1p50"]) for r in deep) for arm in ARMS}
    summary = dict(
        checks=checks,
        step_points={str(k): ({kk: vv for kk, vv in v.items() if kk != "correct_cpu_ns"} if k != "crossover" else v)
                     for k, v in steps.items()},
        correct_cpu_ns={str(arm): steps[arm]["correct_cpu_ns"] for arm in ARMS},
        selected_budgets={b: {k: v for k, v in at("both", b).items() if k not in ("site", "budget_s")}
                          for b in ("0.250", "0.497", "0.500", "0.510", "0.515", "0.516", "0.520", "0.750",
                                    "1.000", "1.380", "1.384", "1.385", "1.390", "1.392", "1.393", "1.395",
                                    "1.400", "1.420", "1.450", "1.456", "1.457", "1.460", "1.500", "2.000",
                                    "3.000")},
        section_4_3_checks={str(k): v for k, v in section.items()},
        deep_replay=dict(
            archived_full_stream_replay_of_these_64_streams=False,
            archived_related=["profile-comparison/paths.csv (frozen isolated profiles on live 1.50 s prefixes)",
                              "growing-witness/summary.csv (deep cap on 2,048 other streams)"],
            correct=sum(r["deep_correct"] for r in deep), false=sum(r["deep_false"] for r in deep),
            rare=sum(r["deep_rare"] for r in deep), joint=0,
            abstain=sum(not r["deep_crossing_draw"] for r in deep),
            paired_vs_live_1p50={f"{arm}ms": {"both": deep_pairs[arm][1, 1], "deep_only": deep_pairs[arm][1, 0],
                                              "live_only": deep_pairs[arm][0, 1], "neither": deep_pairs[arm][0, 0]}
                                 for arm in ARMS},
            growing_witness_archived={r["cap"]: {k: r[k] for k in ("campaigns", "correct", "false", "abstain",
                                                                   "correct_rare_unseen", "joint")}
                                      for r in rows(GROWING / "summary.csv")
                                      if (r["law"], r["gate"], r["budget"]) == ("rare", "quiet64", "2048")}),
        isolated_total_cpu_ms={f"{r['group']} pass {r['pass_id']}": float(r["total_candidate_ms"])
                               for r in rows(DEADLINE / "servers_timing.csv")},
        output_sha256={f: sha256_file(HERE / f) for f in ("budget_curve.csv", "paired_tests.csv", "campaigns.csv",
                                                          "cpu_at_declaration.csv", "first_visit_cpu.csv",
                                                          "deep_replay.csv")},
    )
    (HERE / "verification.json").write_text(json.dumps(summary, indent=2, default=int) + "\n", encoding="utf8")
    print(json.dumps({k: summary[k] for k in ("checks", "step_points", "deep_replay")}, indent=1, default=int))


if __name__ == "__main__":
    main()
