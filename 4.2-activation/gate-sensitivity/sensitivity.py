import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q09 = ROOT
TMP = ROOT / 'build/gate-sensitivity'
BANK = ROOT / 'data/qam/rare/oracle.u8'
BANK_SHA = '592a6370f111223c755dbc5aeb396c495bf8ca7a823ed6e5441054ed5e027069'
FACTORIAL_DIR = Q09 / '4.2-activation/mixtures'
LONG_DIR = Q09 / '4.2-activation/long-horizon'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FACT = load('gs_original_factorial', FACTORIAL_DIR / 'run.py')
LONG = load('gs_original_table3', LONG_DIR / 'run.py')

H = 8192
TRIALS = 2048
N_ROWS = 194770
GATES = (0, 16, 32, 64, 128, 256)
WARMUPS = (0, 32, 256)
CLOCKS = [(g, w) for g in GATES for w in WARMUPS]
INTERVALS = (1, 16, 64)
HORIZONS = (2048, 8192)
DEFAULT = (64, 32, 16)
METHODS = ('fixed3', 'fixed100', 'restart100')
POLICIES = ('defer', 'resolve')
MASTERS = {'A': 120313703, 'B': 121303751, 'S': 121313773}
CALIBRATION_MASTER = 121313779
HEDGE_CLOCKS = ((0, 256), (64, 32))
ALTS = np.array([0., .0025, .005])
STREAM_DIGESTS = {'A': ('01712478e435d81bbf1a9d091e2db93e187e31d48f33a3aa5edb1c517cace8ab', 3744, 128),
                  'B': ('7583012fbdb23563c9d0a8a22de682bbbe4ae53855cfac50c3615a10623d1dac', H, 64)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stress_counts(counts):
    big = 1 + int(np.argmax(counts[1:26]))
    assert big == 19 and counts[big] == 12793
    v = np.full(27, 2064, dtype=np.int64)
    v[0] = 34
    v[big] = N_ROWS - (v.sum() - v[big])
    assert v.sum() == N_ROWS and v[big] == 143136
    return v


def generate(name, master, trials, bank, counts):
    seeds = [FACT.seed_for(master, i) for i in range(trials)]
    if name != 'S':
        return np.stack([np.random.Generator(np.random.PCG64(s)).integers(0, N_ROWS, size=H, dtype=np.uint32)
                         for s in seeds]), seeds
    virtual = stress_counts(counts)
    cumulative = np.cumsum(virtual)
    order = np.argsort(bank, kind='stable')
    sizes = np.bincount(bank, minlength=27).astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    rows = np.empty((trials, H), dtype=np.uint32)
    for i, s in enumerate(seeds):
        rng = np.random.Generator(np.random.PCG64(s))
        u = rng.integers(0, N_ROWS, size=H, dtype=np.uint32)
        cls = np.searchsorted(cumulative, u, side='right')
        within = rng.integers(0, sizes[cls])
        rows[i] = order[offsets[cls] + within]
        assert np.array_equal(bank[rows[i]], cls)
    return rows, seeds


def law_mass(name, counts):
    return stress_counts(counts) if name == 'S' else counts.astype(np.int64)


def first_visits(labels):
    first = np.full((len(labels), 27), H + 1, dtype=np.int32)
    for i, seq in enumerate(labels):
        ids, ix = np.unique(seq, return_index=True)
        first[i, ids] = ix + 1
    return first


def clock_mask(y, gate, warmup):
    t = np.arange(1, y.shape[1] + 1)
    mask = np.broadcast_to(t > warmup, y.shape)
    if gate == 0:
        return mask.copy()
    prev = np.zeros(y.shape, dtype=np.int32)
    prev[:, 1:] = np.maximum.accumulate(np.where(y[:, :-1], t[:-1], 0), axis=1)
    return mask & (t - 1 - prev >= gate)


def cutoff_tables():
    FACT.H = H
    return {'fixed3': FACT.fixed_cutoff((1 - FACT.ALTS) / .99, FACT.ALTS / .01),
            'fixed100': FACT.fixed_cutoff(1 + .01 * FACT.MIDPOINTS, 1 - .99 * FACT.MIDPOINTS)}


def counts_on_clock(y, mask):
    ages = np.cumsum(mask, axis=1, dtype=np.int32)
    ones = np.cumsum(y.astype(bool) & mask, axis=1, dtype=np.int32)
    return ages, ones


def first_crossings(passed):
    out = {}
    for k in INTERVALS:
        sub = passed[:, k - 1::k]
        times = np.arange(k, H + 1, k)
        out[k] = np.where(sub.any(axis=1), times[sub.argmax(axis=1)], 0).astype(np.int32)
    return out


def fixed3_log_terms(ages, ones):
    zero = np.log((1 - ALTS) / .99)
    one = np.log(ALTS[1:] / .01)
    total = np.where(ones == 0, np.exp(ages * zero[0]), 0.)
    for j in (1, 2):
        total = total + np.exp((ages - ones) * zero[j] + ones * one[j - 1])
    return total


def restart_crossings(executable, y, tag, clocks):
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / f'scores_{tag}.bin'
    out = TMP / f'restart_{tag}.csv'
    path.write_bytes(np.ascontiguousarray(y, dtype=np.uint8).tobytes())
    spec = ','.join(f'{g}:{w}' for g, w in clocks)
    subprocess.run([str(executable), str(path), str(len(y)), str(H), spec, str(os.cpu_count() or 4), str(out)],
                   check=True)
    table = np.loadtxt(out, delimiter=',', skiprows=1, dtype=np.int64, ndmin=2)
    assert len(table) == len(y) * len(clocks)
    result = {}
    for c, (g, w) in enumerate(clocks):
        part = table[c::len(clocks)]
        assert (part[:, 0] == np.arange(len(y))).all() and (part[:, 1] == g).all() and (part[:, 2] == w).all()
        result[g, w] = {k: part[:, 3 + i].astype(np.int32) for i, k in enumerate(INTERVALS)}
    path.unlink()
    return result


def compile_restart():
    TMP.mkdir(parents=True, exist_ok=True)
    exe = TMP / ('restart_grid' + ('.exe' if os.name == 'nt' else ''))
    flags = ['-static'] if os.name == 'nt' else ['-pthread']
    subprocess.run(['g++', '-std=c++20', '-O2', '-ffp-contract=off', *flags, str(HERE / 'restart_grid.cpp'),
                    '-o', str(exe)], check=True)
    return exe


def analyse(name, master, trials, bank, counts, tables, executable, clocks_needed=None, policies=POLICIES):
    start = time.time()
    rows, seeds = generate(name, master, trials, bank, counts)
    labels = bank[rows]
    first = first_visits(labels)
    t = np.arange(1, H + 1)
    discovery = np.take_along_axis(first, labels.astype(np.intp), axis=1) == t
    FACT.H = H
    grid = clocks_needed is None
    clocks = CLOCKS if grid else clocks_needed
    data = dict(rows=rows, seeds=seeds, labels=labels, first=first, policies={})
    for policy in policies:
        y, unresolved = FACT.scores(rows, labels, policy)
        assert (y[discovery] == 1).all()
        np.testing.assert_array_equal(clock_mask(y, 64, 32), FACT.gate_mask(y))
        crossings, mechanism, active_counts = {}, {}, {}
        for g, w in clocks:
            mask = clock_mask(y, g, w)
            ages, ones = counts_on_clock(y, mask)
            for method in ('fixed3', 'fixed100'):
                crossings[method, g, w] = first_crossings(ones <= tables[method][ages])
            if not grid:
                continue
            if (g, w) in HEDGE_CLOCKS:
                active_counts[g, w] = (ages, ones)
            disc = np.cumsum(mask & discovery, axis=1, dtype=np.int32)
            for cap in HORIZONS:
                mechanism[g, w, cap] = dict(
                    active=float(ages[:, cap - 1].mean()), active_ones=float(ones[:, cap - 1].mean()),
                    active_discovery_ones=float(disc[:, cap - 1].mean()),
                    active_verification_ones=float((ones[:, cap - 1] - disc[:, cap - 1]).mean()),
                    raw_ones=float(y[:, :cap].sum(axis=1).mean()),
                    raw_discovery_ones=float(discovery[:, :cap].sum(axis=1).mean()))
        if grid:
            value = sum(fixed3_log_terms(*active_counts[c]) for c in HEDGE_CLOCKS) / 6
            crossings['hedge', None, None] = first_crossings(value >= 200)
            del active_counts
        restart = restart_crossings(executable, y, f'{name}_{policy}', clocks)
        for g, w in clocks:
            crossings['restart100', g, w] = restart[g, w]
        u_first = np.where(unresolved.any(axis=1), unresolved.argmax(axis=1) + 1, 0).astype(np.int32)
        data['policies'][policy] = dict(y=y, unresolved=unresolved, first_unresolved=u_first,
                                        crossings=crossings, mechanism=mechanism)
    print(f'set {name}: {trials} streams analysed in {time.time() - start:.1f}s', flush=True)
    return data


def read_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def same_value(archived, ours):
    if isinstance(ours, float):
        return float(archived) == ours
    return str(archived) == str(ours)


def reproduce_table3(data, counts):
    cap = 3744
    records = []
    for policy in ('resolve', 'defer'):
        part = data['policies'][policy]
        for method in FACT.METHODS:
            for gate, (g, w) in (('all', (0, 0)), ('quiet64', (64, 32))):
                hits = part['crossings'][method, g, w][16]
                hits = np.where((hits > 0) & (hits <= cap), hits, 0)
                ends = np.where(hits > 0, hits, cap)
                missing = ((data['first'] > ends[:, None]) * counts).sum(axis=1)
                pending = np.cumsum(part['unresolved'], axis=1)[np.arange(len(ends)), ends - 1]
                for i in range(len(hits)):
                    records.append(dict(law='reweighted', policy=policy, trial=i, method=method, gate=gate,
                                        first_hit=int(hits[i]), missing_rows=int(missing[i]), population=N_ROWS,
                                        unresolved=int(pending[i])))
    archived = [r for r in read_csv(FACTORIAL_DIR / 'campaigns.csv.gz') if r['law'] == 'reweighted']
    key = lambda r: (r['policy'], r['method'], r['gate'], int(r['trial']))
    ours = {key(r): r for r in records}
    assert len(ours) == len(archived) == 2 * 3 * 2 * TRIALS
    per_trial = all(all(same_value(a[f], ours[key(a)][f]) for f in a) for a in archived)
    summary, contrasts = FACT.summarize(records)
    saved = {(r['policy'], r['method'], r['gate'], r['horizon']): r
             for r in read_csv(FACTORIAL_DIR / 'summary.csv') if r['law'] == 'reweighted'}
    summary_ok = len(summary) == len(saved) and all(
        all(same_value(saved[(s['policy'], s['method'], s['gate'], str(s['horizon']))][f], s[f]) for f in s)
        for s in summary)
    saved_pairs = {r['contrast']: r for r in read_csv(FACTORIAL_DIR / 'paired.csv')}
    paired_ok = len(contrasts) == len(saved_pairs) and all(
        all(same_value(saved_pairs[c['contrast']][f], c[f]) for f in c) for c in contrasts)
    table = {(s['gate'], s['method']): s['correct'] for s in summary
             if s['policy'] == 'defer' and s['horizon'] == 2048}
    primary = next(c for c in contrasts if c['contrast'] == 'fixed3_minus_restart100_quiet64')
    return dict(per_trial_equal=per_trial, summary_equal=summary_ok, paired_equal=paired_ok,
                table3_all=[table['all', m] for m in FACT.METHODS],
                table3_quiet64=[table['quiet64', m] for m in FACT.METHODS],
                fixed3_minus_restart100_quiet64_pp=[primary['estimate_pp'], primary['low95_pp'], primary['high95_pp']])


def reproduce_long(data, counts):
    part = data['policies']['defer']
    records = []
    for method in LONG.METHODS:
        for clock, (g, w) in (('all', (0, 0)), ('warm256', (0, 256)), ('quiet64', (64, 32))):
            hits = part['crossings'][method, g, w][16]
            ends = np.where(hits > 0, hits, H)
            missing = ((data['first'] > ends[:, None]) * counts).sum(axis=1)
            pending = np.cumsum(part['unresolved'], axis=1)[np.arange(len(ends)), ends - 1]
            for i in range(len(hits)):
                records.append(dict(trial=i, method=method, clock=clock, first_hit=int(hits[i]),
                                    missing_at_stop_or_horizon=int(missing[i]), unresolved=int(pending[i])))
    archived = read_csv(LONG_DIR / 'campaigns.csv.gz')
    key = lambda r: (r['method'], r['clock'], int(r['trial']))
    ours = {key(r): r for r in records}
    assert len(ours) == len(archived) == 9 * TRIALS
    per_trial = all(all(same_value(a[f], ours[key(a)][f]) for f in a) for a in archived)
    summary, paired = LONG.summarize(records)
    saved = read_csv(LONG_DIR / 'summary.csv')
    summary_ok = len(saved) == len(summary) and all(
        all(same_value(a[f], b[f]) for f in a) for a, b in zip(saved, summary))
    saved_pairs = read_csv(LONG_DIR / 'paired.csv')
    paired_ok = len(saved_pairs) == len(paired) and all(
        all(same_value(a[f], b[f]) for f in a) for a, b in zip(saved_pairs, paired))
    get = lambda cap, clock: [next(s['correct'] for s in summary if s['horizon'] == cap and s['clock'] == clock
                                   and s['method'] == m) for m in LONG.METHODS]
    contrast = next(p for p in paired if p['horizon'] == H and p['clock'] == 'all')
    return dict(per_trial_equal=per_trial, summary_equal=summary_ok, paired_equal=paired_ok,
                all_8192=get(H, 'all'), warm256_2048=get(2048, 'warm256'), quiet64_2048=get(2048, 'quiet64'),
                quiet64_8192=get(H, 'quiet64'),
                all_8192_fixed3_minus_restart100_pp=[contrast['fixed3_minus_restart100_pp'],
                                                     contrast['paired_pct_low95_pp'], contrast['paired_pct_high95_pp']])


def cp_interval(x, n, confidence):
    a = 1 - confidence
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def cp_upper(x, n, confidence):
    return 1.0 if x == n else float(beta.ppf(confidence, x + 1, n - x))


def grade(t, cap, first, mass, first_unresolved):
    declared = (t > 0) & (t <= cap)
    ends = np.where(declared, t, cap)
    missing = ((first > ends[:, None]) * mass).sum(axis=1)
    correct = declared & (100 * missing <= N_ROWS)
    rare = correct & (first[:, 0] > ends)
    joint = rare & (first_unresolved > 0) & (first_unresolved <= ends)
    return declared, correct, rare, joint, ends


def cell_rows(name, data, mass):
    out, per_set = [], 0
    for policy, part in data['policies'].items():
        crossings = part['crossings']
        keys = [k for k in crossings if k[0] != 'hedge'] + [k for k in crossings if k[0] == 'hedge']
        for key in keys:
            method, g, w = key
            for k in INTERVALS:
                for cap in HORIZONS:
                    t = crossings[key][k]
                    declared, correct, rare, joint, ends = grade(t, cap, data['first'], mass, part['first_unresolved'])
                    base_key = (method, *DEFAULT[:2]) if method != 'hedge' else ('fixed3', *DEFAULT[:2])
                    _, base, *_ = grade(crossings[base_key][DEFAULT[2]], cap, data['first'], mass,
                                        part['first_unresolved'])
                    n = len(t)
                    c, f = int(correct.sum()), int((declared & ~correct).sum())
                    lo, hi = cp_interval(c, n, .95)
                    only, base_only = int((correct & ~base).sum()), int((~correct & base).sum())
                    lb, ub = cp_interval(only, n, .975)
                    lc, uc = cp_interval(base_only, n, .975)
                    declared_t = t[declared]
                    out.append(dict(
                        set=name, law='stress' if name == 'S' else 'reweighted', policy=policy, method=method,
                        gate='' if g is None else g, warmup='' if w is None else w, inspect=k, horizon=cap, n=n,
                        correct=c, false=f, abstain=int((~declared).sum()),
                        correct_pct=100 * c / n, correct_cp95_low_pct=100 * lo, correct_cp95_high_pct=100 * hi,
                        false_pct=100 * f / n, false_cp95_upper_pct=100 * cp_upper(f, n, .95),
                        mean_draws=float(ends.mean()),
                        median_draws_declared=float(np.median(declared_t)) if len(declared_t) else '',
                        rare=int(rare.sum()), joint=int(joint.sum()),
                        default_reference='fixed3 (64,32,16)' if method == 'hedge' else f'{method} (64,32,16)',
                        only_this=only, only_default=base_only, diff_vs_default_pp=100 * (only - base_only) / n,
                        diff_conservative95_low_pp=100 * (lb - uc), diff_conservative95_high_pp=100 * (ub - lc)))
                    per_set += 1
    simultaneous = 1 - .05 / per_set
    for r in out:
        r['false_simultaneous95_upper_pct'] = 100 * cp_upper(r['false'], r['n'], simultaneous)
        r['cells_in_set'] = per_set
    return out


def strata_rows(name, data, mass):
    out = []
    discovery_length = data['first'][:, 1:].max(axis=1)
    strata = {'D<=256': discovery_length <= 256, 'D>256': discovery_length > 256}
    for policy, part in data['policies'].items():
        for key, crossings in part['crossings'].items():
            if key[0] not in ('fixed3', 'restart100', 'hedge'):
                continue
            method, g, w = key
            for cap in HORIZONS:
                declared, correct, _, _, ends = grade(crossings[16], cap, data['first'], mass, part['first_unresolved'])
                for label, sel in strata.items():
                    out.append(dict(set=name, policy=policy, method=method, gate='' if g is None else g,
                                    warmup='' if w is None else w, inspect=16, horizon=cap, stratum=label,
                                    n=int(sel.sum()), correct=int(correct[sel].sum()),
                                    false=int((declared & ~correct)[sel].sum()), abstain=int((~declared)[sel].sum()),
                                    mean_draws=float(ends[sel].mean()) if sel.any() else ''))
    return out


def mechanism_rows(name, data):
    out = []
    for policy, part in data['policies'].items():
        for (g, w, cap), values in part['mechanism'].items():
            out.append(dict(set=name, policy=policy, gate=g, warmup=w, horizon=cap,
                            mean_active_draws=values['active'], mean_active_fraction=values['active'] / cap,
                            mean_active_ones=values['active_ones'],
                            mean_active_first_visit_ones=values['active_discovery_ones'],
                            mean_active_verification_ones=values['active_verification_ones'],
                            mean_raw_ones=values['raw_ones'], mean_raw_first_visits=values['raw_discovery_ones']))
    return out


def campaign_rows(name, data):
    for policy, part in data['policies'].items():
        for (method, g, w), crossings in part['crossings'].items():
            for i in range(len(crossings[1])):
                yield dict(set=name, policy=policy, method=method, gate='' if g is None else g,
                           warmup='' if w is None else w, trial=i, t1=int(crossings[1][i]),
                           t16=int(crossings[16][i]), t64=int(crossings[64][i]))


def stream_rows(name, data):
    discovery_length = data['first'][:, 1:].max(axis=1)
    defer = data['policies'].get('defer')
    for i in range(len(data['first'])):
        row = dict(set=name, trial=i, seed=data['seeds'][i])
        row.update({f'first_{c}': int(data['first'][i, c]) for c in range(27)})
        row['first_unresolved_defer'] = int(defer['first_unresolved'][i]) if defer else ''
        row['discovery_length'] = int(discovery_length[i])
        yield row


def write_rows(path, rows):
    rows = list(rows)
    with open(path, 'wb') as raw:
        target = gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) if str(path).endswith('.gz') else raw
        with io.TextIOWrapper(target, encoding='utf-8', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def stream_digest(rows, columns, batch):
    digest = hashlib.sha256()
    for start in range(0, len(rows), batch):
        digest.update(rows[start:start + batch, :columns].astype('<u4', copy=False).tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', action='store_true')
    args = parser.parse_args()
    assert sha(BANK) == BANK_SHA
    bank = np.frombuffer(BANK.read_bytes(), dtype='u1')
    counts = np.bincount(bank, minlength=27)
    assert len(bank) == N_ROWS and counts[0] == 34
    tables = cutoff_tables()
    executable = compile_restart()
    out_dir = TMP / 'calibration' if args.calibration else HERE
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = dict(input_manifest_sha256=sha(HERE / 'input_manifest.json'),
                  code_sha256={p: sha(HERE / p) for p in ('sensitivity.py', 'restart_grid.cpp')},
                  original_code_sha256={'factorial/run.py': sha(FACTORIAL_DIR / 'run.py'),
                                        'table3/run.py': sha(LONG_DIR / 'run.py')},
                  numpy=np.__version__, python=sys.version.split()[0])
    if args.calibration:
        sets = {'calA': (CALIBRATION_MASTER, 128, 'A'), 'calS': (CALIBRATION_MASTER, 128, 'S')}
        checks['calibration_only'] = 'Debug run on separate calibration seeds; never reported as an endpoint.'
    else:
        need = [(0, 0), (0, 256), (64, 32)]
        long_data = analyse('B', MASTERS['B'], TRIALS, bank, counts, tables, executable, need, ('defer',))
        assert stream_digest(long_data['rows'], H, 64) == STREAM_DIGESTS['B'][0]
        checks['R2_long_horizon'] = reproduce_long(long_data, counts)
        del long_data
        table3_data = analyse('A', MASTERS['A'], TRIALS, bank, counts, tables, executable, need)
        assert stream_digest(table3_data['rows'], 3744, 128) == STREAM_DIGESTS['A'][0]
        checks['R1_table3'] = reproduce_table3(table3_data, counts)
        del table3_data
        ok = all(checks[k][f] for k in ('R1_table3', 'R2_long_horizon')
                 for f in ('per_trial_equal', 'summary_equal', 'paired_equal'))
        checks['reproduction_gate_passed'] = bool(ok)
        print(json.dumps({k: checks[k] for k in ('R1_table3', 'R2_long_horizon')}, indent=1), flush=True)
        if not ok:
            (out_dir / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
            raise SystemExit('Reproduction gate failed; no grid endpoint computed.')
        sets = {name: (master, TRIALS, name) for name, master in MASTERS.items()}
    cells, strata, mechanism = [], [], []
    campaign_path, stream_path = out_dir / 'campaigns.csv.gz', out_dir / 'streams.csv.gz'
    all_campaigns, all_streams, identities = [], [], {}
    for name, (master, trials, kind) in sets.items():
        data = analyse(kind, master, trials, bank, counts, tables, executable)
        mass = law_mass(kind, counts)
        rows = cell_rows(name, data, mass)
        cells += rows
        strata += strata_rows(name, data, mass)
        mechanism += mechanism_rows(name, data)
        all_campaigns += list(campaign_rows(name, data))
        all_streams += list(stream_rows(name, data))
        same = True
        for policy, part in data['policies'].items():
            for method in METHODS:
                for g in (32, 64, 128, 256):
                    for k in INTERVALS:
                        same &= bool(np.array_equal(part['crossings'][method, g, 0][k], part['crossings'][method, g, 32][k]))
        identities[name] = same
        if kind != 'S' and not args.calibration:
            checks.setdefault('stream_digests', {})[name] = stream_digest(data['rows'], STREAM_DIGESTS[kind][1],
                                                                          STREAM_DIGESTS[kind][2])
        checks.setdefault('full_stream_sha256', {})[name] = stream_digest(data['rows'], H, 64)
        del data
    checks['identity_g_ge_32_warmup_0_equals_32'] = identities
    write_rows(out_dir / 'sensitivity.csv', cells)
    write_rows(out_dir / 'strata.csv', strata)
    write_rows(out_dir / 'mechanism.csv', mechanism)
    write_rows(campaign_path, all_campaigns)
    write_rows(stream_path, all_streams)
    checks['output_sha256'] = {p.name: sha(p) for p in (out_dir / 'sensitivity.csv', out_dir / 'strata.csv',
                                                         out_dir / 'mechanism.csv', campaign_path, stream_path)}
    checks['cells'] = len(cells)
    checks['false_declarations_all_cells'] = int(sum(r['false'] for r in cells))
    (out_dir / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
    print(f'wrote {len(cells)} cells to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
