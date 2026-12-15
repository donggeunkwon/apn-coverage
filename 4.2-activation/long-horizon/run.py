import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
Q09 = HERE.parents[1]
ROOT = Q09
FACTORIAL = Q09 / '4.2-activation/mixtures'
SPEC = importlib.util.spec_from_file_location('original_factorial', FACTORIAL / 'run.py')
factorial = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(factorial)
HORIZON = 8192
TRIALS = 2048
WARMUP = 256
CAPS = (2048, 3744, 4880, 6144, HORIZON)
CLOCKS = ('all', 'warm256', 'quiet64')
METHODS = factorial.METHODS
MASTER = 121303751


def bounds():
    k = 26

    def envelope(n):
        if 100*k >= n:
            return False
        return ((100*k)**k * (100*(n-k))**(n-k) >= 200 * n**n * 99**(n-k))

    def fixed3(n):
        return (399**(n-k)*99**k + 398**(n-k)*198**k >= 600*396**n)

    output = {}
    for name, test in [('best_single', envelope), ('fixed3', fixed3)]:
        lo, hi = k, HORIZON
        assert not test(lo) and test(hi)
        while hi - lo > 1:
            mid = (lo + hi)//2
            if test(mid):
                hi = mid
            else:
                lo = mid
        assert not test(hi-1) and test(hi)
        grid = 16*((hi+15)//16)
        assert not test(grid-16) and test(grid)
        output[name] = dict(ones=k, unconstrained_first=hi, grid16_first=grid)
    return output


def compile_executables(directory):
    source = (FACTORIAL/'restart.cpp').read_text(encoding='utf-8')
    old = 'constexpr int horizon = 3744, points = 100;'
    assert source.count(old) == 1
    extended = directory/'restart_extended.cpp'
    extended.write_text(source.replace(old, f'constexpr int horizon = {HORIZON}, points = 100;'), encoding='utf-8')
    result = []
    for stem, file in [('factorial', extended), ('previous', factorial.PREVIOUS/'compare.cpp')]:
        program = directory/(stem + ('.exe' if os.name == 'nt' else ''))
        flags = ['-static'] if os.name == 'nt' else []
        subprocess.run(['g++', '-std=c++20', '-O2', *flags, str(file), '-o', str(program)], check=True)
        result.append(program)
    return result


def previous_hits(program, scores):
    result = subprocess.run([str(program), str(scores.shape[1])], input=scores.tobytes(),
                            check=True, capture_output=True)
    return np.loadtxt(io.BytesIO(result.stdout), delimiter=',', dtype=int, ndmin=2)


def selected(t, y, gate, clock):
    if clock == 'all':
        return y[:t]
    if clock == 'warm256':
        return y[WARMUP:t]
    return y[:t][gate[:t]]


def check_all_inspections(scores, gate, found, idx):
    calendar = np.arange(1,HORIZON+1)
    prior64 = np.zeros(HORIZON, dtype=bool)
    prior64[64:] = np.convolve(scores, np.ones(64,dtype=int), 'valid')[:-1] == 0
    np.testing.assert_array_equal(prior64,gate)
    schedules = {'all':np.ones(HORIZON,dtype=bool), 'warm256':calendar>WARMUP, 'quiet64':prior64}
    for clock, eligible in schedules.items():
        obs = scores[eligible]
        age = np.cumsum(eligible)[15::16]
        ones = np.r_[0,np.cumsum(obs,dtype=int)][age]
        zero, one = 1+.01*factorial.MIDPOINTS, 1-.99*factorial.MIDPOINTS
        factors = np.where(obs[:,None], one, zero)
        prefix = np.vstack((np.ones(100), np.cumprod(factors,axis=0)))
        assert np.isfinite(prefix).all() and (prefix>0).all()
        s = np.arange(1,len(obs)+1)
        w = 1/(2.11*(s+1)*np.log(s+1)**2)
        shares = np.cumsum(w[:,None]/prefix[:-1],axis=0)
        restarted = np.r_[.999,.999-np.cumsum(w)+(prefix[1:]*shares).mean(axis=1)][age]
        fixed100 = (zero**(age-ones)[:,None]*one**ones[:,None]).mean(axis=1)
        fixed3 = (((1-factorial.ALTS)/.99)**(age-ones)[:,None] *
                  (factorial.ALTS/.01)**ones[:,None]).mean(axis=1)
        for method, crossed in [('fixed3',fixed3>=200),('fixed100',fixed100>=200),
                                ('restart100',restarted>200)]:
            first = 16*(int(np.argmax(crossed))+1) if crossed.any() else 0
            assert first == int(found[method,clock][idx])
    return len(CLOCKS)*len(METHODS)*(HORIZON//16)


def verify_first_batch(program, draws, bank, y, gate, found):
    dual = previous_hits(program, y[:8])
    np.testing.assert_array_equal(dual[:, 0], found['fixed3', 'quiet64'][:8])
    np.testing.assert_array_equal(dual[:, 2], found['restart100', 'all'][:8])
    checked = checks_on_full_paths = 0
    for i in range(8):
        np.testing.assert_array_equal(y[i], factorial.scalar_labels(draws[i], bank, 'defer', HORIZON))
        checks_on_full_paths += check_all_inspections(y[i],gate[i],found,i)
        for clock in CLOCKS:
            for method in METHODS:
                t = int(found[method, clock][i])
                for v in (t-16, t) if t else (HORIZON,):
                    values = selected(v, y[i], gate[i], clock)
                    k = int(values.sum())
                    if method == 'restart100':
                        hit = factorial.raw_m(values) > 200
                    else:
                        if method == 'fixed3':
                            zero, one = (1-factorial.ALTS)/.99, factorial.ALTS/.01
                        else:
                            zero, one = 1+.01*factorial.MIDPOINTS, 1-.99*factorial.MIDPOINTS
                        hit = (zero**(len(values)-k)*one**k).mean() >= 200
                    assert bool(hit) == bool(t and v == t)
                    checked += 1
    return checked, checks_on_full_paths


def run(program, previous):
    factorial.H = HORIZON
    factorial.CHECKS = np.arange(16, HORIZON+1, 16)
    tables = {'fixed3': factorial.fixed_cutoff((1-factorial.ALTS)/.99, factorial.ALTS/.01),
              'fixed100': factorial.fixed_cutoff(1+.01*factorial.MIDPOINTS, 1-.99*factorial.MIDPOINTS)}
    inputs = ROOT/'data/qam/rare/oracle.u8'
    bank_hash = factorial.sha(inputs)
    assert bank_hash == '592a6370f111223c755dbc5aeb396c495bf8ca7a823ed6e5441054ed5e027069'
    bank = np.frombuffer(inputs.read_bytes(), dtype='u1')
    counts = np.bincount(bank, minlength=27)
    assert len(bank)==194770 and counts[0]==34 and counts[1:].min()==2064
    old = {factorial.seed_for(m,i) for m in [90071231,90071253,120313701,120313703] for i in range(TRIALS)}
    seeds = [factorial.seed_for(MASTER,i) for i in range(TRIALS)]
    assert len(set(seeds))==TRIALS and not old.intersection(seeds)
    stream_digest = hashlib.sha256()
    records = []
    for start in range(0, TRIALS, 64):
        draws = np.stack([np.random.Generator(np.random.PCG64(s)).integers(0,len(bank),size=HORIZON,dtype='uint32')
                          for s in seeds[start:start+64]])
        stream_digest.update(draws.astype('<u4',copy=False).tobytes())
        labels = bank[draws]
        y, unresolved = factorial.scores(draws, labels, 'defer')
        gate = factorial.gate_mask(y)
        first = np.full((len(draws),len(counts)), HORIZON+1, dtype='int32')
        for i, seq in enumerate(labels):
            ids, ix = np.unique(seq, return_index=True)
            first[i,ids] = ix+1
            assert np.all(y[i,ix] == 1)
        found = factorial.first_hits(y, gate, tables, program)
        warm_restart = previous_hits(previous,y[:,WARMUP:])[:,2]
        found['restart100','warm256'] = np.where(warm_restart,WARMUP+warm_restart,0)
        times = factorial.CHECKS[factorial.CHECKS>WARMUP]
        ages = times-WARMUP
        ones = np.cumsum(y[:,WARMUP:], axis=1, dtype=np.int32)[:,ages-1]
        for method, table in tables.items():
            passed = ones<=table[ages]
            found[method,'warm256'] = np.where(passed.any(axis=1), times[passed.argmax(axis=1)],0)
        if start == 0:
            checked, full_path_values = verify_first_batch(previous,draws,bank,y,gate,found)
        for (method,clock),hits in found.items():
            endpoints = np.where(hits, hits, HORIZON)
            missing = ((first>endpoints[:,None])*counts).sum(axis=1)
            pending = np.cumsum(unresolved, axis=1)[np.arange(len(draws)),endpoints-1]
            for i, hit in enumerate(hits):
                records.append(dict(trial=start+i, method=method, clock=clock, first_hit=int(hit),
                                    missing_at_stop_or_horizon=int(missing[i]), unresolved=int(pending[i])))
    assert len(records)==TRIALS*len(CLOCKS)*len(METHODS)
    audit = dict(structural=bounds(),
                 complete_stream_sha256=stream_digest.hexdigest(), row_bank_sha256=bank_hash,
                 fresh_independent_seeds=TRIALS, checked_source_draws=TRIALS*HORIZON,
                 exact_previous_endpoints=16, independent_wealth_values=checked,
                 full_independent_inspections=full_path_values, full_independent_first_crossings=8*len(CLOCKS)*len(METHODS),
                 original_file_hashes={str(p.relative_to(ROOT)):factorial.sha(p) for p in
                    [FACTORIAL/'run.py', FACTORIAL/'restart.cpp', factorial.PREVIOUS/'compare.cpp',
                     factorial.PREVIOUS/'cross_check.py', factorial.PREVIOUS/'evaluate.py']})
    return records, audit


def summarize(records):
    summary, contrasts = [], []
    regen = np.random.default_rng(121303753)
    for cap in CAPS:
        for clock in CLOCKS:
            flags = {}
            for method in METHODS:
                part = sorted((r for r in records if r['clock']==clock and r['method']==method),
                              key=lambda r:r['trial'])
                assert [r['trial'] for r in part] == list(range(TRIALS))
                t = np.array([r['first_hit'] for r in part])
                declare = (t>0) & (t<=cap)
                correct = declare & np.array([100*r['missing_at_stop_or_horizon']<=194770 for r in part])
                flags[method] = correct
                cost = np.where(declare,t,cap)
                summary.append(dict(horizon=cap, clock=clock, method=method, n=TRIALS,
                                    correct=int(correct.sum()), false=int((declare & ~correct).sum()),
                                    abstain=int((~declare).sum()), mean_raw_draws=float(cost.mean())))
            a, b = flags['fixed3'], flags['restart100']
            diff = a.astype(int)-b
            values, multiplicities = np.unique(diff,return_counts=True)
            boot = (regen.multinomial(TRIALS,multiplicities/TRIALS,size=20000)@values) / TRIALS
            lo,hi = np.quantile(boot,[.025,.975])*100
            contrasts.append(dict(horizon=cap,clock=clock,n=TRIALS,both=int((a&b).sum()),
                                  fixed3_only=int((a&~b).sum()),restart100_only=int((~a&b).sum()),
                                  neither=int((~a&~b).sum()),fixed3_minus_restart100_pp=100*diff.mean(),
                                  paired_pct_low95_pp=lo,paired_pct_high95_pp=hi))
    return summary,contrasts


def main():
    scratch = ROOT/'build/long-horizon'
    scratch.mkdir(parents=True,exist_ok=True)
    programs = compile_executables(scratch)
    records,audit = run(*programs)
    summary,paired = summarize(records)
    for name,data in [('campaigns.csv.gz', records),('summary.csv',summary),('paired.csv',paired)]:
        factorial.write_rows(HERE/name,data)
    audit['summary_sha256']=factorial.sha(HERE/'summary.csv')
    (HERE/'verification.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
