import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent / 'restarting-baseline'
sys.path.insert(0, str(PREVIOUS))
from evaluate import seed_for, write_rows
from cross_check import scalar_labels, raw_m

H = 3744
TRIALS = 2048
SEEDS = {'natural': 120313701, 'reweighted': 120313703}
CAPS = (1024, 2048, H)
GATES = ('all', 'quiet64')
METHODS = ('fixed3', 'fixed100', 'restart100')
CHECKS = np.arange(16, H + 1, 16)
MIDPOINTS = (np.arange(100) + .5) / 100
ALTS = np.array([0., .0025, .005])
BIG = (1 << 26) - 1


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_cutoff(zero_returns, one_returns):
    age = np.arange(H + 1)
    lo, hi = np.full(H + 1, -1), age + 1
    while (hi - lo > 1).any():
        k = (lo + hi) // 2
        valid = hi - lo > 1
        k = np.clip(k, 0, age)
        capital = ((zero_returns ** (age - k)[:, None]) *
                   (one_returns ** k[:, None])).mean(axis=1)
        hit = capital >= 200
        lo = np.where(valid & hit, k, lo)
        hi = np.where(valid & ~hit, k, hi)
    return lo


def scores(rows, labels, policy):
    bits = np.left_shift(np.uint32(1), labels.astype('uint32'))
    eligible = (np.arange(1, H + 1) > 32) & (rows % 256 == 0) & (labels != 26)
    hold = eligible if policy == 'defer' else np.zeros_like(eligible)
    before = np.zeros_like(bits)
    before[:, 1:] = np.bitwise_or.accumulate(np.where(hold, 0, bits)[:, :-1], axis=1)
    unresolved = hold & ((before & BIG) != BIG)
    y = (unresolved | ((before & bits) == 0)).astype('u1')
    return y, unresolved


def gate_mask(y):
    t = np.arange(1, H + 1)
    prev = np.zeros_like(y, dtype='int32')
    prev[:, 1:] = np.maximum.accumulate(np.where(y[:, :-1], t[:-1], 0), axis=1)
    return (t > 32) & (t - 1 - prev >= 64)


def native(executable, y, old=False):
    args = [str(executable.resolve())] + ([str(H)] if old else [])
    r = subprocess.run(args, input=y.tobytes(), capture_output=True, check=True)
    return np.loadtxt(io.BytesIO(r.stdout), delimiter=',', dtype=int, ndmin=2)


def first_hits(y, gate, tables, executable):
    out = {}
    restart = native(executable, y)
    for col, clock in enumerate(GATES):
        mask = np.ones_like(y, dtype=bool) if clock == 'all' else gate
        ages = np.cumsum(mask, axis=1, dtype=np.int16)[:, CHECKS-1]
        ones = np.cumsum(y * mask, axis=1, dtype=np.int16)[:, CHECKS-1]
        for name, bounds in tables.items():
            hit = ones <= bounds[ages]
            out[name,clock] = np.where(hit.any(axis=1), CHECKS[hit.argmax(axis=1)], 0)
        out['restart100',clock] = restart[:, col]
    return out


def check_scores(y, gate, out, old_exe, rows, bank, policy, checks):
    old = native(old_exe, y[:8], old=True)
    np.testing.assert_array_equal(old[:, 0], out['fixed3','quiet64'][:8])
    np.testing.assert_array_equal(old[:, 2], out['restart100','all'][:8])
    checks['previous_program_endpoints'] += 16
    for i in range(8):
        np.testing.assert_array_equal(y[i], scalar_labels(rows[i], bank, policy, H))
        for clock in GATES:
            mask = np.ones(H, dtype=bool) if clock == 'all' else gate[i]
            for method in METHODS:
                t = int(out[method, clock][i])
                for v in ((t - 16, t) if t else (H,)):
                    yy = y[i, :v][mask[:v]]
                    if method == 'restart100':
                        worth = raw_m(yy)
                    else:
                        rate0, rate1 = ((1-ALTS)/.99, ALTS/.01) if method=='fixed3' else (
                            1+.01*MIDPOINTS, 1-.99*MIDPOINTS)
                        k = int(yy.sum())
                        worth = (rate0**(len(yy)-k) * rate1**k).mean()
                    assert bool(worth >= 200 if method != 'restart100' else worth > 200) == bool(t and v==t)
                    checks['independent_endpoint_values'] += 1


def run_paths(exe, old):
    bounds = {'fixed3':fixed_cutoff((1-ALTS)/.99, ALTS/.01),
              'fixed100':fixed_cutoff(1+.01*MIDPOINTS, 1-.99*MIDPOINTS)}
    expected = {'natural':'0386c40d223550f20a56fafd98716ec418173b25a2c48bf66f9adacc4b9504f6',
                'reweighted':'592a6370f111223c755dbc5aeb396c495bf8ca7a823ed6e5441054ed5e027069'}
    checks = dict(independent_endpoint_values=0, previous_program_endpoints=0,
                  raw_row_streams={}, new_seeds=[])
    oldseeds = {seed_for(m,i) for m in [90071231,90071253] for i in range(2048)}
    results = []
    for law,master in SEEDS.items():
        sub = 'bank' if law=='natural' else 'rare'
        f = ROOT/'data/qam'/sub/'oracle.u8'
        assert sha(f)==expected[law]
        bank=np.frombuffer(f.read_bytes(),dtype='u1')
        counts=np.bincount(bank,minlength=27)
        digest=hashlib.sha256()
        for start in range(0,TRIALS,128):
            seeds = [seed_for(master,i) for i in range(start,start+128)]
            checks['new_seeds'].extend(seeds)
            draws=np.stack([np.random.Generator(np.random.PCG64(s)).integers(
                0,len(bank),size=H,dtype=np.uint32) for s in seeds])
            digest.update(draws.astype('<u4',copy=False).tobytes())
            labels=bank[draws]
            first=np.full((len(draws),27),H+1)
            for i,x in enumerate(labels):
                ids,ix=np.unique(x,return_index=True)
                first[i,ids]=ix+1
            for policy in ('resolve','defer'):
                y,u=scores(draws,labels,policy)
                assert np.all(y[np.arange(len(y))[:,None], np.minimum(first,H)-1][first<=H]==1)
                gate=gate_mask(y)
                out=first_hits(y,gate,bounds,exe)
                if start==0:
                    check_scores(y,gate,out,old,draws,bank,policy,checks)
                for (method,clock), crossing in out.items():
                    tt=np.where(crossing,crossing,H)
                    missing=((first>tt[:,None])*counts).sum(axis=1)
                    us=np.cumsum(u,axis=1)[np.arange(len(y)),tt-1]
                    for j,t in enumerate(crossing):
                        results.append(dict(law=law,policy=policy,trial=start+j,method=method,
                            gate=clock,first_hit=int(t),missing_rows=int(missing[j]),
                            population=len(bank),unresolved=int(us[j])))
        checks['raw_row_streams'][law]=digest.hexdigest()
    seeds=set(checks.pop('new_seeds'))
    assert len(seeds)==2*TRIALS and not seeds.intersection(oldseeds)
    checks['independent_new_seeds']=len(seeds)
    return results,checks


def summarize(records):
    groups={}
    for r in records:
        k=(r['law'],r['policy'],r['method'],r['gate'])
        groups.setdefault(k,[]).append(r)
    summaries, flags=[],{}
    for (law,policy,method,gate),rs in groups.items():
        assert [r['trial'] for r in rs]==list(range(TRIALS))
        for cap in CAPS:
            hits=np.array([0<r['first_hit']<=cap for r in rs])
            correct=hits & np.array([100*r['missing_rows']<=r['population'] for r in rs])
            flags[law,policy,method,gate,cap]=correct.astype('int8')
            summaries.append(dict(law=law,policy=policy,method=method,gate=gate,horizon=cap,
                n=len(rs),correct=int(correct.sum()),false=int(hits.sum()-correct.sum()),
                abstain=int((~hits).sum()),correct_unseen=sum(
                bool(ok and r['missing_rows']>0) for ok,r in zip(correct,rs)),
                joint=sum(bool(ok and r['missing_rows']>0 and r['unresolved']>0) for ok,r in zip(correct,rs))))
    def flags4(method,gate):
        return flags['reweighted','defer',method,gate,2048]
    diffs={m+'_gate_effect':flags4(m,'quiet64')-flags4(m,'all') for m in METHODS}
    diffs['gate_effect_difference_fixed3_minus_restart100']=diffs['fixed3_gate_effect']-diffs['restart100_gate_effect']
    for m,b in [('fixed3','restart100'),('fixed3','fixed100'),('fixed100','restart100')]:
        for g in GATES:
            diffs[f'{m}_minus_{b}_{g}']=flags4(m,g)-flags4(b,g)
    rng=np.random.default_rng(2026121271)
    contrasts=[]
    for name,diff in diffs.items():
        values,counts=np.unique(diff,return_counts=True)
        res=rng.multinomial(TRIALS,counts/TRIALS,size=10000)@values/TRIALS
        ci=np.quantile(res,[.025,.975])*100
        contrasts.append(dict(contrast=name,estimate_pp=100*diff.mean(),low95_pp=ci[0],high95_pp=ci[1],
                              difference_histogram=json.dumps(dict(zip(map(str,values),map(int,counts))))))
    return summaries,contrasts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('executable',type=Path)
    p.add_argument('previous_executable',type=Path)
    args=p.parse_args()
    records,checks=run_paths(args.executable,args.previous_executable)
    summary,contrasts=summarize(records)
    write_rows(HERE/'campaigns.csv.gz',records)
    write_rows(HERE/'summary.csv',summary)
    write_rows(HERE/'paired.csv',contrasts)
    checks['summary_sha256']=sha(HERE/'summary.csv')
    checks['policy_method_trajectories']=len(records)
    (HERE/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(contrasts[:4],indent=2))


if __name__=='__main__':
    main()
