import csv
import gzip
import json
import math
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate

import numpy as np
from scipy.stats import beta

from replay import HERE, H, digest, records

N = 8192
GEN = ("class_balanced", "archive_weighted")
MASSES = ("0.005", "0.01001")
POLICIES = ("actual_low", "permuted_low", "actual_mixed", "permuted_mixed", "actual_deep")
GATES = ("off", "on")
FIELDS = ("stop","draws","total_u","total_n","active","active_u","active_n","assigned_attempts")
MASK = 2**64 - 1
GAMMA = 0x9e3779b97f4a7c15


def save(name, rows):
    with (HERE/name).open("w", encoding="utf8", newline="") as out:
        w=csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def csvgz(name):
    with gzip.open(HERE/name, "rt", encoding="ascii", newline="") as inp:
        yield from csv.DictReader(inp)


def interval(k):
    return (float(beta.ppf(.025,k,N-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,N-k)) if k<N else 1.)


def mix(x):
    x &= MASK
    x=((x ^ (x >> 30))*0xbf58476d1ce4e5b9) & MASK
    x=((x ^ (x >> 27))*0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


class Stream:
    def __init__(self, cohort, purpose):
        self.state = mix(612120971+(4*cohort+purpose+1)*GAMMA)

    def take(self,n):
        while True:
            self.state += GAMMA
            r=mix(self.state)
            if r >= (2**64)%n:
                return r%n


def fnv(values):
    h=14695981039346656037
    for v in values:
        h=((h^v)*1099511628211) & MASK
    return h


def independently_sample(rows, gen, r, trial):
    cohort=(2*GEN.index(gen)+MASSES.index(r))*N+trial
    draw, router, shuffler = (Stream(cohort,p) for p in range(3))
    inside=[i for i,row in enumerate(rows) if row[0] not in (0,9,18)]
    shuffled=inside.copy()
    for j in reversed(range(1,len(shuffled))):
        k=shuffler.take(j+1)
        shuffled[j],shuffled[k]=shuffled[k],shuffled[j]
    perm=list(range(len(rows)))
    for i,j in zip(inside,shuffled):
        perm[i]=j
    classes = ([c for c in range(27) if c not in (0,9,18)], [0,9,18])
    ids = [[i for i,row in enumerate(rows) if row[0]==c] for c in range(27)]
    weights = [[rows[ids[c][0]][1] if gen == GEN[1] else 1 for c in subset] for subset in classes]
    cdf = [list(accumulate(w)) for w in weights]
    draws=[]
    for _ in range(H):
        g=draw.take(100000) < (500 if r==MASSES[0] else 1001)
        j=bisect_right(cdf[g],draw.take(cdf[g][-1]))
        i=ids[classes[g][j]][draw.take(8)]
        draws.append((i,router.take(64)==0))
    return perm,draws


def scalar_replay(rows, draws, perm, pol, gate):
    history=[]
    zeros=ones=active_u=active_n=u=n=effort=stop=0
    for t,(i,ticket) in enumerate(draws,1):
        idx=perm[i] if pol.startswith("permuted") else i
        low=pol.endswith("_low") or (pol.endswith("_mixed") and ticket)
        status,attempts=rows[idx][2:4] if low else rows[idx][4:6]
        active=t>32 and (gate=="off" or (len(history)>=64 and not any(history[-64:])))
        if active:
            zeros+=status=="W"
            ones+=status!="W"
            active_u+=status=="U"
            active_n+=status=="N"
        u+=status=="U"
        n+=status=="N"
        effort+=attempts
        history.append(status!="W")
        if t%16==0:
            mixture=sum(((1-a)/.99)**zeros*(a/.01)**ones for a in (0.,.0025,.005))/3
            if mixture>=200.:
                stop=t
                break
    return [stop,len(history),u,n,zeros+ones,active_u,active_n,effort]


def diff_record(first,second,gen,r,name,label):
    d=(first[:,0]>0).astype(int)-(second[:,0]>0).astype(int)
    counts=np.bincount(d+1,minlength=3)
    boots=np.random.Generator(np.random.PCG64(612120973)).multinomial(N,counts/N,size=20000)
    lo,hi=np.quantile((boots[:,2]-boots[:,0])/N,[.025,.975])
    return dict(generator=gen,r=r,contrast=name,scope=label,first_only=int(counts[2]),
                second_only=int(counts[0]),declaration_rate_difference=float(np.mean(d)),
                paired_percentile_lower=lo,paired_percentile_upper=hi)


def main():
    records_q=records()
    by_key=defaultdict(lambda:np.full((N,len(FIELDS)),-1,dtype=np.int64))
    for row in csvgz("campaigns.csv.gz"):
        key=tuple(row[k] for k in ("generator","r","policy","gate"))
        trial=int(row["trial"])
        assert by_key[key][trial,1]==-1
        by_key[key][trial]=[int(row[k]) for k in FIELDS]
    summary=[]
    diffs=[]
    for gen in GEN:
        for r in MASSES:
            valid=r==MASSES[0]
            for policy in POLICIES:
                for gate in GATES:
                    a=by_key[gen,r,policy,gate]
                    assert a.min()>=0 and np.all(np.where(a[:,0]>0,a[:,0],H)==a[:,1])
                    assert np.all(a[:,5]<=a[:,2]) and np.all(a[:,6]<=a[:,3]) and np.all(a[:,4]<=a[:,1]-32)
                    k=int((a[:,0]>0).sum())
                    lo,hi=interval(k)
                    summary.append(dict(generator=gen,r=r,policy=policy,gate=gate,trials=N,
                                        correct=k if valid else 0,false=0 if valid else k,abstain=N-k,
                                        declaration_ci95_lo=lo,declaration_ci95_hi=hi,
                                        **{"mean_"+s:np.mean(a[:,i]) for i,s in enumerate(FIELDS) if i}))
                diffs.append(diff_record(by_key[gen,r,policy,"on"],by_key[gen,r,policy,"off"],
                                         gen,r,"gate_on_minus_off",policy))
            for gate in GATES:
                diffs.append(diff_record(by_key[gen,r,"actual_mixed",gate],by_key[gen,r,"permuted_mixed",gate],
                                         gen,r,"actual_mixed_minus_permuted_mixed",gate))
    assert len(by_key)==40
    save("summary.csv",summary)
    save("paired.csv",diffs)
    mask_weights=defaultdict(list)
    scalar_checked=0
    for row in csvgz("paths.csv.gz"):
        gen,r,trial=row["generator"],row["r"],int(row["trial"])
        d=int(row["old_weight_denominator"])
        observed=int(row["actual_low_u_weight"])/d
        shuffled=int(row["permuted_low_u_weight"])/d
        mask_weights[gen,r].append([observed,shuffled])
        if trial not in (0,4095,8191):
            continue
        p,draws=independently_sample(records_q,gen,r,trial)
        assert fnv(p)==int(row["perm_fnv64"]) and fnv(x for pair in draws for x in pair)==int(row["draw_route_fnv64"])
        for policy in POLICIES:
            for gate in GATES:
                expect=scalar_replay(records_q,draws,p,policy,gate)
                assert expect==list(by_key[gen,r,policy,gate][trial]),(gen,r,trial,policy,gate)
                scalar_checked+=1
    weights=[]
    for (gen,r),v in mask_weights.items():
        a=np.array(v)
        assert np.all(a[:,0]==a[0,0]) and len(a)==N
        if gen=="class_balanced":
            assert np.all(a[:,0]==a[:,1])
        quant=np.quantile(a[:,1],[.025,.5,.975])
        weights.append(dict(generator=gen,r=r,actual_old_conditional_u=a[0,0],
                            permuted_old_conditional_u_mean=np.mean(a[:,1]),permuted_quantile_025=quant[0],
                            permuted_median=quant[1],permuted_quantile_975=quant[2],
                            permuted_at_least_actual=int(np.sum(a[:,1]>=a[0,0]))))
    save("mask_mass.csv",weights)
    import sys
    sys.path.insert(0,str(HERE.parents[1]/"3-controls/controls"))
    from run_controls import boundaries
    bound=boundaries()
    checks=[]
    assert all(r[4]==("N" if r[0] in (0,9,18) else "W") for r in records_q)
    for r in MASSES:
        prob=float(r)
        xmax=bound[H]
        a=np.zeros(xmax+1)
        a[0]=1.
        declare=0.
        for n in range(1,H-32+1):
            a[1:]=a[1:]*(1-prob)+a[:-1]*prob
            a[0]*=1-prob
            if n%16==0 and bound[n]>=0:
                b=bound[n]+1
                declare+=sum(a[:b])
                a[:b]=0.
        for gen in GEN:
            rate=np.mean(by_key[gen,r,"actual_deep","off"][:,0]>0)
            z=(rate-declare)/math.sqrt(declare*(1-declare)/N)
            checks.append(dict(generator=gen,r=r,analytic_all_active_after_warmup=declare,empirical_rate=rate,
                               standardized_deviation=z))
            assert abs(z)<6
    result=dict(seed=612120971, independent_campaigns=4*N, paired_endpoints=len(summary)*N,
                scalar_campaigns=12, scalar_endpoints_crosschecked=scalar_checked,
                direct_scalar_checks="full 64-bit candidate/route and permutation checksums; every endpoint counter by independent score-history gate and native-vs-Python mixture",
                matched_uniform_old_masks_exact=True, deep_all_active_recursion=checks,
                file_sha256={p:digest(HERE/p) for p in ("census.json","candidates.csv","proofs.csv",
                    "replay.cpp","replay.json","campaigns.csv.gz","paths.csv.gz","summary.csv","paired.csv","mask_mass.csv")})
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    primary=next(r for r in diffs if r["generator"]==GEN[1] and r["r"]==MASSES[0] and r["scope"]=="off"
                 and r["contrast"].startswith("actual_mixed"))
    print(json.dumps(primary))


if __name__=="__main__":
    main()
