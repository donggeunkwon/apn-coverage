import csv
import gzip
import json
import math
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import groupby
from statistics import mean
import numpy as np
from prepare import D,JOBS,H,N,ARM,expand,make,source_data,sha

@lru_cache(maxsize=100000)
def crossing(n,k):
    if n==0: return False
    vals=[(-math.inf if k else n*math.log(1/.99)),
          (n-k)*math.log(.9975/.99)+k*math.log(.25),
          (n-k)*math.log(.995/.99)+k*math.log(.5)]
    if max(vals)<math.log(200)-1e-9: return False
    if max(vals)>math.log(600)+1e-9: return True
    return ((400**n if k==0 else 0)+399**(n-k)*99**k+398**(n-k)*198**k >= 600*396**n)

def normal_array(lut):
    bases=lut[:,[1<<i for i in range(8)]] ^ lut[:,0,None]
    return lut ^ expand(bases) ^ lut[:,0,None]

def proof_audit(ledger,data,refs,policy):
    proved=[r for r in ledger if r["action"] in ("C","G")]
    for s in range(0,len(proved),512):
        p=proved[s:s+512]
        x=np.arange(len(p))[:,None]
        source=data[[int(r["t"])-1 for r in p]]
        if policy=="fixed": target=refs[[int(r["anchor"]) for r in p]]
        else: target=data[[int(r["anchor"])-1 for r in p]]
        A,B,C=(expand(np.array([list(bytes.fromhex(r[k])) for r in p],dtype="u1")) for k in "ABC")
        assert np.all(np.sort(A,axis=1)==np.arange(256)) and np.all(np.sort(B,axis=1)==np.arange(256))
        assert np.array_equal(target[x,A],B[x,source]^C^np.array([int(r["c0"]) for r in p],dtype="u1")[:,None])
    return len(proved)

def save(name,rows):
    with (D/name).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def score(host,trial,arm,policy,log,ends,classes,mats,refs,ref_classes,weights):
    pro=proof_audit(log,mats,refs,policy)
    key=normal_array(mats[:len(log)]) if policy=="K" else None
    seen=set(); keys=set(); visited=set(); linked=set(); promoted=set()
    mass=int(weights.sum())
    n=k=zero=0
    first=None
    counts=Counter()
    endpoints={}
    for e in ends:
        endpoints.setdefault(int(e["draws"]),[]).append(e)
    graded=[]
    last=0
    for index,r in enumerate(log):
        t=index+1; c=int(classes[index]); binary=mats[index].tobytes()
        dup=binary in seen; seen.add(binary)
        old=c in visited
        if not old: visited.add(c); mass-=int(weights[c])
        status=r["action"]; target=int(r["anchor"])
        assert int(r["t"])==t and (status=="R")==dup
        y=1
        if status=="R": y=0
        if policy=="K":
            key_bytes=key[index].tobytes(); duplicate_key=key_bytes in keys; keys.add(key_bytes)
            assert (dup or status=="K")==duplicate_key
            if duplicate_key: y=0
        if status=="C" or status=="G":
            if policy=="fixed":
                assert ref_classes[target]==c
                y=int(target not in linked); linked.add(target)
            else:
                assert 0<target<t and target in promoted and int(classes[target-1])==c
                y=0
        if status=="P":
            assert policy=="dynamic"
            promoted.add(t)
        assert y==int(r["y"]) and (not y)==(y==0 and old)
        active=t>32 and zero>=64
        if active:
            n+=1; k+=y; counts["active_"+(status if not y else "one")]+=1
        zero=0 if y else zero+1
        assert (int(r["active"]),int(r["active_n"]),int(r["active_y"]))==(active,n,k)
        if first is None and t%16==0 and crossing(n,k): first=t
        counts["true_old"]+=old; counts["unresolved_old"]+=old and y
        counts["raw_repeats"]+=dup; counts["score1"]+=y
        counts[status]+=1
        elapsed=int(r["elapsed_ns"]); assert elapsed>=last; last=elapsed
        for end in endpoints.get(t,[]):
            cap=int(end["limit_ns"]); why=end["reason"]
            assert elapsed<=cap
            if why=="cpu":
                assert t<len(log) and int(log[t]["elapsed_ns"])>cap and first is None
            elif why=="horizon": assert t==H and first is None
            else: assert why=="crossing" and first==t
            correct=why=="crossing" and mass*100<=int(weights.sum())
            wrong=why=="crossing" and not correct
            graded.append(dict(host=host,trial=trial,arm=arm,policy=policy,limit_ns=cap,reason=why,
                draws=t,correct=int(correct),false=int(wrong),missing_rows=mass,
                old=counts["true_old"],old_with_one=counts["unresolved_old"],active=n,active_y=k,
                active_R=counts["active_R"],active_K=counts["active_K"],active_C=counts["active_C"],active_G=counts["active_G"],
                y1=counts["score1"],general_proofs=counts["G"],rotation_proofs=counts["C"],
                timeouts=counts["D"],attempts_exhausted=counts["U"],actual_cpu_ms=int(end["actual_ns"])/1e6))
    assert len(graded)==2
    return graded,pro,len(log)

def main():
    ref,weights=source_data()
    ids=[i for i in range(27) if i not in (0,9,18)]
    refs=ref[ids]
    manifest=json.loads((D/"input_manifest.json").read_text())
    out=[]; proofs=draws=0
    for host in (1,2):
        meta=(D/f"server{host}_metadata.txt").read_text()
        for k,v in manifest["hosts"][str(host)].items(): assert f"{v}  {k}" in meta
        for trial in range(N):
            oracle,mats=make(host,trial,ref,weights)
            for a,tab in zip(ARM,mats):
                assert sha(tab.tobytes())==manifest["hosts"][str(host)][f"{a}-{trial}.bin"]
            with (D/f"server{host}_end-{trial}.csv").open() as f: ends=list(csv.DictReader(f))
            with gzip.open(D/f"server{host}_trace-{trial}.csv.gz","rt") as f:
                for (a,p), rows in groupby(csv.DictReader(f),lambda x:(x["arm"],x["policy"])):
                    result,n,dr=score(host,trial,a,p,list(rows),[e for e in ends if e["arm"]==a and e["policy"]==p],
                                  oracle,mats[ARM.index(a)],refs,ids,weights)
                    out.extend(result); proofs+=n; draws+=dr
    assert len(out)==16*3*4*2
    save("graded_endpoints.csv",out)
    summary=[]
    for (a,p,limit),grp in groupby(sorted(out,key=lambda x:(x["arm"],x["policy"],x["limit_ns"])),lambda x:(x["arm"],x["policy"],x["limit_ns"])):
        rs=list(grp); assert len(rs)==16
        summary.append(dict(arm=a,policy=p,limit_s=limit/1e9,streams=len(rs),correct=sum(x["correct"] for x in rs),
            false=sum(x["false"] for x in rs),cpu=sum(x["reason"]=="cpu" for x in rs),horizon=sum(x["reason"]=="horizon" for x in rs),
            mean_draws=round(mean(x["draws"] for x in rs),2),mean_cpu_ms=round(mean(x["actual_cpu_ms"] for x in rs),3),
            old_with_one_fraction=round(sum(x["old_with_one"] for x in rs)/sum(x["old"] for x in rs),8),
            **{k:sum(x[k] for x in rs) for k in ["active","active_y","active_R","active_K","active_C","active_G","general_proofs","rotation_proofs","timeouts","attempts_exhausted"]}))
    save("summary.csv",summary)
    print(f"Checked {draws} original server decisions, {proofs} returned witnesses, {proofs*256} identities, {len(out)} endpoints.")
    for x in summary: print(x["arm"],x["policy"],x["limit_s"],x["correct"],x["false"],x["cpu"],x["horizon"],x["mean_draws"],x["old_with_one_fraction"])

if __name__=="__main__":
    main()
