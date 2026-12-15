import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evaluate import CAPS, DEFAULT_BANKS, HERE, HORIZON, MASTERS, TRIALS, seed_for


def read(file):
    with gzip.open(file, "rt") as stream:
        return list(csv.DictReader(stream))


def scalar_labels(rows, truth, policy, n):
    seen=set()
    scores=[]
    for t,r in enumerate(rows,1):
        c=int(truth[r])
        if c!=26 and all(j in seen for j in range(26)):
            scores.append(0)
        elif policy=="defer" and t>32 and c!=26 and r%256==0:
            scores.append(1)
        else:
            scores.append(int(c not in seen))
            seen.add(c)
    return np.array(scores)


def raw_m(y):
    if not len(y):
        return .999
    t=np.arange(1,len(y)+1, dtype=float)
    w=1/(2.11*(t+1)*np.log(t+1)**2)
    lambdas=(np.arange(100)+.5)/100
    factors=1+(.01-y[:,None])*lambdas
    products=np.cumprod(factors[::-1],axis=0)[::-1]
    return .999-w.sum() + (products*w[:,None]).sum()/100


def main():
    ours=read(HERE/"campaigns.csv.gz")
    growing=read(HERE.parent/"growing/campaigns.csv.gz")
    def key(r):
        return (r["law"],r["policy"],int(r["trial"]))
    matches={key(r):r for r in growing if r["method"]=="mixture"}
    count=0
    for r in ours:
        if r["method"]!="mixture":
            continue
        comp=matches[key(r)]
        assert int(comp["declare_t"])==int(r["declare_t"])
        if int(r["declare_t"]):
            assert int(comp["unvisited_rows_at_declaration"])==int(r["unseen_mass_rows"])
            assert int(comp["unresolved_at_declaration"])==int(r["unresolved"])
        count+=1
    assert count==len(matches)==2*2*TRIALS
    chosen=[]
    for law,tag in (("natural","bank"),("reweighted","rare")):
        truth=(DEFAULT_BANKS/tag/"oracle.u8").read_bytes()
        taghash=hashlib.sha256()
        for i in range(TRIALS):
            seed=seed_for(MASTERS[law],i)
            rows=np.random.Generator(np.random.PCG64(seed)).integers(0,len(truth),size=HORIZON,dtype=np.uint32)
            taghash.update(rows.astype("<u4",copy=False).tobytes())
            if i not in [0,1,2,3,4,5,6,7]:continue
            for policy in ("resolve","defer"):
                r=next(r for r in ours if r["method"]=="li_native" and key(r)==(law,policy,i))
                hit=int(r["declare_t"])
                if hit:
                    y=scalar_labels(rows[:hit],truth,policy,len(truth))
                    prev,at=raw_m(y[:-1]),raw_m(y)
                    assert prev<=200<at
                    chosen.append(dict(law=law, policy=policy,trial=i,draw=hit,previous=prev,at=at))
        expected={"natural":"c94f03d18a19c1363ef7cc7a9a410bb27b7c3d937c9282e7fb98667ace380a05",
                  "reweighted":"d2375b20313cc6c46eafa70360fed550f9f5dcba6fad7264d320de07767c45f3"}
        assert taghash.hexdigest()==expected[law]
    result={"matching_shared_endpoints":count,"matched_stream_hashes":True,
            "direct_suffix_product_checks":chosen}
    (HERE/"cross_checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(count, "common-campaign matches;",len(chosen),"double-checked crossings")


if __name__=="__main__":
    main()
