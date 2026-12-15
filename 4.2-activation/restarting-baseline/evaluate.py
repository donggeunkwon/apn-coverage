import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "data/qam"
DEFAULT_BANKS = HERE.parents[1] / "data/qam"
HORIZON, TRIALS = 3744, 2048
CAPS = (1024, 2048, HORIZON)
MASTERS = {"natural": 90071231, "reweighted": 90071253}
METHODS = ("mixture", "li_native", "li_grid16")


def seed_for(master, trial):
    mod = (1 << 64) - 1
    x = (master + 0x9e3779b97f4a7c15 * (trial+1)) & mod
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mod
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mod
    return x ^ (x >> 31)


def write_rows(path, records):
    with path.open("wb") as file:
        target = gzip.GzipFile(fileobj=file, mode="wb", mtime=0) if path.suffix==".gz" else file
        with io.TextIOWrapper(target, encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def direct_check(executable):
    checks = 0
    for y in (np.zeros(32, dtype="u1"), np.ones(32,dtype="u1"),
              np.array(([0,1,1,0,0]*7)[:32], dtype="u1")):
        n = len(y)
        lam = (np.arange(100)+.5)/100
        w = np.array([1/(2.11*(s+1)*math.log(s+1)**2) for s in range(1,n+1)])
        factors = 1 + (.01-y.astype(float)[:,None])*lam
        expected = []
        for t in range(1,n+1):
            products = [w[s]*factors[s:t].prod(axis=0).mean() for s in range(t)]
            expected.append(.999 - sum(w[:t]) + sum(products))
        result = subprocess.run([executable,str(n),"trace"],input=y.tobytes(), capture_output=True,check=True)
        measured = np.fromstring(result.stdout.decode(),sep="\n")
        np.testing.assert_allclose(measured,expected,rtol=2e-14,atol=2e-14)
        checks += n
    return checks


def score_batch(executable, law, bank, counts, start, batch):
    times = np.arange(1,HORIZON+1)
    rows = np.stack([np.random.Generator(np.random.PCG64(seed_for(MASTERS[law],i)))
                     .integers(0,len(bank),size=HORIZON,dtype=np.uint32)
                     for i in range(start,start+batch)])
    labels = bank[rows]
    first = np.full((batch,27), HORIZON+1, dtype=np.int32)
    for j, seq in enumerate(labels):
        ids, index = np.unique(seq,return_index=True)
        first[j,ids] = index+1
    bits = np.left_shift(np.uint32(1), labels.astype(np.uint32))
    before = np.zeros_like(bits)
    big_bucket = np.uint32((1<<26)-1)
    records = []
    for policy in ("resolve","defer"):
        hold = ((times>32) & (rows%256==0) & (labels!=26)) if policy=="defer" else np.zeros_like(bits,dtype=bool)
        certified = np.where(hold,0,bits).astype(np.uint32)
        before[:,1:] = np.bitwise_or.accumulate(certified[:,:-1],axis=1)
        unresolved = hold & ((before & big_bucket) != big_bucket)
        y = (unresolved | ((before & bits)==0)).astype("u1")
        assert np.all(y[np.arange(batch)[:,None],np.minimum(first,HORIZON)-1][first<=HORIZON] == 1)
        data = subprocess.run([executable,str(HORIZON)],input=y.tobytes(),capture_output=True,check=True)
        crossings = np.loadtxt(io.StringIO(data.stdout.decode()),delimiter=",",dtype=int,ndmin=2)
        assert crossings.shape==(batch,len(METHODS))
        for j,result in enumerate(crossings):
            for name,t in zip(METHODS,result):
                t=int(t)
                missing = int(counts[first[j]>(t if t else HORIZON)].sum())
                pending = int(unresolved[j,:(t or HORIZON)].sum())
                records.append(dict(law=law,policy=policy,trial=start+j,method=name,declare_t=t,
                                    unseen_mass_rows=missing,unresolved=pending,population=len(bank)))
    return records


def summarize(records):
    summaries, indicators = [], {}
    for law in MASTERS:
        for policy in ("resolve","defer"):
            for method in METHODS:
                group=[r for r in records if (r["law"],r["policy"],r["method"])==(law,policy,method)]
                assert len(group)==TRIALS
                for cap in CAPS:
                    hits=[r for r in group if 0<r["declare_t"]<=cap]
                    correct=[r for r in hits if r["unseen_mass_rows"]*100<=r["population"]]
                    outcomes=np.zeros(TRIALS,dtype=np.int8)
                    outcomes[[r["trial"] for r in correct]]=1
                    indicators[law,policy,method,cap]=outcomes
                    summaries.append(dict(law=law,policy=policy,method=method,cap=cap,n=TRIALS,
                        correct=len(correct),false=len(hits)-len(correct),abstain=TRIALS-len(hits),
                        correct_unseen=sum(r["unseen_mass_rows"]>0 for r in correct),
                        correct_unresolved_unseen=sum(r["unseen_mass_rows"]>0 and r["unresolved"]>0 for r in correct),
                        mean_to_certificate=sum(min(r["declare_t"] or cap,cap) for r in group)/TRIALS))
    changes=indicators["reweighted","defer","mixture",2048]-indicators["reweighted","defer","li_native",2048]
    vals, freqs=np.unique(changes,return_counts=True)
    rng=np.random.default_rng(48120931)
    samples=rng.multinomial(TRIALS,freqs/TRIALS,size=10000)@vals/TRIALS
    return summaries, dict(estimate=float(changes.mean()), ci95=list(np.quantile(samples,[.025,.975])),
                           q09_only=int((changes==1).sum()),li_only=int((changes==-1).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("executable",type=Path)
    parser.add_argument("--banks",type=Path,default=DEFAULT_BANKS)
    args=parser.parse_args()
    executable=str(args.executable.resolve())
    checks=direct_check(executable)
    evidence=dict(direct_equation_checks=checks,models={},masters=MASTERS)
    records=[]
    for law,tag in (("natural","bank"),("reweighted","rare")):
        path=args.banks/tag/"oracle.u8"
        meta=PREVIOUS/("manifest.json" if law=="natural" else "rare-manifest.json")
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        assert digest==json.loads(meta.read_text(encoding="utf8"))["sha256"]["oracle.u8"]
        bank=np.frombuffer(raw,dtype="u1")
        counts=np.bincount(bank,minlength=27)
        for i in range(0,TRIALS,64):
            records.extend(score_batch(executable,law,bank,counts,i,64))
        evidence["models"][law]=dict(rows=len(bank),labels_sha256=digest)
    summaries, contrast=summarize(records)
    evidence["primary_paired_contrast"]=contrast
    write_rows(HERE/"campaigns.csv.gz",records)
    write_rows(HERE/"summary.csv",summaries)
    (HERE/"verification.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8")
    print(json.dumps(contrast))


if __name__=="__main__":
    main()
