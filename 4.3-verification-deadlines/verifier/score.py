import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

from prepare import CROSS, HERE, REFS, inputs, paper_values
from check_direct import apply_columns

CAPS = (64, 1024, 16384)
X = np.arange(256, dtype=np.int32)
DIFF = np.bitwise_xor.outer(X[1:], X)
PARITY = np.array([int(x).bit_count() % 2 for x in range(256)], dtype=np.uint8)
ORDER = np.arange(1, 256, dtype=np.int32)


def integer_odds(raw):
    f = np.frombuffer(raw, dtype=np.uint8)
    basis = np.left_shift(1, np.arange(8))
    polar = (f[DIFF[:, basis]] ^ f[basis][None, :] ^ f[1:, None] ^ f[0])
    normals = np.ones((255, 255), dtype=bool)
    for i in range(8):
        normals &= PARITY[polar[:, i, None] & ORDER[None, :]] == 0
    assert np.all(np.sum(normals, axis=1) == 1)
    ortho = np.r_[0, 1 + np.argmax(normals, axis=1)]
    values = ortho[None, :] ^ ortho[DIFF]
    cells = np.bincount((values + np.arange(255)[:,None]*256).ravel(), minlength=255*256)
    return tuple(np.bincount(cells, minlength=257).tolist())


def verify_equality(raw, reference, a, b, c, c0):
    aa, bb, cc = [apply_columns(v) for v in (a, b, c)]
    assert len(set(aa)) == len(set(bb)) == 256
    for x in range(256):
        assert reference[aa[x]] == bb[raw[x]] ^ cc[x] ^ c0


def write_rows(path, rows):
    with path.open("w", newline="", encoding="ascii") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(folder, caps):
    with (CROSS/"composed.csv").open(encoding="ascii",newline="") as f:
        lookup = {r["source_sha256"]:r for r in csv.DictReader(f)}
    tables, refs = inputs()
    possible = [integer_odds(t) for t in refs]
    assert len(set(possible)) == len(REFS)
    six_refs = {k:bytes(paper_values(x)[k] for x in range(256)) for k in ("1.1",*REFS)}
    true_ids, shortlist, digests = [], [], []
    for raw in tables:
        h = hashlib.sha256(raw).hexdigest()
        cert = lookup[h]
        k = cert["ep_row"]
        assert cert["target_sha256"] == hashlib.sha256(six_refs[k]).hexdigest()
        verify_equality(raw,six_refs[k],*([int(cert[c+str(i)]) for i in range(8)] for c in "ABC"),int(cert["c0"]))
        true_ids.append(k)
        candidate_odds = integer_odds(raw)
        shortlist.append(sum(1<<i for i,s in enumerate(possible) if s==candidate_odds))
        digests.append(h)
    assert len(tables) == len(lookup) == 566 and true_ids.count("1.1")==36
    meta=json.loads((folder/"run_metadata.json").read_text(encoding="utf-8"))
    expected={}
    by_class=defaultdict(Counter)
    outcomes=[]
    timing=[]
    n_w=0
    for hi, (host,info) in enumerate(meta["hosts"].items()):
        path=folder/(host+".csv")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info["profile_sha256"]
        rows=list(csv.DictReader(path.open(encoding="ascii",newline="")))
        assert len(rows)==len(caps)*len(tables)
        costs=defaultdict(list)
        seen=set()
        for rec in rows:
            i,cap=int(rec["blind_index"]),int(rec["cap"])
            query=(i,cap)
            assert query not in seen and 0<=i<len(tables) and cap in caps
            seen.add(query)
            row_ns=int(rec["row_cpu_ns"]);screen_ns=int(rec["screen_cpu_ns"])
            assert 0<screen_ns<=row_ns and 0<=int(rec["attempts"])<=cap
            costs[cap].append(row_ns)
            assert int(rec["shortlist_mask"])==shortlist[i]
            k=true_ids[i]
            inside=int(k in REFS)
            status=rec["status"]
            if status=="W":
                j=int(rec["ref_index"])
                assert inside and REFS[j]==k and shortlist[i]&(1<<j)
                verify_equality(tables[i],refs[j],*(bytes.fromhex(rec[c]) for c in "ABC"),int(rec["c0"]))
                n_w+=1
            elif status=="N":
                assert not inside and not shortlist[i] and int(rec["attempts"])==0
            elif status=="U":
                assert shortlist[i] and int(rec["attempts"])>0
            else:
                raise AssertionError(status)
            assert int(status!="W")>=int(not inside)
            result=tuple(rec[key] for key in rec if key not in ("screen_cpu_ns","row_cpu_ns"))
            if hi==0:
                expected[query]=result
                by_class[k,cap][status]+=1
                outcomes.append(dict(blind_index=i,source_sha256=digests[i],true_ep_row=k,true_old=inside,cap=cap,status=status,attempts=int(rec["attempts"])))
            else:
                assert result==expected[query]
        for cap, times in sorted(costs.items()):
            ordered=np.sort(times)
            timing.append(dict(host=host,cap=cap,n=len(times),row_cpu_total_ns=int(ordered.sum()),
                reference_setup_ns=info["setup_cpu_ns"],index_plus_one_sweep_ns=info["setup_cpu_ns"]+int(ordered.sum()),
                mean_ms=np.mean(ordered)/1e6,median_ms=np.median(ordered)/1e6,p95_ms=float(np.quantile(ordered,.95))/1e6))
    if caps==(262144,):
        for host in meta["hosts"]:
            with (HERE/(host+".csv")).open(newline="") as f:
                previous={int(r["blind_index"]):r for r in csv.DictReader(f) if r["cap"]=="16384"}
            with (folder/(host+".csv")).open(newline="") as f:
                for r in csv.DictReader(f):
                    old=previous[int(r["blind_index"])]
                    if old["status"] in ("W","N"):
                        assert all(old[k]==r[k] for k in ("status","attempts","shortlist_mask","ref_index","A","B","C","c0"))
                    else:
                        assert int(r["attempts"])>=int(old["attempts"])
    outcomes.sort(key=lambda r:(r["blind_index"],r["cap"]))
    for i in range(len(tables)):
        found=False
        first=None
        for cap in caps:
            rec=outcomes[i*len(caps)+caps.index(cap)]
            assert not found or rec["status"]=="W"
            if rec["status"]=="W":
                if found: assert rec["attempts"]==first
                first=rec["attempts"];found=True
    classes=[dict(true_ep_row=k,true_old=int(k in REFS),cap=cap,**{st:n[st] for st in ("W","U","N")})
             for (k,cap),n in sorted(by_class.items())]
    write_rows(folder/"outcomes.csv",outcomes)
    write_rows(folder/"by_class.csv",classes)
    write_rows(folder/"timing.csv",timing)
    totals=[dict(cap=cap,**{s:sum(int(r[s]) for r in classes if r["cap"]==cap) for s in ("W","U","N")}) for cap in caps]
    summary=dict(population=566,references=list(REFS),truth_inside=530,truth_outside=36,totals=totals,
       false_known=0,false_outside=0,unresolved_outside=0,host_nontiming_mismatch=0,
       original_truth_certificates_verified=566,positive_witness_checks_including_both_hosts=n_w,
       new_witness_equalities=n_w*256,independent_odds_inputs=566+len(REFS),
       timing_unit="Linux single-thread CPU, one uncached timed classification per row, cap and host")
    (folder/"verification.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--followup", action="store_true")
    mode=parser.parse_args().followup
    main(HERE/"followup" if mode else HERE, (262144,) if mode else CAPS)
