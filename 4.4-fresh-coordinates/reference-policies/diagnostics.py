import csv,gzip,json
from collections import Counter
from itertools import groupby
import numpy as np
from prepare import D,H,N,make,source_data,sha
from score import save

def main():
    refs,weights=source_data()
    manifest=json.loads((D/"input_manifest.json").read_text())
    with (D/"graded_endpoints.csv").open() as f:
        endpoints={(int(r["host"]),int(r["trial"])):r for r in csv.DictReader(f)
                   if (r["arm"],r["policy"],r["limit_ns"])==("full","dynamic","45000000000")}
    out=[]; global_tables=set()
    for h in (1,2):
        for t in range(N):
            cls,mats=make(h,t,refs,weights); tables=mats[2]
            assert sha(tables.tobytes())==manifest["hosts"][str(h)][f"full-{t}.bin"]
            digests={sha(v.tobytes()) for v in tables}
            assert len(digests)==H and not (digests & global_tables)
            global_tables.update(digests)
            end=endpoints[h,t]; end_t=int(end["draws"])
            with gzip.open(D/f"server{h}_trace-{t}.csv.gz","rt") as f:
                rows=[r for r in csv.DictReader(f) if r["arm"]=="full" and r["policy"]=="dynamic" and int(r["t"])<=end_t]
            assert len(rows)==end_t
            promotions={}
            clean=[]
            for row in rows:
                j=int(row["t"]); c=int(cls[j-1])
                if row["action"]=="P":
                    assert c not in promotions; promotions[c]=j
                if row["action"]=="D" and j<end_t and c in promotions:
                    clean.append(j)
            rare_unseen=0 not in cls[:end_t]
            success=end["correct"]=="1"
            out.append(dict(host=h,trial=t,draws=end_t,correct=int(success),rare_unseen=int(rare_unseen),prior_timeout_matching_visited_class=len(clean),
                            first_such_draw=clean[0] if clean else "",joint=int(success and rare_unseen and bool(clean))))
    save("primary_path_audit.csv",out)
    print("distinct unique tables across streams",len(global_tables));print("rare and joint",sum(r['correct'] and r['rare_unseen'] for r in out),sum(r['joint'] for r in out))
if __name__=="__main__":
    main()
