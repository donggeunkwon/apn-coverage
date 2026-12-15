import csv,json
import numpy as np
from prepare import D,H,N,source_data,make,sha
from score import crossing,save
ref,weights=source_data()
tot=int(weights.sum())
manifest=json.loads((D/"input_manifest.json").read_text())
rows=[]
for host in (1,2):
    for t in range(N):
        cl,tables=make(host,t,ref,weights)
        assert sha(tables[2].tobytes())==manifest["hosts"][str(host)][f"full-{t}.bin"]
        for name in ("all_classes","fixed24_perfect","raw_distinct"):
            seen=set(); zero=n=ones=0; last=H; reason="horizon"
            mass=tot
            for j,c in enumerate(cl,1):
                y=int(c not in seen or name=="raw_distinct" or (name=="fixed24_perfect" and c in (0,9,18)))
                if c not in seen: mass-=int(weights[c]); seen.add(c)
                if zero>=64:
                    n+=1;ones+=y
                zero=0 if y else zero+1
                if j%16==0 and crossing(n,ones):
                    last=j; reason="crossing";break
            rows.append(dict(host=host,trial=t,policy=name,draws=last,reason=reason,active=n,active_ones=ones,
                             remaining_rows=mass,correct=int(reason=="crossing" and mass*100<=tot),false=int(reason=="crossing" and mass*100>tot)))
save("ideal_label_control.csv",rows)
for name in ("all_classes","fixed24_perfect","raw_distinct"):
    rr=[r for r in rows if r["policy"]==name]; print(name,sum(r["correct"] for r in rr),sum(r["false"] for r in rr),[r["draws"] for r in rr])
