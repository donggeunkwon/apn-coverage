import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = 3744
TMP = HERE.parents[1] / "build"
TMP.mkdir(exist_ok=True)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def records():
    with (HERE / "candidates.csv").open() as inp:
        ledger = list(csv.DictReader(inp))
    records = []
    for i in range(216):
        low, deep = ledger[2*i:2*i+2]
        assert low["cap"] == "16384" and deep["cap"] == "262144"
        assert low["blind_index"] == deep["blind_index"] == str(i)
        records.append((int(low["class_id"]), int(low["class_weight"]),
                        low["status"], int(low["attempts"]), deep["status"], int(deep["attempts"])))
    return records


def exact_hit(n,k):
    z=n-k
    return (400**n if k==0 else 0)+399**z*99**k+398**z*198**k >= 600*396**n


def boundaries():
    last=-1
    output=[]
    for n in range(H+1):
        while last<n and exact_hit(n,last+1):
            last+=1
        assert last<0 or exact_hit(n,last)
        output.append(last)
    return output


def main():
    with tempfile.TemporaryDirectory(dir=TMP, prefix="q09-delay-replay-") as dm:
        work=Path(dm)
        (work/"records.txt").write_text("".join(" ".join(map(str,r))+"\n" for r in records()),encoding="ascii")
        bound=boundaries()
        (work/"boundary.txt").write_text("".join(f"{b}\n" for b in bound),encoding="ascii")
        exe=work/("replay.exe" if os.name=="nt" else "replay")
        flags=["-static"] if os.name=="nt" else []
        subprocess.run(["g++","-O3","-std=c++20",*flags,str(HERE/"replay.cpp"),"-o",str(exe)],check=True)
        subprocess.run([str(exe)],cwd=work,check=True)
        for name in ("campaigns.csv","paths.csv"):
            with (work/name).open("rb") as inp, (HERE/(name+".gz")).open("wb") as raw:
                with gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as out:
                    shutil.copyfileobj(inp,out)
        metadata=dict(source_sha256=digest(HERE/"replay.cpp"),
                      individual_active_draw_boundaries=len(bound), final_max_ones=bound[-1],
                      files={name:digest(work/name) for name in ("campaigns.csv","paths.csv","boundary.txt","records.txt")})
    (HERE/"replay.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf8")
    print("32,768 matched streams, 327,680 endpoints")


if __name__=="__main__":
    main()
