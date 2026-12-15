import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
Q = D.parents[1]
ROOT = Q
JOBS = ROOT / "build/reference-policies"
BANK = ROOT / "data/qam/bank"
H = 8192
N = 8
ARM = ("mask", "rotation", "full")
BASE = 2026121261

def sha(data):
    return hashlib.sha256(data).hexdigest()

def generator(host, trial, component):
    return np.random.default_rng(np.random.SeedSequence([BASE, host, trial, component]))

def expand(cols):
    table = np.zeros((len(cols), 256),dtype=np.uint8)
    for j in range(8):
        end = 1 << j
        table[:, end:2*end] = table[:, :end] ^ cols[:, j, None]
    return table

def gl(rng, n):
    span = np.zeros((n, 256), dtype=np.uint8)
    hit = np.zeros((n, 256), dtype=bool)
    hit[:, 0] = True
    rows = np.arange(n)
    for j in range(8):
        x = rng.integers(256, size=n, dtype=np.uint8)
        bad = hit[rows,x]
        while np.any(bad):
            x[bad] = rng.integers(256,size=int(bad.sum()),dtype=np.uint8)
            bad = hit[rows,x]
        size = 1 << j
        v = span[:, :size] ^ x[:, None]
        span[:, size:2*size] = v
        hit[rows[:, None],v] = True
    return span

def source_data():
    ref = np.frombuffer((BANK/"refs.bin").read_bytes(),dtype=np.uint8).reshape(27,256)
    rare=json.loads((Q/"data/qam/rare-manifest.json").read_text())["counts"]
    weights=np.array([rare[str(c)] for c in range(27)])
    assert len(set(map(bytes,ref)))==27 and weights.sum()==194770
    return ref,weights

def make(host,trial,ref,weights):
    x=np.arange(256,dtype=np.uint16)
    rows=np.arange(H)[:,None]
    classes=np.searchsorted(np.cumsum(weights),generator(host,trial,0).integers(194770,size=H),side="right")
    masks=generator(host,trial,1).integers(256,size=(H,9),dtype=np.uint8)
    masks=expand(masks[:,:8]) ^ masks[:,8,None]
    base=ref[classes]
    rout=gl(generator(host,trial,2),H)
    r=generator(host,trial,3).integers(8,size=(H,1))
    rx=(((x<<r)|(x>>(8-r)))&255).astype(np.uint8)
    gx=gl(generator(host,trial,4),H)
    return classes.astype("u1"),[base^masks,rout[rows,base[rows,rx]]^masks,rout[rows,base[rows,gx]]^masks]

def main():
    ref,weights=source_data()
    JOBS.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location("fresh_old",Q/"4.3-verification-deadlines/verifier/prepare.py")
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    header=helper.instrument().decode("ascii")
    header=header.replace("    unsigned attempts = 0, limit = 0;","    unsigned attempts = 0, limit = 0;\n    std::uint64_t stop_at=0;\n    struct ClockReached {};")
    header=header.replace("            if (attempts == limit) throw LimitReached{};","            if (!(attempts&63u) && cpu_ns()>stop_at) throw ClockReached{};\n            if (attempts == limit) throw LimitReached{};")
    assert header.count("throw ClockReached{}")==1
    solver=(Q/"4.3-verification-deadlines/verifier/solver.cpp").read_text().split("int main(int argc,char** argv) {")[0]
    manifest={"seed":BASE,"horizon":H,"trials_per_host":N,"hosts":{}}
    for host in (1,2):
        path=JOBS/f"host{host}"
        path.mkdir(exist_ok=True)
        files={"references.bin":ref[[k for k in range(27) if k not in (0,9,18)]].tobytes(),
               "polar_search.hpp":("#include <cstdint>\nstd::uint64_t cpu_ns();\n"+header).encode(),
               "solver_pre.hpp":solver.encode(),"odds.hpp":helper.ODDS.read_bytes(),
               "runner.cpp":(D/"runner.cpp").read_bytes(),"host.sh":(D/"host.sh").read_text().encode()}
        for trial in range(N):
            classes,arms=make(host,trial,ref,weights)
            (JOBS/f"oracle-{host}-{trial}.bin").write_bytes(classes.tobytes())
            for name,tab in zip(ARM,arms):
                files[f"{name}-{trial}.bin"]=tab.tobytes()
        manifest["hosts"][str(host)]={k:sha(v) for k,v in files.items()}
        for k,v in files.items():
            (path/k).write_bytes(v)
    (D/"input_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":
    main()
