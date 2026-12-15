import hashlib
import importlib.util
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
Q = D.parents[1]
ROOT = Q
FRESH = Q / "4.4-fresh-coordinates/reference-policies"
SOLVER = Q / "4.3-verification-deadlines/verifier"
JOBS = ROOT / "build/complete-anchors"
BANK = ROOT / "data/qam/bank/refs.bin"
RARE = Q / "data/qam/rare-manifest.json"
POLICIES = ("fixed27", "dynamic")
TABLE5_OMITTED = (0, 9, 18)
SENT_COMMON = ("references.bin", "polar_search.hpp", "solver_pre.hpp", "odds.hpp", "runner.cpp", "host.sh")
ANALYSIS = ("prepare.py", "score.py", "run_hosts.py", )


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fresh = load("q09_table5_fresh_prepare", FRESH / "prepare.py")
H, N, ARM, SEED = fresh.H, fresh.N, fresh.ARM, fresh.BASE
sha, expand, make, source_data = fresh.sha, fresh.expand, fresh.make, fresh.source_data

RUNNER_EDITS = (
    ('Policies{"R","K","fixed","dynamic"};', 'Policies{"R","K","fixed27","dynamic"};'),
    ('read_tables("references.bin",24);', 'read_tables("references.bin",27);'),
    ("for(unsigned j=0;j<4;++j) run(host,trial,arm,(trial+host+j)%4,data,refs,out,ends);",
     "for(unsigned j=0;j<2;++j) run(host,trial,arm,2+(trial+host+j)%2,data,refs,out,ends);"),
)


def derived_runner():
    text = (FRESH / "runner.cpp").read_bytes().decode("ascii")
    for old, new in RUNNER_EDITS:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text.encode("ascii")


def verifier_files():
    saved = list(sys.path)
    try:
        helper = load("q09_solver_prepare", SOLVER / "prepare.py")
    finally:
        sys.path[:] = saved
    header = helper.instrument().decode("ascii")
    header = header.replace("    unsigned attempts = 0, limit = 0;",
                            "    unsigned attempts = 0, limit = 0;\n    std::uint64_t stop_at=0;\n    struct ClockReached {};")
    header = header.replace("            if (attempts == limit) throw LimitReached{};",
                            "            if (!(attempts&63u) && cpu_ns()>stop_at) throw ClockReached{};\n"
                            "            if (attempts == limit) throw LimitReached{};")
    assert header.count("throw ClockReached{}") == 1
    solver = (SOLVER / "solver.cpp").read_text().split("int main(int argc,char** argv) {")[0]
    return {"polar_search.hpp": ("#include <cstdint>\nstd::uint64_t cpu_ns();\n" + header).encode(),
            "solver_pre.hpp": solver.encode(), "odds.hpp": helper.ODDS.read_bytes()}


def common_files(ref, table5):
    assert (D / "runner.cpp").read_bytes() == derived_runner(), "runner.cpp differs from the registered edits"
    files = {"references.bin": ref.tobytes(), **verifier_files(),
             "runner.cpp": (D / "runner.cpp").read_bytes(), "host.sh": (D / "host.sh").read_bytes()}
    files = {name: files[name] for name in SENT_COMMON}
    kept = [c for c in range(27) if c not in TABLE5_OMITTED]
    assert sha(ref[kept].tobytes()) == table5["hosts"]["1"]["references.bin"]
    return files


def read_only_sources():
    paths = [FRESH / name for name in ("prepare.py", "runner.cpp", "host.sh", "score.py", "input_manifest.json",
                                       "graded_endpoints.csv", "summary.csv")]
    paths += [FRESH / f"server{h}_{kind}-{t}.{ext}" for h in (1, 2) for t in range(N)
              for kind, ext in (("end", "csv"), ("trace", "csv.gz"))]
    paths += [FRESH / f"server{h}_metadata.txt" for h in (1, 2)]
    paths += [SOLVER / "prepare.py", SOLVER / "solver.cpp", Q / "3-controls/witness-search/find_witness.cpp",
              Q / "data/qam/odds.hpp", RARE, BANK]
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in paths}


def main():
    assert sys.flags.dont_write_bytecode, "run as python -B"
    ref, weights = source_data()
    rare = json.loads(RARE.read_text())
    assert sha(ref.tobytes()) == sha(BANK.read_bytes()) == rare["sha256"]["refs.bin"]
    table5 = json.loads((FRESH / "input_manifest.json").read_text())
    assert (table5["seed"], table5["horizon"], table5["trials_per_host"]) == (SEED, H, N)
    common = common_files(ref, table5)
    manifest = {"experiment": "q09-coverage/r3-review-20261213/fixed27", "seed": SEED, "horizon": H,
                "trials_per_host": N, "arms": list(ARM), "policies": list(POLICIES),
                "analysis_sha256": {name: sha((D / name).read_bytes()) for name in ANALYSIS},
                "read_only_sources_sha256": read_only_sources(), "hosts": {}, "local_oracle_sha256": {}}
    JOBS.mkdir(parents=True, exist_ok=True)
    for host in (1, 2):
        files = dict(common)
        for trial in range(N):
            classes, arms = make(host, trial, ref, weights)
            for name, tab in zip(ARM, arms):
                data = tab.tobytes()
                assert sha(data) == table5["hosts"][str(host)][f"{name}-{trial}.bin"], (host, trial, name)
                files[f"{name}-{trial}.bin"] = data
            label = classes.tobytes()
            old = ROOT / f"build/reference-policies/oracle-{host}-{trial}.bin"
            if old.exists():
                assert old.read_bytes() == label, old
            (JOBS / f"oracle-{host}-{trial}.bin").write_bytes(label)
            manifest["local_oracle_sha256"][f"oracle-{host}-{trial}.bin"] = sha(label)
        assert list(files) == list(table5["hosts"][str(host)])
        path = JOBS / f"host{host}"
        path.mkdir(exist_ok=True)
        for name, data in files.items():
            (path / name).write_bytes(data)
        manifest["hosts"][str(host)] = {name: sha(data) for name, data in files.items()}
    (D / "input_manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("ascii"))
    print("bundles:", JOBS)
    print("arm files reproduced:", 2 * N * len(ARM), "of", 2 * N * len(ARM))
    print("input_manifest.json sha256:", sha((D / "input_manifest.json").read_bytes()))


if __name__ == "__main__":
    main()
