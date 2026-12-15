import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]
CROSS = Q / "3-controls/witnesses"
BASE = Q / "3-controls/witness-search/find_witness.cpp"
ODDS = Q / "data/qam/odds.hpp"
REFS = ("1.2", "1.3", "1.4", "1.5", "2.1")
BASE_SHA = "86a581b3edc5ef99a3aa33e93fed7f4f6aaee8e87eeaa0bc0e2c4a91f15b4c79"
SRC_SHA = "63fee0e355a01550f5301cf887d18722a4b8966544f487ca8c5e472a8af2cba2"
sys.path.insert(0, str(CROSS))
from check_direct import paper_values


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs():
    archive = (Q / "data/kuznetsov/apn_all.json").read_bytes()
    assert digest(archive) == SRC_SHA
    tables = [bytes(row["sbox"]) for row in json.loads(archive)["functions"]]
    assert len(tables) == len(set(tables)) == 566
    tables.sort(key=lambda row: hashlib.sha256(b"q09-open-witness-1212\x00" + row).digest())
    hist = [paper_values(x) for x in range(256)]
    references = [bytes(v[k] for v in hist) for k in REFS]
    return tables, references


def instrument():
    raw = BASE.read_bytes()
    assert digest(raw) == BASE_SHA
    code = raw.decode("ascii").split("int main() {")[0]
    m = "    const Function &f, &g;"
    a = "        for (unsigned y : matches[x]) {"
    assert code.count(m) == code.count(a) == 1
    code = code.replace(m, m+"\n    unsigned attempts = 0, limit = 0;\n    struct LimitReached {};")
    code = code.replace(a, a+"\n            if (attempts == limit) throw LimitReached{};\n            ++attempts;")
    return code.encode("ascii")


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    tables, refs = inputs()
    files = {"candidates.bin": b"".join(tables), "references.bin": b"".join(refs),
             "polar_search.hpp": instrument(), "odds.hpp": ODDS.read_bytes(),
             "solver.cpp": (HERE/"solver.cpp").read_bytes()}
    metadata = {"source_sha256":SRC_SHA, "reference_id_order":REFS,
                "solver_base_sha256":BASE_SHA, "files":{k:digest(v) for k,v in files.items()}}
    files["job.json"] = json.dumps(metadata, indent=2).encode("ascii")
    with zipfile.ZipFile(out/"job.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path, data in files.items():
            z.writestr(path, data)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
