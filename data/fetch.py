import csv
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent
ROOT = DATA.parent
SOURCE = ROOT / "build" / "qam-source"

KUZNETSOV = "https://raw.githubusercontent.com/KuznetsovKarazin/apn-gb-search/c63864cff55a78449397e12c78abcfaaaa7c06dc/"
QAPN = "https://zenodo.org/api/records/22010376/files/{}/content"
QAM_REPO = "https://github.com/Simon-Berg/thesis.git"
QAM_COMMIT = "c13952d2458cb692171816b483f4e8ac0c62455a"

DOWNLOADS = {
    "kuznetsov/apn_all.json": (KUZNETSOV + "data/apn_all.json",
                               "63fee0e355a01550f5301cf887d18722a4b8966544f487ca8c5e472a8af2cba2"),
    "kuznetsov/LICENSE": (KUZNETSOV + "LICENSE",
                          "79ac97ed2b47c6417b520638cb4974ee5ce268cbe1ae989c1433df7e9e90d719"),
    "qapn/QAPN-6-6": (QAPN.format("QAPN-6-6"),
                      "74fba5a5b95d16a21bbafe262041a10ba0bec5c0e4120413315d3741fae478fe"),
    "qapn/QAPN-7-7": (QAPN.format("QAPN-7-7"),
                      "d829626bacfe76b8de55d41cec43edd1708e9984ece3f750692fd69623e0e0a0"),
}
BANK = json.loads((DATA / "qam/manifest.json").read_text(encoding="utf-8"))["sha256"]
RARE = json.loads((DATA / "qam/rare-manifest.json").read_text(encoding="utf-8"))["sha256"]
DERIVED = {
    "qam/bank/blind-lut.bin": BANK["blind-lut.bin"],
    "qam/bank/oracle.u8": BANK["oracle.u8"],
    "qam/bank/refs.bin": BANK["refs.bin"],
    "qam/bank/measured-216.bin": "236e405d678902d782802896657abecfae81ec54559b2e59ba58f49257051d8b",
    "qam/rare/oracle.u8": RARE["oracle.u8"],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ok(name, expected):
    path = DATA / name
    return path.exists() and sha(path.read_bytes()) == expected


def store(name, data, expected):
    if sha(data) != expected:
        sys.exit(f"SHA-256 mismatch for data/{name}: the source has changed")
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"  data/{name}")


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "apn-coverage-artifact"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def git(*args):
    subprocess.run(["git", "-c", "core.autocrlf=false", *args], check=True)


def qam_bank():
    if not (SOURCE / ".git").exists():
        git("clone", "--quiet", "--no-checkout", QAM_REPO, str(SOURCE))
    git("-C", str(SOURCE), "checkout", "--quiet", "--detach", QAM_COMMIT)
    folder = ROOT / "build" / "qam-bank"
    subprocess.run([sys.executable, "-B", str(DATA / "qam/prepare.py"), str(SOURCE), str(folder),
                    str(ROOT / "build" / "qam-manifest.json")], check=True)
    files = {name: (folder / name).read_bytes() for name in ("blind-lut.bin", "oracle.u8", "refs.bin")}
    for name, data in files.items():
        store("qam/bank/" + name, data, DERIVED["qam/bank/" + name])

    labels = files["oracle.u8"]
    rows = [i for i, c in enumerate(labels) if c == 0]
    kept = set(sorted(rows, key=lambda i: hashlib.sha256(b"q09-rare-v1" + i.to_bytes(4, "little")).digest())
               [:(len(rows) + 63) // 64])
    rare = bytes(c for i, c in enumerate(labels) if c or i in kept)
    store("qam/rare/oracle.u8", rare, DERIVED["qam/rare/oracle.u8"])

    bank, tables = files["blind-lut.bin"], {}
    census = ROOT / "4.3-verification-deadlines/candidate-census/candidates.csv"
    with census.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["cap"] == "262144":
                start = 256 * int(row["archive_row"])
                table = bank[start:start + 256]
                if sha(table) != row["sha256"]:
                    sys.exit("candidates.csv does not match the rebuilt QAM bank")
                tables[int(row["blind_index"])] = table
    store("qam/bank/measured-216.bin", b"".join(tables[i] for i in range(216)),
          DERIVED["qam/bank/measured-216.bin"])


def main():
    todo = {n: v for n, v in DOWNLOADS.items() if not ok(n, v[1])}
    if todo or not all(ok(n, h) for n, h in DERIVED.items()):
        print("Fetching third-party data:")
    for name, (url, expected) in todo.items():
        store(name, download(url), expected)
    if not all(ok(n, h) for n, h in DERIVED.items()):
        qam_bank()
    print("Third-party data present and checked.")


if __name__ == "__main__":
    main()
