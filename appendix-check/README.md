# Checking the published representatives in Section 3.1

Run this command from the artifact root with Python 3.11 or later. It uses the standard library and reads external inputs into memory.

```sh
python3 -B appendix-check/verify.py
```

The checker matches the signature hashes and group sizes in [Kuznetsov, Table VI](https://arxiv.org/html/2606.11967v2#A1.T6) to the six release identifiers. It then checks that every release record has the same assignment in `3-controls/witnesses/composed.csv`.

| Table VI and our Table 1 | Release ID | Tables | Edel–Pott 2008 row |
|---|---|---:|---|
| A | CLASS-001 | 362 | 2.1 |
| B | CLASS-004 | 72 | 1.5 |
| C | CLASS-006 | 36 | 1.3 |
| D | CLASS-003 | 30 | 1.4 |
| E | CLASS-005 | 36 | 1.1 |
| F | CLASS-002 | 30 | 1.2 |

The four lookup tables printed in [Table VII](https://arxiv.org/html/2606.11967v2#A1.T7) map to our groups **C, E, D, D**, respectively. The expected output reports 1,024 equalities and zero byte-for-byte matches against the 566 released tables.

Each row of `table-vii.csv` records the printed label, SHA-256 of the 256 bytes in input order, target group, three matrices and the constant byte. Each matrix contains eight hexadecimal byte images of the basis 01, 02, 04, 08, 10, 20, 40, 80 in that order. The checker uses the field arithmetic in `3-controls/witnesses/check_direct.py` to test the invertibility of A and B and the identity `P(Ax) = B F(x) XOR Cx XOR c0` for every input. Here F is the printed table and P is its target polynomial in our Table 1.

For offline use, supply local copies of the [arXiv v2 HTML](https://arxiv.org/html/2606.11967v2), [classification report](https://raw.githubusercontent.com/KuznetsovKarazin/apn-gb-search/c63864cff55a78449397e12c78abcfaaaa7c06dc/data/found_apn_classes_report.json) and [release records](https://raw.githubusercontent.com/KuznetsovKarazin/apn-gb-search/c63864cff55a78449397e12c78abcfaaaa7c06dc/data/apn_all.json).

```sh
python3 -B appendix-check/verify.py --html 2606.11967v2.html --report found_apn_classes_report.json --release apn_all.json
```

The default run uses `data/kuznetsov/apn_all.json` if available. To check all 144,896 release equalities separately, run `python3 -B 3-controls/witnesses/check_direct.py` after `bash run.sh fetch`.
