# Artifact: Stopping APN Function Searches with Incomplete Equivalence Tests

Requirements: Python 3.11+, NumPy, SciPy, g++ (C++20), bash, git, and internet access for the first run.

## Run

```sh
bash run.sh           # fetch the public data, then recompute the base analyses
bash run.sh fetch     # only fetch and check the third-party data
bash run.sh servers   # rebuild the server inputs and rerun the live campaigns (Linux, several hours)
```

Results are written next to the scripts that produce them; scratch files go to `build/`.

The verification scripts check the data against the recorded SHA-256 checksums. These checks cover the data only. The distributed source files may differ from those used for the timing measurements.

## Third-party data

The third-party datasets are available from their original sources. `data/fetch.py` downloads them from the
original sources at fixed versions, rebuilds the files derived from them, and stops unless every
SHA-256 matches the value used in the paper:

- O. Kuznetsov, apn-gb-search (MIT): the 566 tables of Sect. 3.1 -> `data/kuznetsov/`
- C. Beierle et al., Classification of quadratic APN functions up to EA-equivalence,
  Zenodo, https://doi.org/10.5281/zenodo.22010376 (CC BY 4.0): QAPN-6-6 and QAPN-7-7 -> `data/qapn/`
- S. Berg, https://github.com/Simon-Berg/thesis: the 27 QAM classes, rebuilt by
  `data/qam/prepare.py` -> `data/qam/bank/` and `data/qam/rare/`

## Layout

```
data/                         fetch.py and the QAM bank builder; third-party data is fetched here
3-controls/                   Sect. 3: EA witnesses, withheld witnesses (Fig. 1), Gold control, Table 1
4.1-remaining-mass/           Sect. 4.1, Table 3
4.2-activation/               Sect. 4.2, Tables 4 and 5 and the gate and warm-up sensitivity
4.3-verification-deadlines/   Sect. 4.3, Table 6 and the verifier
4.4-fresh-coordinates/        Sect. 4.4, Table 7
4.5-spectral-collision/       Sect. 4.5, Table 8
4.6-other-class-laws/         Sect. 4.6, Table 9, trim generator and 39 simulated laws
reproduce.py                  helper used by run.sh
```

See [START-HERE.md](START-HERE.md) for verification commands and the data behind each figure and table.
