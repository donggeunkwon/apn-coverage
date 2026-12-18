# Guide to the artifact for *Stopping APN Function Searches with Incomplete Equivalence Tests*

Run the commands from the repository root. The binomial calculation works offline. The verification programs retrieve public data on the first run unless local copies are supplied.

## Verify Table 1 and the four printed representatives

With Python 3.11 or later, run

```sh
python3 -B appendix-check/verify.py
```

This checks all 566 record assignments, the signature hashes in Table VI of Kuznetsov's paper and the four EA witnesses for its Table VII. Expected targets in our Table 1 are C, E, D and D, in that order. The script verifies 1,024 equalities and checks for byte-identical matches in the release. The four extra maps are in `appendix-check/table-vii.csv`. See [the verification notes](appendix-check/README.md) for the data formats and offline options.

To verify the 566 source-to-polynomial maps in `3-controls/witnesses/composed.csv`, run

```sh
bash run.sh fetch
python3 -B 3-controls/witnesses/check_direct.py
```

The second command checks both invertible matrices per record and the identity in Eq. (4) for each of the 144,896 record-input pairs. If the original `apn_all.json` file is already available, the checker also accepts the directory containing it as a positional argument.

## Recompute analyses and repeat timing experiments

See [README.md](README.md) for dependencies and the experiment directory layout. Run `bash run.sh` to fetch pinned inputs and recompute the analyses. The additional check of the printed representatives has its own command above. Run `bash run.sh servers` on Linux to repeat the timing experiments of Sections 4.4–4.6. This runs both sets of jobs locally. CPU deadlines can produce different declaration times across runs.

## Reproduce the score-only bound in Proposition 3

Run this offline check with Python 3.11 or later from the repository root.

~~~sh
python3 -B score_ceiling.py
~~~

The CSV output is also in score_ceiling.csv. Counts use integer arithmetic before rounding. The column ceiling_percent gives the maximum probability of a declaration by a single horizon, as a percentage, for the same rule applied to the two fixed-catalog controls. The critical count c and randomization probability gamma are used for k below 6 only. For k at least 6 the upper bound equals the risk level. 

## Data and calculations for the figures and tables

| Article item | Input or calculation |
|---|---|
| Table 1 | 3-controls/witnesses/composed.csv, 3-controls/table1-editions and appendix-check |
| Figure 1 | The default curve uses 100 times p_declare in 3-controls/control-probabilities/control_grid.csv for population eight and k from 0 to 8. The upper curve uses ceiling_percent at H=3744 in score_ceiling.csv. The combined data are in control-points.csv. |
| Figure 2 | The curves use rho=(b-p)/(1-p) in Section 2.4 at b=0.007215557786697091 and b=0.0199. See 4.4-fresh-coordinates/fixed24-bound/bounds.json. |
| Table 2 | Study design for Sections 4.1 through 4.6 |
| Table 3 | 4.1-remaining-mass |
| Tables 4 and 5 | 4.2-activation, including long-horizon/summary.csv for the second set of streams |
| Table 6 | 4.3-verification-deadlines |
| Table 7 | 4.4-fresh-coordinates, including complete-anchors and reference-policies |
| Table 8 | 4.5-spectral-collision |
| Table 9 | 4.6-other-class-laws/class-law-simulation/sensitivity.csv |
| Table 10 | Interpretive summary of Sections 2 through 4 |

CPU budgets refer to verification and testing on pregenerated streams. Repeating timed trials can change which comparisons finish. See [README.md](README.md) for software requirements and data integrity checks.
