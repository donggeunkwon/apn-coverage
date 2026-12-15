#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-}
for c in python3 python; do
  [ -z "$PY" ] && "$c" -c 'import numpy, scipy' >/dev/null 2>&1 && PY=$c
done
[ -n "$PY" ] || { echo "Python 3 with NumPy and SciPy not found (set PYTHON=...)"; exit 1; }
run() { echo "+ $*"; "$PY" -B "$@"; }
mkdir -p build

fetch() { run data/fetch.py; }

local_results() {
  fetch
  run 3-controls/table1-editions/check_editions.py
  run 3-controls/witnesses/check_direct.py
  run reproduce.py controls
  run 3-controls/control-probabilities/control_grid.py
  run 3-controls/betting-alternatives/compare.py
  run reproduce.py remaining-mass
  g++ -std=c++20 -O3 4.2-activation/mixtures/restart.cpp -o build/mixtures-restart
  g++ -std=c++20 -O3 4.2-activation/restarting-baseline/compare.cpp -o build/baseline-restart
  run 4.2-activation/mixtures/run.py build/mixtures-restart build/baseline-restart
  run 4.2-activation/long-horizon/run.py
  run 4.2-activation/gate-sensitivity/sensitivity.py
  run 4.3-verification-deadlines/byte-repeats/active_replay.py
  run 4.3-verification-deadlines/byte-repeats/fixed_draw_byte_only.py
  run 4.3-verification-deadlines/candidate-census/analyze.py
  run 4.3-verification-deadlines/live-search/profile-comparison/compare.py
  run 4.3-verification-deadlines/live-search/timing.py
  run 4.3-verification-deadlines/budget-reanalysis/analyze.py
  run 4.3-verification-deadlines/untimed-replay/run.py
  run 4.3-verification-deadlines/live-search/audit/grade.py
  run 4.4-fresh-coordinates/fixed24-bound/check_bounds.py
  run 4.4-fresh-coordinates/reference-policies/score.py
  run 4.4-fresh-coordinates/reference-policies/oracle_control.py
  run 4.4-fresh-coordinates/reference-policies/diagnostics.py
  run reproduce.py complete-anchors
  run 4.4-fresh-coordinates/complete-anchors/diagnostics.py
  run reproduce.py gold-collision
  run 4.5-spectral-collision/gold-collision/expectations.py
  run reproduce.py trim-stopping
  run 4.6-other-class-laws/trim-generator/stopping/expectations.py
  (cd 4.6-other-class-laws/trim-generator &&
     "$PY" -B run.py v1 && "$PY" -B score.py v1 && "$PY" -B run.py main && "$PY" -B score.py main &&
     "$PY" -B obstruction.py)
  run 4.6-other-class-laws/class-law-simulation/run.py
  run 4.6-other-class-laws/class-law-simulation/exact.py
}

servers() {
  fetch
  run 4.4-fresh-coordinates/reference-policies/prepare.py
  run reproduce.py complete-anchors
  run reproduce.py gold-collision
  run reproduce.py trim-stopping
  for job in reference-policies complete-anchors gold-collision trim-stopping; do
    for host in 1 2; do
      (cd "build/$job/host$host" && sh host.sh "$host" > "results-$host.tar")
    done
  done
}

case "${1:-}" in
  "") local_results ;;
  fetch) fetch ;;
  servers) servers ;;
  *) echo "usage: bash run.sh [fetch|servers]" >&2; exit 1 ;;
esac
