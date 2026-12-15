import json
from collections import Counter
from itertools import groupby

import numpy as np

from active_replay import BANK, HORIZON, RUN, Quiet64, digest, load_bank, read_rows, write_csv


def main():
    tables, _ = load_bank()
    manifest = json.loads((RUN / "input_manifest.json").read_text())
    assert (manifest["seed_master"], manifest["host_trials"], manifest["horizon"]) == (2026121257, 32, HORIZON)
    verification = json.loads((RUN / "audit/verification.json").read_text())
    assert digest((RUN / "input_manifest.json").read_bytes()) == verification["input_manifest_sha256"]
    weights = json.loads((RUN.parents[1] / "data/qam/rare-manifest.json").read_text())["counts"]
    archive_labels = (BANK / "oracle.u8").read_bytes()
    assert digest(archive_labels) == verification["source_archive_sha256"]["oracle.u8"]
    counts = Counter(archive_labels)
    assert counts[0] == 2127
    counts[0] = 34
    assert counts == {int(k): v for k, v in weights.items()}
    boundaries = np.cumsum([counts[k] for k in range(27)])
    assert boundaries[-1] == 194770
    labels = {}
    for row in read_rows(RUN.parent / "candidate-census/candidates.csv"):
        if int(row["cap"]) == 262144:
            i = int(row["blind_index"])
            labels[i] = archive_labels[int(row["archive_row"])]
            assert labels[i] == int(row["class_id"])
    by_class = np.array([[i for i in sorted(tables) if labels[i] == k] for k in range(27)])
    assert by_class.shape == (27, 8)

    results = []
    for host in (1, 2):
        streams = []
        commit = manifest["hosts"][str(host)]
        for trial in range(32):
            seed = np.random.SeedSequence([manifest["seed_master"], host, trial])
            rng = np.random.Generator(np.random.PCG64(seed))
            classes = np.searchsorted(boundaries, rng.integers(194770, size=HORIZON), side="right")
            sequence = by_class[classes, rng.integers(8, size=HORIZON)].astype(np.uint8).tobytes()
            assert len(sequence) == HORIZON and digest(sequence) == commit["trial_sha256"][trial]
            streams.append(sequence)

            score = Quiet64()
            seen, visited_classes = set(), set()
            for t, i in enumerate(sequence, 1):
                table = tables[i]
                score.step(t, int(table not in seen))
                seen.add(table)
                visited_classes.add(labels[i])
                if score.first:
                    break
            missing = sum(v for k, v in counts.items() if k not in visited_classes)
            correct = bool(score.first) and 100 * missing <= sum(counts.values())
            results.append(dict(host=host, trial=trial, stream_sha256=digest(sequence), draws=t,
                                active_n=score.n, active_y=score.ones, crossing_draw=score.first,
                                missing_rows_at_endpoint=missing, correct=int(correct),
                                false=int(bool(score.first) and not correct), no_decision=int(not score.first)))
        assert digest(b"".join(streams)) == commit["streams_sha256"]
        files_seen = set()
        log = RUN / f"server{host}_draws.csv.gz"
        assert digest(log.read_bytes()) == verification["provenance"][str(host)]["sha256"]["draws.csv.gz"]
        for key, rows in groupby(read_rows(log), key=lambda r: (int(r["trial"]), int(r["ms"]))):
            trial, ms = key
            assert key not in files_seen
            files_seen.add(key)
            for t, row in enumerate(rows, 1):
                assert int(row["host"]) == host and int(row["t"]) == t and int(row["row"]) == streams[trial][t - 1]
        assert files_seen == {(trial, ms) for trial in range(32) for ms in (8, 32)}
    assert len({r["stream_sha256"] for r in results}) == 64
    summary = dict(streams=len(results), draw_horizon=HORIZON,
                   **{k: sum(r[k] for r in results) for k in ("correct", "false", "no_decision")})
    assert sum(summary[k] for k in ("correct", "false", "no_decision")) == len(results)
    write_csv("byte_only_fixed_draw_streams.csv", results)
    write_csv("byte_only_fixed_draw_summary.csv", [summary])
    print(summary)


if __name__ == "__main__":
    main()
