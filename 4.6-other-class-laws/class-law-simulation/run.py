import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sim


def frozen() -> None:
    manifest = json.loads((sim.D / "input_manifest.json").read_text())
    for rel, digest in manifest["files"].items():
        assert sim.sha_file(sim.ROOT / rel) == digest, f"changed after freeze: {rel}"


def one(index: int) -> list[dict]:
    law = sim.laws()[index]
    res = sim.simulate(law, sim.ENDPOINT, nstar=sim.boundary())
    arrays = {}
    for model, d in res.items():
        for key, v in d.items():
            arrays[f"{model}_{key}"] = v.astype(np.int64 if key == "U" else np.int32)
    np.savez_compressed(sim.TMP / f"campaigns-L{index:02d}.npz", **arrays)
    return sim.cell_rows(law, res)


def main() -> int:
    frozen()
    sim.TMP.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = [r for rs in ex.map(one, range(39)) for r in rs]
    assert len(rows) == 390
    sim.save_csv(sim.D / "sensitivity.csv", rows)
    print(f"390 cells, {39 * sim.N_LAW} campaigns per score model, {time.time() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
