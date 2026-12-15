import datetime
import json
import platform
import sys

import numpy as np

import sim

FILES = ["sim.py", "run.py", "exact.py", "validate.py", "score.py", "freeze.py", "validation.csv"]


def main() -> int:
    rel = lambda p: p.relative_to(sim.ROOT).as_posix()
    files = {rel(sim.D / f): sim.sha_file(sim.D / f) for f in FILES}
    files[rel(sim.RARE)] = sim.sha_file(sim.RARE)
    files[rel(sim.TRIM)] = sim.sha_file(sim.TRIM)
    manifest = dict(
        frozen_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        files=files,
        seeds=dict(root=sim.SEED, endpoint_domain=sim.ENDPOINT, calibration_domain=sim.CALIBRATION,
                   layout="SeedSequence([root, domain, law, chunk, component]); components race, gaps, unresolved, marks"),
        campaigns_per_law=sim.N_LAW, chunk=sim.CHUNK, laws=39, score_models=list(sim.MODELS),
        rho_percent=[r * 100 for r in sim.RHOS], horizons=list(sim.HORIZONS),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, platform=platform.platform()),
    )
    (sim.D / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
