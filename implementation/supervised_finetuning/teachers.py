"""Optional reconstruction of the archived teaching panel."""

import pickle
from pathlib import Path
from implementation.runtime import WT, check
from implementation.supervised_finetuning.panel import panel


def anneal():
    import runpy
    import pandas as pd
    from SA_utils import mut2seq

    check(
        not Path("SA_trials").exists(), "SA_trials exists. Preserve or move it first."
    )
    runpy.run_path("authors/Running_SA.py", run_name="__main__")
    rows = []
    for i in range(100):
        paths = list(Path("SA_trials").rglob(f"best_*_v{i}.pickle"))
        check(len(paths) == 1, "Missing or ambiguous trial")
        muts, score = pickle.loads(paths[0].read_bytes())
        rows.append(
            dict(Trial=i, Sequence=mut2seq(WT, muts), Fitness=float(score.item()))
        )
    f = pd.DataFrame(rows)
    f.to_csv("regenerated-trials.csv", index=False)
    panel(f.drop_duplicates("Sequence")).to_parquet(
        "regenerated-panel.parquet", index=False
    )
