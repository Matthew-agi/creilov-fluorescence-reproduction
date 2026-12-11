"""Compare study evaluation draws at matching budgets."""

from pathlib import Path
from implementation.runtime import check


def report():
    import pandas as pd
    import matplotlib.pyplot as plt

    frames = []
    for p in sorted(Path("evaluation").glob("*/samples.parquet")):
        f = pd.read_parquet(p)
        f["series"] = p.parent.name
        frames.append(f)
    check(bool(frames), "No completed evaluation arms")
    f = pd.concat(frames)
    f.to_parquet("generated.parquet", index=False)
    for (distance, n), entries in __import__("itertools").groupby(
        sorted(frames, key=lambda a: (a.requested_distance.iloc[0], len(a))),
        key=lambda a: (a.requested_distance.iloc[0], len(a)),
    ):
        fig, ax = plt.subplots()
        rows = []
        entries = list(entries)
        base = next((e for e in entries if e.arm.iloc[0] == "base"), None)
        import numpy as np

        bins = np.histogram_bin_edges(
            np.concatenate([e["median"].to_numpy() for e in entries]), bins=30
        )
        for e in entries:
            name = e.arm.iloc[0]
            ref = (
                {
                    "base": 4.030,
                    "sft": 4.184,
                    "ema-0": 4.199,
                    "ema-1": 4.199,
                    "released": 4.199,
                }.get(name)
                if n == 100 and distance == 5
                else None
            )
            ax.hist(e["median"], bins=bins, histtype="step", label=name)
            rows.append(
                dict(
                    arm=name,
                    n=len(e),
                    unique=e.sequence.nunique(),
                    mean=e["median"].mean(),
                    table11_reference=ref,
                    delta_vs_reference=e["median"].mean() - ref
                    if ref is not None
                    else None,
                    paired_strict_win_vs_base=(
                        e["median"].to_numpy() > base["median"].to_numpy()
                    ).mean()
                    if base is not None and name != "base"
                    else None,
                )
            )
        ax.legend()
        ax.set_xlabel("Median predicted log fluorescence")
        ax.set_ylabel("Draws")
        fig.savefig(f"predictions-{distance}mut-n{n}.png")
        plt.close(fig)
        pd.DataFrame(rows).to_csv(f"comparison-{distance}mut-n{n}.csv", index=False)
