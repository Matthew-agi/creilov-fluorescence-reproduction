"""Check predictions on the fixed paper test split."""

from implementation.runtime import AA, save
from implementation.reward_model.ensemble import ensemble


def holdout(fast=False):
    import numpy as np
    import pandas as pd
    import torch
    from scipy.stats import pearsonr, spearmanr

    f = pd.read_parquet("splits.parquet").query("split=='test'").copy()
    if fast:
        from implementation.ppo.fast_policy import Scorers

        scores = (
            Scorers(ensemble(), torch.device("cuda"))(list(f.Sequence)).cpu().numpy()
        )
    else:
        x = torch.tensor(
            [[AA.find(c) if c in AA else 20 for c in s] for s in f.Sequence]
        )
        with torch.inference_mode():
            scores = np.stack(
                [
                    torch.cat([m(b).flatten() for b in x.split(128)]).numpy()
                    for m in ensemble()
                ]
            )
    f["median"] = np.median(scores, axis=0)
    f.to_parquet("held-out.parquet", index=False)
    np.savez_compressed("held-out-members.npz", rows=f.row.to_numpy(), scores=scores)
    save(
        "held-out.json",
        dict(
            pearson=pearsonr(f.log_mean, f["median"]).statistic,
            spearman=spearmanr(f.log_mean, f["median"]).statistic,
        ),
    )
