"""Evaluate the corrected SFT, released model and 100-round PPO on fixed-size subsets."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.models import load_policy, tokenizer as load_tokenizer

from implementation.runtime import ROOT, WT, setup, study_directory
from implementation.reward_model.ensemble import ensemble
from implementation.ppo.fast_policy import evaluate_batch


def main(root, output, archived_overshoot=False):
    os.chdir(study_directory(root))
    setup()
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = load_tokenizer()
    scorers = ensemble()
    results = []
    for label in ["ppo", "sft", "released"]:
        model = load_policy(root, label)
        sequences, scores = evaluate_batch(
            WT,
            scorers,
            model.eval().cuda(),
            tokenizer,
            output,
            1000,
            5,
            seed=7028,
            archived_overshoot=archived_overshoot,
        )
        distances = [
            sum(a != b for a, b in zip(WT, sequence, strict=True))
            for sequence in sequences
        ]
        assert (
            len(sequences) == 1000
            and (archived_overshoot or set(distances) == {5})
            and scores.shape == (100, 1000)
            and np.isfinite(scores).all()
        )
        samples = pd.DataFrame(
            dict(
                sequence=sequences,
                draw=range(1000),
                distance=distances,
                median=np.median(scores, axis=0),
                q05=np.quantile(scores, 0.05, axis=0),
            )
        )
        samples.to_parquet(output / f"{label}-samples.parquet", index=False)
        for n in [100, 1000]:
            group = samples.iloc[:n]
            results.append(
                dict(
                    model=label,
                    n=n,
                    mean=group["median"].astype(float).mean(),
                    unique=group.sequence.nunique(),
                    exact_five=int((group.distance == 5).sum()),
                )
            )
        print(results[-1], flush=True)
        del model
    pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "runs",
        help="Parent directory for implementation and extension artifacts",
    )
    parser.add_argument("--archived-overshoot", action="store_true")
    args = parser.parse_args()
    root = args.runs.resolve()
    folder = "eval-study" if args.archived_overshoot else "eval-exact-five"
    main(root, root / "extension" / folder, args.archived_overshoot)
