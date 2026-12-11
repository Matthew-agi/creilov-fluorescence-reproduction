"""Validate the pinned study archive and prepare the original splits."""

from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

from implementation.runtime import (
    ALIGNED_REV,
    ARCHIVE_SHA,
    BASE_REV,
    HERE,
    REV,
    WT,
    check,
    save,
    sha,
)
from implementation.supervised_finetuning.panel import panel
from evaluation.experimental_validation import assay
from implementation.compatibility.staging import stage_modules


def prepare(args):
    import numpy as np
    import pandas as pd

    archive = args.archive or Path("archive.tar.gz")
    if not archive.exists():
        urllib.request.urlretrieve(
            f"https://raw.githubusercontent.com/RomeroLab/RLXF/{REV}/paper_analysis.tar.gz",
            archive,
        )
    check(sha(archive) == ARCHIVE_SHA, "Release archive checksum mismatch")
    with tarfile.open(archive) as tar:
        for m in tar:
            p = Path(m.name)
            if p.parts[:2] == ("paper_analysis", "CreiLOV") and m.isfile():
                check(".." not in p.parts, "Invalid path")
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("wb") as f:
                    shutil.copyfileobj(tar.extractfile(m), f)
    d = Path("paper_analysis/CreiLOV")
    subprocess.run(
        [sys.executable, str(HERE / "data/audit_release.py"), "."],
        check=True,
        stdout=open("release-check.json", "w"),
    )
    df = pd.read_pickle(d / "ppo/CreiLOV_4cluster_df.pkl.gz")
    splits = pd.read_pickle(d / "ppo/CreiLOV_EnsMLP_splits_df.pkl")
    parts = []
    for label, idx in zip(("train", "validation", "test"), splits):
        part = df.iloc[idx][["Sequence", "log_mean"]].copy()
        part["split"] = label
        part["row"] = idx
        part["distance"] = [
            sum(x != y for x, y in zip(WT, s, strict=True)) for s in part.Sequence
        ]
        check(
            part.distance.value_counts().to_dict()
            == (
                {0: 2, 1: 2204, 2: 176, 3: 978, 4: 3565}
                if label == "train"
                else {5: len(idx)}
            ),
            "Distance histogram mismatch",
        )
        parts.append(part)
    combined = pd.concat(parts)
    check(np.isfinite(combined.log_mean).all(), "Invalid fluorescence")
    combined.to_parquet("splits.parquet", index=False)
    panel(
        pd.read_csv(
            d
            / "simulated_annealing/simulated_annealing_trials/unique_designs_from_100_SA_trials.csv"
        )
    ).to_parquet("archived-panel.parquet", index=False)
    manifest = stage_modules(d, args.fast)
    save(
        "manifest.json",
        dict(
            fast=bool(args.fast),
            revision=REV,
            archive=ARCHIVE_SHA,
            sources=manifest,
            base=BASE_REV,
            aligned=ALIGNED_REV,
            cross_split_duplicate_sequences=int(
                (combined.groupby("Sequence").split.nunique() > 1).sum()
            ),
        ),
    )
    assay(d)
