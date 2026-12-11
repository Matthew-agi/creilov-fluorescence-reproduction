"""Check the archived search scores and both shortlists without loading a model."""

from math import comb
from pathlib import Path

import argparse
import hashlib
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results/extension/search"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        help="creilov-scores-v1.zip from the private GitHub release",
    )
    path = parser.parse_args().archive
    digest = (ROOT / "SHA256SUMS").read_text().split()[0]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Score archive checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        verify(archive)


def verify(bundle):
    count = comb(73, 5)
    summary = pd.read_csv(ROOT / "summary.csv").set_index(["model", "result"])
    random_indices = np.random.default_rng(7028).choice(count, size=1000, replace=False)
    for arm in ("sft", "released", "ppo"):
        folder = ROOT / arm
        total = 0
        chunks = []
        for path in sorted(
            Path(name)
            for name in bundle.namelist()
            if name.startswith(arm + "/scores-")
        ):
            assert int(path.stem.split("-")[1]) == total
            with (
                bundle.open(str(path)) as stream,
                np.load(stream, allow_pickle=False) as archive,
            ):
                chunk = archive["median"]
            assert chunk.ndim == 1 and np.isfinite(chunk).all()
            total += len(chunk)
            chunks.append(chunk)
        assert total == count
        scores = np.concatenate(chunks)
        expected = summary.loc[(arm, "all")]
        np.testing.assert_allclose(
            [scores.mean(dtype=np.float64), scores.max()],
            [expected["mean"], expected["best"]],
            rtol=0,
            atol=1e-10,
        )
        for name in ("random-1000", "exhaustive-top10"):
            frame = pd.read_csv(folder / (name + ".csv"))
            indices = frame.combination_index.to_numpy()
            if name == "random-1000":
                np.testing.assert_array_equal(indices, random_indices)
            else:
                cutoff = np.partition(scores, -10)[-10]
                candidates = np.flatnonzero(scores >= cutoff)
                ordered = candidates[np.argsort(-scores[candidates], kind="stable")]
                np.testing.assert_array_equal(indices, ordered[:10])
            assert (
                frame.sequence.is_unique
                and frame.mutations.str.split(",").str.len().eq(5).all()
            )
            np.testing.assert_allclose(
                scores[indices], frame["median"], atol=2e-5, rtol=0
            )
        print(
            f"{arm}: verified {total:,} scores, the top ten and all 1,000 random draws"
        )


if __name__ == "__main__":
    main()
