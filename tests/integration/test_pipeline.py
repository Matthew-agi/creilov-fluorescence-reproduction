"""Small offline integration tests after prepare. Set CREILOV_RUN to that directory."""

from pathlib import Path
import os, tempfile, unittest
from unittest.mock import patch
from implementation.runtime import setup, WT, CONFIGS
from evaluation.comparison import report


@unittest.skipUnless(
    os.environ.get("CREILOV_RUN"), "Set CREILOV_RUN to a prepared study directory"
)
class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(os.environ["CREILOV_RUN"]).resolve()
        cls.prior = Path.cwd()
        os.chdir(cls.base)
        setup()

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.prior)

    def test_source_and_assay(self):
        import pandas as pd, numpy as np, json

        f = pd.read_parquet("splits.parquet")
        self.assertEqual(
            f.groupby("split").size().to_dict(),
            dict(train=6925, validation=7202, test=2401),
        )
        self.assertEqual(f.groupby("Sequence").split.nunique().max(), 1)
        a = pd.read_csv("assay-replicates.csv")
        np.testing.assert_allclose(a.normalized, a.recomputed, atol=1e-12)
        self.assertEqual(len(a), 198)
        self.assertEqual(
            json.loads(Path("release-check.json").read_text()),
            json.loads((CONFIGS / "verified-release.json").read_text()),
        )

    def test_short_anneal_and_report(self):
        import functions, numpy as np, pandas as pd
        from MLP import MLP
        from SA_utils import mut2seq
        import pickle

        # Fixture uses the same archive code, with precisely three budget substitutions.
        script = (self.base / "authors/Running_SA.py").read_text()
        for old, new in [
            ("range(100):", "range(1):"),
            ("num_trials = 100", "num_trials = 1"),
            ("nsteps = 50000", "nsteps = 2"),
        ]:
            self.assertEqual(script.count(old), 1)
            script = script.replace(old, new)
        cwd = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as dest:
                os.chdir(dest)
                with patch.object(
                    functions,
                    "load_reward_model",
                    return_value=MLP(1e-6, 128, 2000, len(WT)).eval(),
                ):
                    exec(
                        compile(script, "Running_SA_smoke.py", "exec"),
                        {"__name__": "__main__"},
                    )
                muts, fitness = pickle.loads(
                    next(Path("SA_trials").rglob("best_*.pickle")).read_bytes()
                )
                self.assertEqual(sum(a != b for a, b in zip(WT, mut2seq(WT, muts))), 5)
                self.assertTrue(np.isfinite(fitness).all())
                for arm in ["base", "sft"]:
                    folder = Path("evaluation") / arm
                    folder.mkdir(parents=True)
                    pd.DataFrame(
                        dict(
                            arm=[arm] * 2,
                            sequence=["x", "y"],
                            median=[1.0, 2.0 + (arm == "sft")],
                            distance=[5] * 2,
                            requested_distance=[5] * 2,
                        )
                    ).to_parquet(folder / "samples.parquet")
                report()
                out = pd.read_csv("comparison-5mut-n2.csv").set_index("arm")
                self.assertEqual(out.loc["sft", "paired_strict_win_vs_base"], 0.5)
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
