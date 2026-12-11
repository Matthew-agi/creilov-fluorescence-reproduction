"""Adapt only the pinned archive in a fresh run directory."""

from pathlib import Path

from implementation.runtime import BASE_REV, sha


def stage_modules(d, fast):
    code = Path("authors")
    code.mkdir(exist_ok=True)
    files = {
        "ppo/MLP.py",
        "ppo/functions.py",
        "ppo/PPO_with_psampling_and_model_saving.py",
        "ppo/dataloading_RLXF_ESM2.py",
        "sft/SFT_ESM2_curated_data_from_SA.py",
        "reward_models/Training_MLP_Ensemble.py",
        "simulated_annealing/SA_utils.py",
        "simulated_annealing/Running_SA.py",
    }
    manifest = {}
    for rel in sorted(files):
        src = d / rel
        out = code / src.name
        s = src.read_text().replace(
            "from torchtext import vocab",
            "from implementation.compatibility import vocab_compat as vocab",
        )
        if src.name == "MLP.py":
            s = "\n".join(
                l for l in s.splitlines() if not l.startswith("df = pd.read_pickle")
            )
        if src.name == "functions.py":
            s = "\n".join(
                l
                for l in s.splitlines()
                if not l.startswith(
                    ("from conv_vae_model import", "from reward_model import")
                )
            )
        if src.name == "functions.py":
            s = s.replace(
                "MLP.load_from_checkpoint(checkpoint_path)",
                'MLP.load_from_checkpoint(checkpoint_path, map_location="cpu")',
            )
        if src.name == "Training_MLP_Ensemble.py":
            s = s.split("# In[7]:")[0]
            s = "\n".join(
                l
                for l in s.splitlines()
                if not l.startswith(("df = pd.read_pickle", "df.head()"))
            )
        if src.name == "Running_SA.py":
            # Only two helper imports are actually used from functions.py.
            s = "\n".join(
                (
                    "from functions import load_reward_model"
                    if l.startswith("from functions import")
                    else l
                )
                for l in s.splitlines()
            )
        if src.name.startswith("SFT_ESM2"):
            s = s.replace(
                'from_pretrained(f"facebook/{self.model_identifier}")',
                f'from_pretrained(f"facebook/{{self.model_identifier}}", revision="{BASE_REV}")',
            )
        if fast:
            from implementation.compatibility.optimized import stage_source

            s = stage_source(src.name, s)
        if src.name.startswith(("SFT_ESM2", "PPO_with_")):
            s = "from implementation.ppo import clipping_control\n" + s.replace(
                "torch.nn.utils.clip_grad_norm_(", "clipping_control.clip(self, "
            )
        out.write_text(s + "\n")
        manifest[rel] = {"original": sha(src), "staged": sha(out)}
    return manifest
