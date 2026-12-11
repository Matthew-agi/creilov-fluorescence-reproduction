"""Load and train the study's independent fluorescence predictors."""

from pathlib import Path
from implementation.runtime import WT, check


def ensemble():
    from MLP import MLP

    return [
        MLP.load_from_checkpoint(
            f"MLP_Reward_Models/best_model_v{i}.ckpt", map_location="cpu"
        )
        .eval()
        .requires_grad_(False)
        for i in range(100)
    ]


def reward(args):
    import pandas as pd
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
    from pytorch_lightning.loggers import CSVLogger
    import Training_MLP_Ensemble as au

    d = Path("paper_analysis/CreiLOV/ppo")
    pl.seed_everything(args.member_seed)
    dm = au.ProtDataModule(
        pd.read_pickle(d / "CreiLOV_4cluster_df.pkl.gz"),
        128,
        d / "CreiLOV_EnsMLP_splits_df.pkl",
    )
    # Encode a split once. Keep the archived loaders, shuffle order and optimizer.
    import torch

    class CachedRows(torch.utils.data.Dataset):
        def __init__(self, frame):
            self.x = torch.tensor(
                [au.aa2ind(list(seq)) for seq in frame.Sequence], dtype=torch.long
            )
            self.y = torch.tensor(frame.iloc[:, 8].to_numpy(dtype="float32"))
            original = au_original(frame)
            for idx in (0, len(frame) // 2, len(frame) - 1):
                x, y = original[idx]
                check(
                    torch.equal(self.x[idx], x) and torch.equal(self.y[idx], y),
                    "Reward input cache mismatch",
                )

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]

        def __len__(self):
            return len(self.y)

    au_original = au.SeqFcnDataset
    au.SeqFcnDataset = CachedRows
    for i in range(100):
        target = Path("MLP_Reward_Models") / f"best_model_v{i}.ckpt"
        check(not target.exists(), f"{target} exists. Use a new run directory.")
        model = au.MLP(1e-6, 128, 2000, len(WT))
        ck = ModelCheckpoint(
            dirpath=target.parent, filename=target.stem, monitor="val_loss", mode="min"
        )
        pl.Trainer(
            max_epochs=2000,
            devices=1,
            logger=CSVLogger("logs", name="reward", version=i),
            accelerator="gpu" if setup_torch_cuda() else "cpu",
            enable_progress_bar=False,
            callbacks=[ck, EarlyStopping(monitor="val_loss", patience=400)],
        ).fit(model, dm)
        check(target.is_file(), "Reward checkpoint missing")


def setup_torch_cuda():
    import torch

    return torch.cuda.is_available()
