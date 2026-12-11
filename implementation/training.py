"""Shared Lightning orchestration for the archived SFT and PPO classes."""

from pathlib import Path
from implementation.runtime import (
    CONFIGS,
    BASE_REV,
    MODEL,
    NATURAL_CREILOV,
    WT,
    check,
    save,
    sha,
)
from implementation.reward_model.ensemble import ensemble
from implementation.supervised_finetuning.panel import panel


def policy(args):
    import pandas as pd
    import torch
    import yaml
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import CSVLogger
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    stage = args.stage
    cfg = yaml.safe_load(next(CONFIGS.glob(f"{stage}-*.yaml")).read_text())
    seed = cfg["seed"]
    pl.seed_everything(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("medium")
    gpu = torch.cuda.is_available()
    name = cfg.get("filepath", "SFT_pretrained_ESM2_models")
    version = 6 if stage == "sft" else 12
    path = Path("logs") / name / f"version_{version}"
    check(not path.exists(), f"{path} already exists. Preserve it before rerunning.")
    scorers = [] if args.fast and stage == "sft" else ensemble()

    def base():
        return AutoModelForMaskedLM.from_pretrained(
            "facebook/" + MODEL, revision=BASE_REV
        )

    if stage == "sft":
        from SFT_ESM2_curated_data_from_SA import SFT_ESM2, SFTDataModule

        f = panel(
            pd.read_parquet(f"{args.panel}-panel.parquet")
        )  # Also correct previously prepared panels.
        dm = SFTDataModule(f, cfg["batch_size"], seed)
        net = SFT_ESM2(
            ESM2=base(),
            reward_models=scorers,
            filepath=name,
            logger_version=version,
            **cfg,
        )
    else:
        from PPO_with_psampling_and_model_saving import RLXF_PPO_ESM2
        from dataloading_RLXF_ESM2 import ProtDataModuleESM2

        cfg["sft_model_path"] = "sft.pt"
        state = torch.load("sft.pt", weights_only=True, map_location="cpu")
        ref = base()
        ref.load_state_dict(state)
        ref.requires_grad_(False)
        train = base()
        train.load_state_dict(state)
        del state
        dm = ProtDataModuleESM2(WT, 1, seed)
        net = RLXF_PPO_ESM2(
            sft_model=ref,
            rl_updated_model=train,
            reward_models=scorers,
            tokenizer=AutoTokenizer.from_pretrained(
                "facebook/" + MODEL, revision=BASE_REV
            ),
            **cfg,
        )
    net.gradient_scope = args.gradient_scope
    if args.gradient_scope == "optimizer":
        from implementation.ppo.clipping_control import restrict_step

        restrict_step(
            net, net.model_being_updated if stage == "sft" else net.rl_updated_model
        )
    path.mkdir(parents=True)
    save(
        path / "inputs.json",
        dict(
            config=cfg,
            gradient_scope=args.gradient_scope,
            mask_reference=NATURAL_CREILOV if stage == "sft" else None,
            panel_sha=sha(f"{args.panel}-panel.parquet") if stage == "sft" else None,
            sft_sha=sha("sft.pt") if stage == "ppo" else None,
            backend="resident Transformers for training and in-update evaluation",
        ),
    )

    class OptimizerTrace(pl.Callback):
        def on_train_epoch_start(self, trainer, module):
            network = (
                module.model_being_updated
                if stage == "sft"
                else module.rl_updated_model
            )
            names = {id(p): n for n, p in network.named_parameters()}
            save(
                path / f"optimizer-epoch-{trainer.current_epoch}.json",
                [
                    dict(names=[names[id(p)] for p in group["params"]], lr=group["lr"])
                    for group in module.optimizer.param_groups
                ],
            )

    trainer = pl.Trainer(
        callbacks=[OptimizerTrace()],
        logger=CSVLogger("logs", name=name, version=version),
        accelerator="gpu" if gpu else "cpu",
        devices=1,
        precision="16-mixed" if gpu and stage == "ppo" else "32-true",
        max_epochs=cfg["epochs"],
        log_every_n_steps=1,
        enable_checkpointing=False,
    )
    trainer.fit(net, dm)
    if stage == "sft":
        net.save_sft_updated_esm2("sft.pt")
        check(Path("sft.pt").is_file(), "Missing SFT state")
    else:
        expected = {k: v.shape for k, v in net.rl_updated_model.state_dict().items()}
        for ep in (0, 1):
            for prefix in ("ema", "non_ema"):
                saved_path = path / f"{prefix}_aligned_{MODEL}_v12_ep{ep}.pt"
                state = torch.load(
                    saved_path, map_location="meta", weights_only=True, mmap=True
                )
                check(
                    {k: v.shape for k, v in state.items()} == expected,
                    f"Invalid policy checkpoint: {saved_path}",
                )

    if args.parent_diagnostic:
        from implementation.ppo.fast_policy import survey
        from functions import generate_high_confidence_mutant_sequences

        network = (
            net.model_being_updated if stage == "sft" else net.rl_updated_model
        ).eval()
        tok = net.tokenizer
        with torch.inference_mode():
            probs = (
                survey(network.to("cuda" if gpu else "cpu"), WT, tok).softmax(-1).cpu()
            )
        forced = generate_high_confidence_mutant_sequences(
            WT, probs, tok, MODEL, 1, 0.9
        )
        save(
            "parent-diagnostic.json",
            dict(
                policy="final non-EMA",
                p_C43=probs[42, tok.convert_tokens_to_ids("C")].item(),
                forced_changes=sum(a != b for a, b in zip(WT, forced, strict=True)),
            ),
        )
