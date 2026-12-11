"""CPU integration test; explicitly non-paper weights, counts and hardware."""

from pathlib import Path
import os, sys, tempfile
from unittest.mock import patch
from implementation.runtime import NATURAL_CREILOV, WT, CONFIGS, AA, setup, save
from implementation.supervised_finetuning.panel import panel


def main():
    run, weights = map(lambda x: Path(x).resolve(), sys.argv[1:])
    os.chdir(run)
    torch = setup()
    import pandas as pd
    import numpy as np
    import yaml
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import CSVLogger
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from Training_MLP_Ensemble import MLP as TrainMLP, SeqFcnDataset
    from MLP import MLP
    from SFT_ESM2_curated_data_from_SA import SFT_ESM2, SeqSeqDataset
    from PPO_with_psampling_and_model_saving import RLXF_PPO_ESM2
    from dataloading_RLXF_ESM2 import ProtDataModuleESM2
    from functions import generate_and_evaluate_mutants_p_sampling
    from implementation.compatibility.vocab_compat import vocab

    lookup = vocab(AA)
    lookup.set_default_index(20)
    assert lookup(AA + "?") == list(range(21))
    pl.seed_everything(42)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(weights)
    frame = panel(pd.read_parquet("archived-panel.parquet"))
    data = pd.read_pickle("paper_analysis/CreiLOV/ppo/CreiLOV_4cluster_df.pkl.gz")
    rows = pd.read_parquet("splits.parquet").query("split=='train'").row.iloc[:8]
    ds = SeqFcnDataset(data.iloc[rows])
    teach = SeqSeqDataset(frame.iloc[:2])
    cfg = lambda name: yaml.safe_load(next(CONFIGS.glob(name + "*.yaml")).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)

        def trainer(name):
            return pl.Trainer(
                max_epochs=1,
                devices=1,
                accelerator="cpu",
                logger=CSVLogger("logs", name=name, version=0),
                enable_model_summary=False,
                enable_progress_bar=False,
                enable_checkpointing=False,
                log_every_n_steps=1,
            )

        reward = TrainMLP(1e-6, 8, 1, len(WT))
        t = trainer("reward")
        t.fit(reward, train_dataloaders=torch.utils.data.DataLoader(ds, batch_size=8))
        t.save_checkpoint("reward.ckpt")
        scorer = MLP.load_from_checkpoint("reward.ckpt").eval().requires_grad_(False)
        reward.eval()
        x = ds[0][0]
        assert torch.equal(reward(x), scorer.predict(x))
        net = AutoModelForMaskedLM.from_pretrained(weights)
        start = net.lm_head.dense.weight.detach().clone()
        first = teach[0]
        ids = tok(first[0]).input_ids
        assert [i for i, v in enumerate(ids) if v == tok.mask_token_id] == [
            i + 1 for i, (a, b) in enumerate(zip(NATURAL_CREILOV, first[1])) if a != b
        ]
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            sft = SFT_ESM2(
                ESM2=net,
                reward_models=[scorer],
                filepath="sft",
                logger_version=0,
                **cfg("sft"),
            )
        sft.gradient_scope = "archived"
        trainer("sft").fit(
            sft, train_dataloaders=torch.utils.data.DataLoader(teach, batch_size=2)
        )
        assert not torch.equal(start, net.lm_head.dense.weight)
        sft.save_sft_updated_esm2("sft.pt")
        state = torch.load("sft.pt", weights_only=True)
        ref = AutoModelForMaskedLM.from_pretrained(weights)
        ref.load_state_dict(state)
        ref.requires_grad_(False)
        net.load_state_dict(state)
        conf = cfg("ppo")
        conf.update(
            filepath="ppo",
            logger_version=0,
            num_reward_models=1,
            epochs=1,
            sft_model_path="sft.pt",
        )
        ppo = RLXF_PPO_ESM2(
            sft_model=ref,
            rl_updated_model=net,
            reward_models=[scorer],
            tokenizer=tok,
            **conf,
        )
        ppo.gradient_scope = "archived"
        trainer("ppo").fit(ppo, ProtDataModuleESM2(WT, 1, conf["seed"]))
        paths = list(Path("logs/ppo/version_0").glob("*.pt"))
        assert len(paths) == 2
        raw = torch.load(
            next(p for p in paths if p.name.startswith("non_ema")), weights_only=True
        )
        assert any(not torch.equal(v, raw[k]) for k, v in state.items())
        seq, scores = generate_and_evaluate_mutants_p_sampling(
            WT,
            [scorer],
            net,
            conf["model_identifier"],
            tok,
            "logs/ppo",
            0,
            0,
            num_designs=2,
            num_muts=5,
            cum_prob_threshold=0.25,
            high_conf_threshold=0.9,
            seed=7028,
        )
        assert (
            scores.shape == (1, 2)
            and np.isfinite(scores).all()
            and all(sum(a != b for a, b in zip(WT, s)) == 5 for s in seq)
        )
        save(
            run / "smoke-result.json",
            dict(
                test_checkpoint=weights.name,
                device="cpu",
                reward_batches=1,
                sft_batches=1,
                ppo_epochs=1,
                validated_raw_and_ema=True,
                evaluation_draws=2,
                scientific_result=False,
            ),
        )


if __name__ == "__main__":
    main()
