"""CreiLOV-only 100-round PPO run from corrected SFT."""

import argparse, os, time
from pathlib import Path
import torch
import numpy as np
from extension import policy
from implementation.runtime import ROOT, setup, sha, study_directory, sft_checkpoint


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    source = sft_checkpoint(root)
    os.chdir(study_directory(root))
    setup()
    p = policy.Policy()
    p.net.load_state_dict(
        torch.load(source, mmap=True, weights_only=True, map_location="cpu"),
        strict=True,
    )
    cfg = dict(
        sft_sha256=sha(source),
        rounds=100,
        rollouts_per_round=1024,
        simultaneous_rollouts=1024,
        edits=5,
        seed=2549,
        trainable=p.names,
        temperature=1,
        sites="uniform without replacement, exclude original letter",
        reward="fifth percentile across frozen 100 predictors divided by 4.1498",
        optimizer="fused Adam",
        lr=1e-5,
        ratio_clip=0.2,
        grad_norm_limit=1.0,
        ppo_passes=2,
        optimizer_minibatch=32,
        backend="Resident ESM-2 masked logits and frozen-prefix states shared with gradient replay; standard vLLM inference cannot supply the training replay interface.",
        precision="BF16 autocast and cached prefix; FP32 master",
        baseline_seed=8031,
        evaluation_seed=7028,
    )
    opt = torch.optim.Adam(p.params, lr=1e-5, fused=True)
    g = policy.gen(cfg["seed"])
    shuffle = policy.gen(cfg["seed"] + 100000)

    def score(seed):
        r = p.sample(1024, policy.gen(seed), None)[-1]
        return dict(mean=r.mean().item(), se=r.std().item() / 32)

    restart = out / "latest.pt"
    first = 1
    if restart.exists():
        state = torch.load(restart, map_location="cpu", weights_only=True)
        assert state["config"] == cfg
        with torch.no_grad():
            for q, v in zip(p.params, state["weights"], strict=True):
                q.copy_(v)
        opt.load_state_dict(state["optimizer"])
        g.set_state(state["rng"])
        shuffle.set_state(state["shuffle"])
        first = state["round"] + 1
        baseline = state["baseline"]
        del state
    else:
        baseline = score(cfg["baseline_seed"])["mean"]
        policy.save(
            out / "before.json",
            dict(baseline=baseline, held_out=score(cfg["evaluation_seed"])),
        )
    policy.save(out / "config.json", cfg)
    cache = p.replay_buffer(1024)
    for step in range(first, 101):
        t = time.perf_counter()
        policy.event(out, stage="collect", round=step, rounds=100)
        pos, actions, old, reward = p.sample(1024, g, cache)
        assert torch.isfinite(reward).all() and torch.isfinite(old).all()
        torch.cuda.synchronize()
        tc = time.perf_counter()
        metrics = []
        adv = reward - baseline
        for epoch in range(2):
            for idx in torch.randperm(1024, device="cuda", generator=shuffle).split(32):
                opt.zero_grad(set_to_none=True)
                metrics.append(
                    p.loss(cache[idx], pos[idx], actions[idx], old[idx], adv[idx])
                )
                torch.nn.utils.clip_grad_norm_(p.params, 1, error_if_nonfinite=True)
                opt.step()
        torch.cuda.synchronize()
        train_end = time.perf_counter()
        tmp = restart.with_suffix(".tmp")
        torch.save(
            dict(
                config=cfg,
                round=step,
                weights=[q.detach().cpu() for q in p.params],
                optimizer=opt.state_dict(),
                rng=g.get_state(),
                shuffle=shuffle.get_state(),
                baseline=baseline,
            ),
            tmp,
        )
        tmp.replace(restart)
        m = np.mean(metrics, 0)
        row = dict(
            round=step,
            rounds=100,
            training_rollouts=1024 * step,
            adam_updates=64 * step,
            mean_training_reward=reward.mean().item(),
            approx_kl=float(m[1]),
            clip_fraction=float(m[2]),
            collection_sec=tc - t,
            optimization_sec=train_end - tc,
            round_sec=time.perf_counter() - t,
        )
        policy.save(out / f"round-{step:03}.json", row)
        policy.event(out, stage="round_complete", **row)
    policy.save(out / "after.json", score(cfg["evaluation_seed"]))
    policy.event(
        out, stage="complete", round=100, training_rollouts=102400, adam_updates=6400
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "runs",
        help="Parent directory for implementation and extension artifacts",
    )

    args = parser.parse_args()
    root = args.runs.resolve()
    out = root / "extension"
    try:
        run(root, out)
    except BaseException as err:
        if out.is_dir():
            policy.event(out, stage="failed", error=repr(err))
        raise
