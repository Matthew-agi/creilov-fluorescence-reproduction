"""Run one CreiLOV study stage in a prepared experiment directory."""

import argparse
import json
import os
from pathlib import Path
import sys
from evaluation.comparison import report
from evaluation.judge import holdout
from evaluation.sampling import evaluate
from implementation.data.prepare import prepare
from implementation.reward_model.ensemble import reward
from implementation.runtime import ROOT, check, save, setup, sha
from implementation.supervised_finetuning.teachers import anneal
from implementation.training import policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "reward",
            "holdout",
            "anneal",
            "sft",
            "ppo",
            "evaluate",
            "report",
        ],
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="Use the accelerated CreiLOV pipeline in a fresh run directory",
    )
    p.add_argument("--run", type=Path, default=ROOT / "runs/implementation")
    p.add_argument("--archive", type=Path)
    p.add_argument("--panel", choices=["archived", "regenerated"], default="archived")
    p.add_argument("--parent-diagnostic", action="store_true")
    p.add_argument(
        "--gradient-scope", choices=["archived", "optimizer"], default="archived"
    )
    p.add_argument("--member-seed", type=int, default=0)
    p.add_argument(
        "--arm",
        choices=["base", "sft", "released", "ema-0", "ema-1", "non_ema-0", "non_ema-1"],
        default="base",
    )
    p.add_argument("--samples", type=int, choices=[100, 1000], default=1000)
    p.add_argument(
        "--archived-overshoot",
        action="store_true",
        help="Use original high-confidence overshoot behavior during fast evaluation",
    )
    p.add_argument("--mutations", type=int, choices=range(1, 21), default=5)
    args = p.parse_args()
    if args.archive:
        args.archive = args.archive.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    os.chdir(args.run)
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.stage == "prepare":
        return prepare(args)
    check(
        json.loads(Path("manifest.json").read_text()).get("fast", False) == args.fast,
        "Use the same fast setting as prepare",
    )
    torch = setup()
    invocation = (
        args.stage
        if args.stage != "evaluate"
        else f"evaluate-{args.arm}-{args.mutations}mut-n{args.samples}"
    )
    save(
        f"invocation-{invocation}.json",
        dict(
            args=vars(args),
            torch=torch.__version__,
            python=sys.version,
            gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            lock_sha=sha(ROOT / "uv.lock"),
        ),
    )
    if args.fast and args.stage == "reward":
        from implementation.reward_model.batched import run

        run(args.member_seed)
    elif args.stage == "reward":
        reward(args)
    elif args.stage == "holdout":
        holdout(args.fast)
    elif args.stage == "anneal":
        anneal()
    elif args.stage in ("sft", "ppo"):
        policy(args)
    elif args.stage == "evaluate":
        evaluate(args)
    else:
        report()
