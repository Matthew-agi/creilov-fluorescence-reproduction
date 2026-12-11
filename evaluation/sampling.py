"""Study sampler and draw-level exports."""

from pathlib import Path
from implementation.runtime import (
    AA,
    ALIGNED_REV,
    BASE_REV,
    MODEL,
    WT,
    check,
    save,
    sha,
)
from implementation.reward_model.ensemble import ensemble


def evaluate(args):
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    import functions as fn

    fn.device = torch.device("cpu")
    name = args.arm
    public = name == "released"
    ref = "RomeroLab-Duke/creilov-rlxf-esm2-650m" if public else "facebook/" + MODEL
    model = AutoModelForMaskedLM.from_pretrained(
        ref, revision=ALIGNED_REV if public else BASE_REV
    )
    ck = None
    if name == "sft":
        ck = Path("sft.pt")
    elif name.startswith(("ema", "non_ema")):
        prefix, ep = name.rsplit("-", 1)
        ck = Path(
            f"logs/Aligning_SFT_ESM2s_wpPPO/version_12/{prefix}_aligned_{MODEL}_v12_ep{ep}.pt"
        )
    if ck:
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    tok = AutoTokenizer.from_pretrained("facebook/" + MODEL, revision=BASE_REV)
    folder = Path("evaluation") / f"{name}-{args.mutations}mut-n{args.samples}"
    (folder / "version_0").mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        if args.fast:
            from implementation.ppo.fast_policy import evaluate_batch

            seq, scores = evaluate_batch(
                WT,
                ensemble(),
                model.to("cuda"),
                tok,
                folder,
                args.samples,
                args.mutations,
                archived_overshoot=getattr(args, "archived_overshoot", False),
            )
        else:
            seq, scores = fn.generate_and_evaluate_mutants_p_sampling(
                WT,
                ensemble(),
                model,
                MODEL,
                tok,
                str(folder),
                ep=0,
                version=0,
                num_designs=args.samples,
                num_muts=args.mutations,
                cum_prob_threshold=0.25,
                high_conf_threshold=0.9,
                seed=7028,
            )
    check(
        len(seq) == args.samples
        and all(len(s) == len(WT) and set(s) <= set(AA) for s in seq),
        "Invalid generated sequences",
    )
    check(
        scores.shape == (100, args.samples) and np.isfinite(scores).all(),
        "Invalid score matrix",
    )
    if args.fast and not getattr(args, "archived_overshoot", False):
        check(
            all(
                sum(a != b for a, b in zip(WT, s, strict=True)) == args.mutations
                for s in seq
            ),
            "Sample outside requested mutation distance",
        )
    checkpoint_id = sha(ck) if ck else (ALIGNED_REV if public else BASE_REV)

    def write_outputs(seq, scores, folder):
        f = pd.DataFrame(
            dict(
                sequence=seq,
                arm=name,
                draw=range(len(seq)),
                median=np.median(scores, axis=0),
                q05=np.quantile(scores, 0.05, axis=0),
            )
        )
        f["distance"] = [sum(a != b for a, b in zip(WT, s, strict=True)) for s in seq]
        f["requested_distance"] = args.mutations
        positions = []
        for i in range(len(WT)):
            counts = pd.Series([s[i] for s in seq[:30]]).value_counts(normalize=True)
            positions.append(
                dict(
                    position=i + 1,
                    wt=WT[i],
                    n=min(30, len(seq)),
                    mutation_frequency=1 - counts.get(WT[i], 0),
                    entropy_bits=float(-(counts * np.log2(counts)).sum()),
                )
            )
        pd.DataFrame(positions).to_csv(folder / "positions-first30.csv", index=False)
        f.to_parquet(folder / "samples.parquet", index=False)
        np.save(folder / "member-scores.npy", scores)
        save(
            folder / "summary.json",
            dict(
                unique=f.sequence.nunique(),
                mean_median=f["median"].mean(),
                distances=f.distance.value_counts().to_dict(),
                seed=7028,
                checkpoint=checkpoint_id,
            ),
        )

    write_outputs(seq, scores, folder)
    if args.fast and args.samples == 1000:
        small = Path("evaluation") / f"{name}-{args.mutations}mut-n100"
        small.mkdir(exist_ok=False)
        write_outputs(seq[:100], scores[:, :100], small)
