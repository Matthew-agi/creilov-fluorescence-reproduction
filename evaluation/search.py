"""Matched CreiLOV five-edit screening on the three existing checkpoints."""

import argparse, itertools, json, math, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import triton
import triton.language as tl
from evaluation.models import load_policy, tokenizer
from implementation.runtime import ROOT, AA, WT, setup, study_directory
from implementation.reward_model.ensemble import ensemble
from implementation.ppo.fast_policy import Scorers, survey


@triton.jit
def score_kernel(C, D, W, V, Bias, Y, N: tl.constexpr, R: tl.constexpr):
    # D is the difference from the parent's first-layer input for each edit.
    member = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    h = tl.arange(0, 512)
    offset = member * 400 + h
    x = tl.load(W + offset, mask=h < 400, other=0.0)[None, :]
    for j in tl.static_range(5):
        edit = tl.load(C + row * 5 + j, mask=row < N, other=0).to(tl.int32)
        x = x + tl.load(
            D + edit[:, None] * 40000 + offset[None, :],
            mask=h[None, :] < 400,
            other=0.0,
        )
    v = tl.load(V + offset, mask=h < 400, other=0.0)
    y = tl.sum(tl.maximum(x, 0.0) * v[None, :], 1) + tl.load(Bias + member)
    tl.store(Y + row * 100 + member, y, mask=row < N)


def combine(pool, indices):
    seq = list(WT)
    for j in indices:
        i, a, _ = pool[int(j)]
        seq[i] = a
    return "".join(seq)


def standard_scores(judge, seqs):
    return np.concatenate(
        [judge(seqs[i : i + 256]).cpu().numpy().T for i in range(0, len(seqs), 256)]
    )


def exhaustive(pool, combos, judge, out):
    weights = judge.w.reshape(40000, len(WT), 21)
    parent = judge.b.clone()
    for i, a in enumerate(WT):
        parent += weights[:, i, AA.index(a)]
    delta = torch.stack(
        [
            weights[:, i, AA.index(a)] - weights[:, i, AA.index(WT[i])]
            for i, a, _ in pool
        ]
    ).contiguous()
    result = np.empty(len(combos), np.float32)
    for start in range(0, len(combos), 32768):
        batch = torch.as_tensor(combos[start : start + 32768], device="cuda")
        members = torch.empty((len(batch), 100), device="cuda")
        score_kernel[(triton.cdiv(len(batch), 16), 100)](
            batch, delta, parent, judge.v, judge.c, members, len(batch), 16
        )
        middle = members.sort(dim=1).values[:, 49:51].mean(1)
        result[start : start + len(batch)] = middle.cpu().numpy()
        if start == 0:
            check = standard_scores(judge, [combine(pool, v) for v in combos[:32]])
            np.testing.assert_allclose(
                members[:32].cpu().numpy(), check, rtol=0, atol=2e-5
            )
        if start % (32768 * 100) == 0:
            print(out.name, "exhaustive", start, flush=True)
    temp = out / "exhaustive-median.tmp.npy"
    np.save(temp, result)
    temp.replace(out / "exhaustive-median.npy")
    return result


def summarize_pool(pool, combos, values, judge, out):
    # Common ranks draw the same random combinations of proposal ranks for all policies.
    rng = np.random.default_rng(7028)
    indices = rng.choice(len(values), size=1000, replace=False)
    top = np.argsort(-values, kind="stable")[:10]
    summary = []
    for label, selected in [("exhaustive-top10", top), ("random-1000", indices)]:
        sequences = [combine(pool, combos[i]) for i in selected]
        assert len(set(sequences)) == len(selected)
        assert all(
            sum(a != b for a, b in zip(WT, seq, strict=True)) == 5 for seq in sequences
        )
        raw = standard_scores(judge, sequences)
        median = np.median(raw, axis=1)
        np.testing.assert_allclose(values[selected], median, rtol=0, atol=2e-5)
        frame = pd.DataFrame(
            dict(
                sequence=sequences,
                combination_index=selected,
                median=median,
                q05=np.quantile(raw, 0.05, axis=1),
            )
        )
        frame["mutations"] = [
            ",".join(
                f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(WT, seq)) if a != b
            )
            for seq in sequences
        ]
        frame.to_csv(out / (label + ".csv"), index=False)
        summary.append(
            dict(
                model=out.name,
                result=label,
                count=len(frame),
                mean=float(median.astype(float).mean()),
                best=float(median.max()),
            )
        )
    summary.append(
        dict(
            model=out.name,
            result="all",
            count=len(values),
            mean=float(values.mean(dtype=np.float64)),
            best=float(values.max()),
        )
    )
    pd.DataFrame(summary).to_csv(out / "requested-summary.csv", index=False)


@torch.inference_mode()
def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(study_directory(root))
    setup()
    judge = Scorers(ensemble(), torch.device("cuda"))
    tok = tokenizer()
    ctrl = WT[:6] + "S" + WT[7:]
    assert WT[6] == "T"
    (out / "control.json").write_text(
        json.dumps(dict(t7s_median=float(np.median(standard_scores(judge, [ctrl])))))
    )
    combos = np.fromiter(
        itertools.combinations(range(73), 5),
        dtype=np.dtype((np.uint8, 5)),
        count=math.comb(73, 5),
    )
    for arm in ["sft", "released", "ppo"]:
        d = out / arm
        d.mkdir(exist_ok=True)
        if (d / "requested-summary.csv").exists():
            continue
        model = load_policy(root, arm)
        model.cuda().eval()
        pr = (
            survey(model, WT, tok)
            .double()
            .softmax(-1)[:, tok.convert_tokens_to_ids(list(AA))]
            .cpu()
            .numpy()
        )
        pr[np.arange(len(WT)), [AA.index(a) for a in WT]] = 0
        pool = sorted(
            [(i, AA[j], pr[i, j]) for i, j in enumerate(pr.argmax(axis=1))],
            key=lambda v: (-v[2], v[0]),
        )[:73]
        if (d / "exhaustive-median.npy").exists():
            previous = pd.read_csv(d / "pool.csv")
            assert list(zip(previous.site_zero, previous.alt)) == [
                (i, a) for i, a, _ in pool
            ]
        pd.DataFrame(pool, columns=["site_zero", "alt", "probability"]).to_csv(
            d / "pool.csv", index=False
        )
        del model
        torch.cuda.empty_cache()
        cached = d / "exhaustive-median.npy"
        values = (
            np.load(cached, mmap_mode="r")
            if cached.exists()
            else exhaustive(pool, combos, judge, d)
        )
        assert len(values) == len(combos) and np.isfinite(values).all()
        summarize_pool(pool, combos, values, judge, d)
        print("finished", arm, flush=True)

    arms = ("ppo", "released", "sft")
    pd.concat(
        [pd.read_csv(out / arm / "requested-summary.csv") for arm in arms],
        ignore_index=True,
    ).to_csv(out / "summary.csv", index=False)
    pd.concat(
        [
            pd.read_csv(out / arm / "exhaustive-top10.csv").assign(model=arm)
            for arm in arms
        ],
        ignore_index=True,
    ).to_csv(out / "top-ten-per-model.csv", index=False)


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
    main(root, root / "extension/search")
