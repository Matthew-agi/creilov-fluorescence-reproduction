"""Resident 100-member reward MLP ensemble, fixed CreiLOV dimensions, FP16 Metal."""

import json, statistics, time
from pathlib import Path
import torch
from implementation.runtime import WT

torch.set_num_threads(2)
torch.manual_seed(42)
members, width = 100, 400
with torch.inference_mode():

    def weight(shape):
        return torch.randn(shape, dtype=torch.float16, device="mps") * 0.01

    w = weight((members * width, len(WT) * 21))
    bias = weight((members * width,))
    v = weight((members, width))
    c = weight((members,))
    rows = []
    for b in (4, 6, 64, 128):
        x = torch.randint(0, 20, (b, len(WT)), device="mps")

        def run():
            one = torch.nn.functional.one_hot(x, 21).flatten(1).half()
            h = torch.nn.functional.linear(one, w, bias).relu().view(b, members, width)
            scores = (h * v).sum(-1) + c
            return scores.float().sort(dim=-1).values[:, 4:6] @ torch.tensor(
                [0.05, 0.95], device="mps"
            )

        y = run()
        torch.mps.synchronize()
        assert torch.isfinite(y).all()
        ts = []
        for _ in range(9):
            t = time.perf_counter()
            run()
            torch.mps.synchronize()
            ts.append(time.perf_counter() - t)
        rows.append(dict(batch=b, median_s=statistics.median(ts), seconds=ts))
    Path("results/experiments/throughput/m5-reward-fp16.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
    print([(r["batch"], r["median_s"]) for r in rows])
