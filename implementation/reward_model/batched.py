"""Fixed CreiLOV ensemble. One CUDA process, one independent permutation per member."""

import json, gc
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F


@torch.compile(dynamic=False)
def activate(x, training):
    return F.relu(F.dropout(x, 0.1, training))


def inputs(device):
    import pandas as pd
    from implementation.runtime import AA

    df = pd.read_parquet("splits.parquet")

    def encode(split):
        f = df[df.split == split]
        idx = torch.tensor(
            [[AA.index(a) if a in AA else 20 for a in s] for s in f.Sequence],
            device=device,
        )
        # The published embedding is a frozen identity matrix.
        x = F.pad(F.embedding(idx, torch.eye(21, device=device)).flatten(1), (0, 1))
        return x, f.log_mean.to_numpy("float32")

    return [
        (x, torch.as_tensor(y, device=device))
        for x, y in map(encode, ["train", "validation"])
    ]


class Group:
    def __init__(self, k, data, device, graph=True):
        self.k = k
        self.data = data
        self.device = device
        layers = [(nn.Linear(2499, 400), nn.Linear(400, 1)) for _ in range(k)]
        self.params = [
            nn.Parameter(torch.stack(list(v)).to(device))
            for v in zip(
                *[
                    (F.pad(a.weight, (0, 1)), a.bias, b.weight, b.bias)
                    for a, b in layers
                ]
            )
        ]
        self.opt = torch.optim.Adam(
            self.params,
            lr=1e-6,
            weight_decay=0.001,
            fused=device.type == "cuda",
            capturable=device.type == "cuda",
        )
        self.warm_stream = (
            torch.cuda.Stream(device=device)
            if graph and device.type == "cuda"
            else None
        )
        self.graphs = {}
        self.graph = graph and device.type == "cuda"
        self.idx = torch.empty((k, 128), dtype=torch.long, device=device)
        self.mask = torch.empty(128, device=device)
        self.total = torch.zeros(k, device=device)

    def forward(self, x, training):
        w, b, v, c = self.params
        h = torch.baddbmm(b[:, None, :], x, w.transpose(1, 2))
        h = activate(h, training)
        return torch.baddbmm(c[:, None, :], h, v.transpose(1, 2)).squeeze(-1)

    def step(self, train):
        x, y = self.data[int(not train)]
        with torch.set_grad_enabled(train):
            e = (self.forward(x[self.idx], train) - y[self.idx]).square()
            sums = (e * self.mask).sum(1)
            self.total.add_(sums.detach())
            if train:
                self.opt.zero_grad(set_to_none=True)
                (sums.sum() / self.mask.sum()).backward()
                self.opt.step()

    def epoch(self, train):
        n = len(self.data[int(not train)][1])
        order = torch.stack(
            [torch.randperm(n, device=self.device) for _ in range(self.k)]
        )
        self.total.zero_()
        for j in range(0, n, 128):
            batch = order[:, j : j + 128]
            m = batch.shape[1]
            self.idx[:, :m].copy_(batch)
            if m < 128:
                self.idx[:, m:].zero_()
            self.mask[:m].fill_(1)
            self.mask[m:].zero_()
            if self.graph and train in self.graphs:
                self.graphs[train].replay()
            elif self.graph and j >= 3 * self.idx.shape[1]:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.step(train)
                self.graphs[train] = g
                g.replay()  # capture records operations without executing them
            elif self.graph:
                main = torch.cuda.current_stream()
                self.warm_stream.wait_stream(main)
                with torch.cuda.stream(self.warm_stream):
                    self.step(train)
                main.wait_stream(self.warm_stream)
            else:
                self.step(train)
        return self.total.clone() / n


def release():
    gc.collect()
    torch.cuda.empty_cache()


def run(seed):
    import pytorch_lightning as pl
    from Training_MLP_Ensemble import MLP

    d = torch.device("cuda")
    data = inputs(d)
    dest = Path("MLP_Reward_Models")
    dest.mkdir(exist_ok=True)
    if any(dest.glob("*.ckpt")):
        raise RuntimeError("Use a fresh run directory")
    free, _ = torch.cuda.mem_get_info()
    plan = [100]  # One lane for each member of the published ensemble.
    Path("reward-capacity.json").write_text(
        json.dumps(dict(groups=plan, free_bytes_at_launch=free))
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)
    start = 0
    for initial_k in plan:
        k = initial_k
        ids = list(range(start, start + k))
        group = Group(k, data, d)
        best = torch.full((k,), float("inf"), device=d)
        weights = [torch.empty_like(p) for p in group.params]
        waits = torch.zeros(k, dtype=torch.long, device=d)
        active = torch.ones(k, dtype=torch.bool, device=d)

        def checkpoint(i, best_weights):
            net = MLP(1e-6, 128, 2000, 119)
            state = net.state_dict()
            for key, v in zip(
                (
                    "linear_1.weight",
                    "linear_1.bias",
                    "linear_2.weight",
                    "linear_2.bias",
                ),
                best_weights,
            ):
                state[key] = (
                    (v[i, :, :2499] if key == "linear_1.weight" else v[i])
                    .contiguous()
                    .cpu()
                )
            path = dest / f"best_model_v{ids[i]}.ckpt"
            torch.save(
                dict(
                    state_dict=state,
                    hyper_parameters=dict(net.hparams),
                    **{"pytorch-lightning_version": pl.__version__},
                ),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)

        for ep in range(1, 2001):
            loss = group.epoch(True)
            val = group.epoch(False)
            if (
                not torch.isfinite(val[active]).all()
                or not torch.isfinite(loss[active]).all()
            ):
                raise ValueError("Nonfinite active member loss")
            with torch.no_grad():
                improved = (val < best) & active
                for p, w in zip(group.params, weights):
                    w.copy_(
                        torch.where(improved.reshape((k,) + (1,) * (w.ndim - 1)), p, w)
                    )
                best = torch.where(improved, val, best)
                waits = torch.where(improved, 0, waits + 1)
                done = active & ((waits >= 400) | (ep == 2000))
                for i in done.nonzero().flatten().tolist():
                    checkpoint(i, weights)
                active &= ~done
            record = dict(
                first=start + 1,
                members=ids,
                width=k,
                epoch=ep,
                steps=ep
                * ((len(data[0][1]) + group.idx.shape[1] - 1) // group.idx.shape[1]),
                active=active.sum().item(),
                train=loss.tolist(),
                validation=val.tolist(),
                best=best.tolist(),
            )
            with open("reward-epochs.jsonl", "a") as f:
                print(json.dumps(record), file=f)
            if not active.any():
                break
            remaining = int(active.sum())
            if remaining <= k // 2 and remaining:
                idx = active.nonzero().flatten()
                # Compact all four trainable tensors and their Adam moments together.
                # Every surviving lane has made the same number of optimizer steps.
                nxt = Group(remaining, data, d)
                with torch.no_grad():
                    for old, new in zip(group.params, nxt.params):
                        new.copy_(old[idx])
                        nxt.opt.state[new] = {
                            key: (v[idx].clone() if v.ndim else v.clone())
                            for key, v in group.opt.state[old].items()
                        }
                ids = [ids[i] for i in idx.tolist()]
                weights = [w[idx] for w in weights]
                best = best[idx]
                waits = waits[idx]
                group = nxt
                active = active[idx]
                k = remaining
        del group, weights
        release()
        start += initial_k
