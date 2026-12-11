"""CreiLOV five-edit rollout sampling and clipped PPO gradient replay."""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer
from implementation.runtime import WT, AA, MODEL, BASE_REV
from implementation.reward_model.ensemble import ensemble

EDITS = 5
BLOCK = 128


def save(p, x):
    p = Path(p)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2))
    t.replace(p)


def event(out, **x):
    x = {"utc": time.strftime("%FT%TZ", time.gmtime()), **x}
    with open(out / "events.jsonl", "a") as f:
        print(json.dumps(x), file=f)
    save(out / "status.json", x)


class Policy:
    def __init__(self):
        net = (
            AutoModelForMaskedLM.from_pretrained("facebook/" + MODEL, revision=BASE_REV)
            .cuda()
            .eval()
        )
        self.net = net.requires_grad_(False)
        layout = json.loads(
            Path(
                "logs/Aligning_SFT_ESM2s_wpPPO/version_12/optimizer-epoch-0.json"
            ).read_text()
        )
        self.names = [name for row in layout for name in row["names"]]
        named = dict(net.named_parameters())
        self.params = [named[n].requires_grad_(True) for n in self.names]
        self.layers = net.esm.encoder.layer
        assert len(self.layers) == 33 and all(
            n.startswith(
                (
                    "esm.encoder.layer.31.",
                    "esm.encoder.layer.32.",
                    "esm.encoder.emb_layer_norm_after.",
                    "lm_head.",
                )
            )
            for n in self.names
        )
        tok = AutoTokenizer.from_pretrained("facebook/" + MODEL, revision=BASE_REV)
        self.parent = tok(WT, return_tensors="pt").input_ids.cuda()[0]
        self.mask = tok.mask_token_id
        self.aa = torch.tensor(tok.convert_tokens_to_ids(list(AA)), device="cuda")
        self.inverse = torch.full((len(tok),), 20, dtype=torch.long, device="cuda")
        self.inverse[self.aa] = torch.arange(20, device="cuda")
        mods = ensemble()
        self.w = torch.cat([m.linear_1.weight.detach() for m in mods]).cuda()
        self.b = torch.cat([m.linear_1.bias.detach() for m in mods]).cuda()
        self.v = torch.cat([m.linear_2.weight.detach() for m in mods]).cuda()
        self.c = torch.cat([m.linear_2.bias.detach() for m in mods]).cuda()

    def replay_buffer(self, batch_size):
        shape = (batch_size, EDITS, len(WT) + 2, self.net.config.hidden_size)
        return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

    @torch.no_grad()
    def prefix(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.net.esm.embeddings(input_ids=x, attention_mask=torch.ones_like(x))
            for layer in self.layers[:31]:
                h = layer(h)[0]
        return h.to(torch.bfloat16)

    def tail(self, h, pos):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for layer in self.layers[31:]:
                h = layer(h)[0]
            h = self.net.esm.encoder.emb_layer_norm_after(
                h[torch.arange(len(h), device="cuda"), pos]
            )
            logits = self.net.lm_head(h)[:, self.aa].float()
        return logits.masked_fill(
            self.aa[None, :] == self.parent[pos, None], -torch.inf
        ).log_softmax(-1)

    @torch.no_grad()
    def sample(self, n, g, cache):
        x = self.parent.expand(n, -1).clone()
        pos = (
            torch.multinomial(
                torch.ones((n, len(WT)), device="cuda"),
                EDITS,
                replacement=False,
                generator=g,
            )
            + 1
        )
        ids = torch.arange(n, device="cuda")
        acts = []
        logs = []
        for t in range(EDITS):
            col = pos[:, t]
            x[ids, col] = self.mask
            h = self.prefix(x)
            dist = self.tail(h, col)
            if cache is not None:
                cache[:, t].copy_(h)
            a = torch.multinomial(dist.exp(), 1, generator=g).flatten()
            acts.append(a)
            logs.append(dist[ids, a])
            x[ids, col] = self.aa[a]
        assert ((x != self.parent).sum(1) == EDITS).all()
        oh = F.one_hot(self.inverse[x[:, 1:-1]], 21).flatten(1).float()
        z = F.linear(oh, self.w, self.b).relu().reshape(n, 100, 400)
        r = (z * self.v).sum(-1) + self.c
        return (
            pos,
            torch.stack(acts, 1),
            torch.stack(logs, 1),
            torch.quantile(r, 0.05, dim=1) / 4.1498,
        )

    def loss(self, h, p, a, old, adv):
        # Replay each masked decision at its original context, retaining its gradient.
        total = 0.0
        kl = 0.0
        cf = 0.0
        size = p.numel()
        h = h.reshape(-1, *h.shape[-2:])
        p = p.flatten()
        a = a.flatten()
        old = old.flatten()
        adv = adv[:, None].expand(-1, EDITS).reshape(-1)
        for j in range(0, size, BLOCK):
            sl = slice(j, j + BLOCK)
            dist = self.tail(h[sl].to("cuda"), p[sl])
            lp = dist.gather(1, a[sl, None]).flatten()
            delta = lp - old[sl]
            ratio = delta.exp()
            objective = torch.minimum(ratio * adv[sl], ratio.clamp(0.8, 1.2) * adv[sl])
            (-objective.sum() / size).backward()
            total += objective.detach().sum()
            kl += (ratio.detach() - 1 - delta.detach()).sum()
            cf += ((ratio.detach() - 1).abs() > 0.2).sum()
        return [float(z / size) for z in (total, kl, cf)]


def gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)
