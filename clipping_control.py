"""Gradient-scope ablation for the CreiLOV SFT and PPO manual optimizers."""

import functools
import json
import torch


def optimizer_ids(module):
    return {id(p) for g in module.optimizer.param_groups for p in g["params"]}


def restrict_step(module, network):
    original = module.training_step

    @functools.wraps(original)
    def step(*args, **kwargs):
        selected = optimizer_ids(module)
        inactive = [p for p in network.parameters() if id(p) not in selected]
        enabled = [p for p in inactive if p.requires_grad]
        for p in inactive:
            p.grad = None
        for p in enabled:
            p.requires_grad_(False)
        try:
            return original(*args, **kwargs)
        finally:
            # The authors' epoch-end unlock checks requires_grad when adding groups.
            for p in enabled:
                p.requires_grad_(True)

    module.training_step = step


def clip(module, parameters, threshold):
    params = list(parameters)
    ids = optimizer_ids(module)
    selected = [p for p in params if id(p) in ids]
    outside = sum(p.grad is not None for p in params if id(p) not in ids)
    corrected = module.gradient_scope == "optimizer"
    if corrected and outside:
        raise RuntimeError("Unexpected gradient outside optimizer")
    norm = torch.nn.utils.clip_grad_norm_(selected if corrected else params, threshold)
    with open("gradient-clipping.jsonl", "a") as f:
        print(
            json.dumps(
                dict(
                    epoch=module.current_epoch,
                    mode=module.gradient_scope,
                    preclip_norm=norm.item(),
                    threshold=threshold,
                    optimizer_tensors=len(selected),
                    outside_with_grad=outside,
                )
            ),
            file=f,
        )
    return norm
