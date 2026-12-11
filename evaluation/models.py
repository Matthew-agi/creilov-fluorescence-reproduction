"""Load the three policy states used in the five-edit comparisons."""

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from implementation.runtime import (
    sft_checkpoint,
    extension_checkpoint,
    ALIGNED_REV,
    BASE_REV,
    MODEL,
    sha,
)

BASE = "facebook/" + MODEL
RELEASED = "RomeroLab-Duke/creilov-rlxf-esm2-650m"


def tokenizer():
    return AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)


@torch.no_grad()
def load_policy(root, arm):
    if arm == "released":
        return AutoModelForMaskedLM.from_pretrained(RELEASED, revision=ALIGNED_REV)
    if arm not in ("sft", "ppo"):
        raise ValueError(f"Unknown evaluation arm: {arm}")
    sft = sft_checkpoint(root)
    model = AutoModelForMaskedLM.from_pretrained(BASE, revision=BASE_REV)
    model.load_state_dict(
        torch.load(sft, mmap=True, weights_only=True, map_location="cpu")
    )
    if arm == "ppo":
        state = torch.load(
            extension_checkpoint(root),
            mmap=True,
            weights_only=True,
            map_location="cpu",
        )
        if state["round"] != 100 or state["config"]["sft_sha256"] != sha(sft):
            raise ValueError(
                "PPO checkpoint does not match round 100 and the SFT parent"
            )
        for name, weight in zip(
            state["config"]["trainable"], state["weights"], strict=True
        ):
            parameter = model.get_parameter(name)
            if parameter.shape != weight.shape:
                raise ValueError(f"Checkpoint shape mismatch for {name}")
            parameter.copy_(weight)
    return model
