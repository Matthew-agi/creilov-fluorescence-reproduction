"""Isolate autocast cache lifetimes with a linear layer and layer normalization."""

import threading
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint


def observe(cache, replays, replay_cache=True):
    torch.manual_seed(555)
    network = torch.nn.Sequential(
        torch.nn.Linear(16, 16), torch.nn.LayerNorm(16)
    ).cuda()
    inputs = torch.randn(8, 16, device="cuda")
    target = torch.randn_like(inputs)
    connections = []

    def replay(batch, anchor):
        output = network(batch)
        if torch.is_grad_enabled():
            connections.append(output.grad_fn.next_functions[0][0] is not None)
        return output.float()

    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=cache):
        with torch.no_grad():
            network(inputs)
        loss = (network(inputs).float() * target).sum()
        for _ in range(replays):
            with torch.autocast(
                "cuda", dtype=torch.float16, cache_enabled=replay_cache
            ):
                anchor = torch.zeros((), device="cuda", requires_grad=True)
                output = checkpoint(
                    replay, inputs, anchor, use_reentrant=True, preserve_rng_state=False
                )
                loss = loss + (output * target).sum()
        with torch.autocast("cuda", enabled=False):
            loss.backward()
    gradients = [
        name
        for name, parameter in network.named_parameters()
        if parameter.grad is not None
    ]
    print(
        f"cache={cache} replay_cache={replay_cache} replays={replays} connections={connections} gradients={gradients}"
    )


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This diagnostic requires a CUDA worker thread.")
    print(torch.__version__, torch.cuda.get_device_name(0))
    observe(True, 0)
    observe(False, 0)
    observe(True, 1)
    observe(True, 2)
    observe(True, 2, replay_cache=False)
    caller = threading.get_ident()
    clear = torch.clear_autocast_cache

    def clear_on_caller():
        if threading.get_ident() == caller:
            clear()

    print("Suppress worker cache clears")
    with patch.object(torch, "clear_autocast_cache", clear_on_caller):
        observe(True, 2)
    print("Restore normal clearing")
    observe(True, 2)


if __name__ == "__main__":
    main()
