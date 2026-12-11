"""Time resident ESM-2 650M MLM masked-position scoring at fixed CreiLOV length on Metal."""

import argparse, json, statistics, time
from pathlib import Path
import torch
from transformers import EsmConfig, EsmForMaskedLM, AutoTokenizer
from implementation.runtime import WT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("tokenizer")
    p.add_argument("output")
    a = p.parse_args()
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    m = (
        EsmForMaskedLM(EsmConfig.from_json_file(a.config))
        .eval()
        .to(dtype=torch.float16, device="mps")
    )
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    x = tok(WT, return_tensors="pt").input_ids.repeat(len(WT), 1)
    pos = torch.arange(len(WT)) + 1
    x[torch.arange(len(WT)), pos] = tok.mask_token_id
    x = x.to("mps")
    pos = pos.to("mps")
    results = {
        "hardware": "Apple M5 8-core GPU",
        "backend": "torch MPS",
        "torch": torch.__version__,
        "dtype": "fp16",
        "weights": "random; pinned 650M config",
        "length": x.shape[1],
        "params": sum(q.numel() for q in m.parameters()),
        "rows": [],
    }
    with torch.inference_mode():
        for b in (1, 2, 4, 8, 16, 32):
            idx = torch.arange(b, device="mps")

            def run():
                return m(x[:b]).logits[idx, pos[:b]].float()

            warm = run()
            torch.mps.synchronize()
            if b == 1:
                single = warm[0].cpu()
            times = []
            for _ in range(3):
                t = time.perf_counter()
                y = run()
                torch.mps.synchronize()
                times.append(time.perf_counter() - t)
            assert y.shape == (b, 33) and torch.isfinite(y).all()
            results["rows"].append(
                dict(
                    batch=b,
                    seconds=times,
                    rows_per_second=b / statistics.median(times),
                    max_diff_first_row=float((single - y[0].cpu()).abs().max()),
                )
            )
            print(results["rows"][-1], flush=True)
            Path(a.output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
