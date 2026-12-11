"""Equal-work forward benchmark for the 119-residue CreiLOV fluorescence demo."""

import argparse, csv, json, statistics, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from implementation.runtime import ROOT, sft_checkpoint, BASE_REV, MODEL, WT


@torch.inference_mode()
def main(root, out):
    out.mkdir(exist_ok=False)
    base = "facebook/" + MODEL
    model = AutoModelForMaskedLM.from_pretrained(base, revision=BASE_REV)
    model.load_state_dict(
        torch.load(
            sft_checkpoint(root),
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
    )
    model = model.eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(base, revision=BASE_REV)
    ids = tokenizer(WT, return_tensors="pt").input_ids.cuda()
    n = 1024
    sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    x = ids.repeat(n, 1)
    rows = torch.arange(n, device="cuda")
    pos = 1 + rows % len(WT)
    x[rows, pos] = tokenizer.mask_token_id
    attention = torch.ones_like(x)
    assert x.shape == (n, 121)
    cfg = dict(
        checkpoint="corrected SFT ESM-2 650M",
        architecture=MODEL,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        attention_implementation=model.config._attn_implementation,
        precision="CUDA autocast FP16; resident FP32 weights",
        items=n,
        tokens_per_item=121,
        concurrency="one synchronous caller with explicit batches",
        input="same ordered parent-position masks for every size, already on GPU",
        backend="same Transformers full masked-LM head as study PPO; mask-position vocabulary logits required; no causal decoding, scoring or replay",
        repetitions=3,
        sizes=sizes,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    valid = []
    timings = []
    reference = None
    with torch.autocast("cuda", dtype=torch.float16):
        for b in sizes:
            try:
                warm = model(input_ids=x[:b], attention_mask=attention[:b]).logits
                if not bool(warm.isfinite().all()):
                    raise ValueError(f"nonfinite output for {b}")
                del warm
                torch.cuda.synchronize()
                valid.append(b)
            except torch.cuda.OutOfMemoryError:
                print(f"batch {b} OOM", flush=True)
                break
        torch.cuda.empty_cache()
        # Initialize the allocator for each shape before timing it. GPU outputs
        # are reduced/copied only outside the timer for the numerical check.
        for rep, order in enumerate([valid, list(reversed(valid)), valid]):
            for b in order:
                model(input_ids=x[:b], attention_mask=attention[:b])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                for i in range(0, n, b):
                    logits = model(
                        input_ids=x[i : i + b], attention_mask=attention[i : i + b]
                    ).logits
                    del logits
                torch.cuda.synchronize()
                sec = time.perf_counter() - t
                peak = torch.cuda.max_memory_allocated() / 2**30
                probe = (
                    model(input_ids=x[:b], attention_mask=attention[:b])
                    .logits[0, 1]
                    .float()
                    .cpu()
                )
                if reference is None:
                    reference = probe.clone()
                assert torch.allclose(probe, reference, atol=0.1, rtol=0.02)
                record = dict(rep=rep, batch=b, items=n, seconds=sec, peak_gib=peak)
                timings.append(record)
                with (out / "timings.jsonl").open("a") as f:
                    print(json.dumps(record), file=f)
                print(rep, b, round(sec, 3), flush=True)
    result = []
    for b in valid:
        records = [r for r in timings if r["batch"] == b]
        ts = [r["seconds"] for r in records]
        sec = statistics.median(ts)
        if b == 1:
            serial = sec
        result.append(
            dict(
                batch=b,
                items=n,
                calls=n // b,
                total_seconds=sec,
                ms_per_forward=1000 * sec / (n // b),
                items_per_second=n / sec,
                speedup=serial / sec,
                min_seconds=min(ts),
                max_seconds=max(ts),
                peak_gib=max(r["peak_gib"] for r in records),
            )
        )
    with (out / "curve.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    (out / "complete.json").write_text(
        json.dumps(dict(valid=valid, unmeasured=[b for b in sizes if b not in valid]))
    )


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
    main(root, root / "throughput")
