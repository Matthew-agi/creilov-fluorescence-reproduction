# CreiLOV fluorescence reproduction

The main experiment is pretrained ESM-2 650M → supervised fine-tuning on 86 teaching sequences → PPO with a learned fluorescence reward. The CLI uses the archived training classes, optimizers, reward aggregation and sampler. The [handoff](HANDOFF.md) describes the experiment. The [verified assay counts](verification/release-check.json) and [local model test](verification/smoke-result.json) describe work actually run.

## Run on the training machine

Use a single visible CUDA GPU for the model run and keep the entire run directory and Hugging Face cache on that host. From the directory containing this README, use a new run directory per training lineage. The following are launch instructions. No training job is queued.

```sh
uv sync --locked --python 3.11
export CUDA_VISIBLE_DEVICES=0
export HF_HOME="$PWD/runs/hf"
RUN="$PWD/runs/published-panel"
creilov_run() { uv run --locked python reproduce.py "$@" --run "$RUN"; }
creilov_run prepare
creilov_run reward
creilov_run holdout
creilov_run sft --panel archived
creilov_run ppo
for arm in base sft ema-0 ema-1 released; do
  creilov_run evaluate --arm "$arm" --samples 1000 --mutations 5 || break
done
creilov_run report
```

* `prepare` downloads and verifies the pinned archive before unpickling. It checks partition membership, row counts, mutation distances, label finiteness, the two selected run YAMLs, the panel and the workbook. It writes the positional split to Parquet and records hashes of the original and staged Python modules. Offline use accepts `--archive /path/to/paper_analysis.tar.gz`.
* `reward` trains the 100 archived MLPs sequentially with validation checkpoint selection. It is the expensive first step. `holdout` writes all member predictions, per-variant medians, Pearson and Spearman results. Compare against 0.940 and 0.933 respectively.
* `sft` and `ppo` use archived version 6 and 12. Raw and EMA policies from both epochs are retained. Inspect the epoch-specific optimizer parameter names and learning rates under `logs/`. The source selects optimizer parameters without universally clearing requires_grad on unselected weights. That behavior is preserved.
* `evaluate` takes one arm, mutation count and sample budget. Each arm uses the same seed, sampler and frozen ensemble. For supplementary Table 11 repeat the loop with `--samples 100`, then rerun `report`. Raw checkpoint arms are `non_ema-0` and `non_ema-1`. Outputs include all 100 member scores, sample order, repeats, realized Hamming distances, median and fifth percentile, and position-frequency and entropy tables for the first 30 draws. If the high-confidence step exceeds the requested distance, the archive sampler retains that result. Check the distance histogram.
* `report` separates budgets and requested mutation distances. It overlays distributions with shared bins, writes per-arm summaries and pairs draws by sample index for its strict-greater-than win rate. Base versus itself is left empty. Reported means for Table 11 appear only for 100 five-mutation draws. Raw/non-EMA states have no assigned published comparator.
* To regenerate the teaching data, use a **new run directory**. Run prepare there, link the completed `MLP_Reward_Models` from the same scorer run, then run `anneal`, `sft --panel regenerated` and `ppo`. This executes the authors’ 100 trials × 50,000 steps and deduplicates the trial winners. Preserve both panel lineages. Full annealing has no completion-time estimate or resume support. The reward trainer also requires a fresh checkpoint directory for a full run.
* Train and in-update evaluation use the resident Transformers models and live trainable weights. Standalone reproduction inference is explicitly CPU. The archived sampler performs individual masked forwards, uses CPU NumPy draws from specific vocabulary logits, and the 100 scorers are custom MLPs. A GPU/vLLM serving path, including serving parity and throughput measurements, is **not implemented**. Do not launch this evaluation expecting accelerated GPU inference.
* For local results collection copy only reports, plots, scores, predictions and configuration. Do not bulk-copy the run directory containing model and optimizer state.

## Local verification

```sh
uv sync --locked --python 3.11
uv run --locked python reproduce.py prepare --run runs/local
CREILOV_RUN="$PWD/runs/local" MPLBACKEND=Agg uv run --locked python -m unittest -v test_pipeline
```

The additional `smoke.py` test accepts the prepared run and a local Hugging Face 8M ESM-2 model directory. The tested revision of `facebook/esm2_t6_8M_UR50D` is `c731040fcd8d73dceaa04b0a8e6329b345b0f5df`. Download its config, tokenizer files and model.safetensors into that directory for a requested local run. Then run `MPLBACKEND=Agg uv run --locked python smoke.py runs/local /path/to/8m`. The test runs on two CPU threads, in a temporary directory, and discards learned weights. It verifies mask positions including the ESM special-token offset, archived training-to-inference MLP checkpoint parity, a changed SFT weight, changed PPO weights, raw and EMA checkpoint output, and two scored evaluation draws. The separate test suite exercises two annealing steps, report pairing, assay controls, release references and splits.

## Strictness and omissions

1. The exact historical environment, 100 trained reward-model checkpoints, reward initialization seeds, serialized SFT training frame and intermediate SFT weights were unavailable in the pinned archive. This implementation locks its own versions, chooses reward seed 0, rebuilds the frame in archived CSV order and fits the missing weights. The 650M base and released aligned checkpoints have pinned Hugging Face revisions. The latter is a separate evaluation arm.
2. Masking follows the consolidated code's literal CreiLOV parent. The Methods describe the natural sequence before C43A. There is no archived serialized masked frame to resolve the discrepancy. Annealing uses the executable Poisson rate 2; Methods says 1. Repeated training can produce different teachers.
3. Integration changes are limited to paths, constructor arguments, checkpoint I/O, removal of unused import-time dependencies and the ordered torchtext lookup. For SFT the stage uses the archived training class with its own heatmap and the shared PPO helpers for an unused evaluation import. The environment is a compatibility lock, not an authors' lock. New training traces and reports are saved separately. Lightning's full policy optimizer resume checkpoints are disabled; the actual SFT and PPO model weights are saved.
4. The workbook replay checks all 198 normalized measurements across 66 rows (60 designs and six control/comparator rows), including plate-0 pooled controls and matched replicate controls for plates 1–3. The code reconstructs fluorescence ratios from the workbook's per-variant fluorescence and OD readings. It does not independently parse and remap instrument wells. It checks the quantum-yield replicate means from the plotting sheet; it does not refit raw spectra. The two-sided t-test report assumes equal group variance. No SFT-only designs were assayed and no new physical measurements were made.
5. Exact pairing for the original win-rate plot and aligned checkpoint identity across all panels are unresolved. The provided metric uses same-index draws with ties counted as losses. Both EMA epochs are exposed. The diagnostic entropy file uses the first 30 draws regardless of the unknown exact figure membership. The histogram, assay chart and summary are reconstructions; the complete published figure set, DMS density overlay, MDS, structural projections, raw-spectrum fitting, VAE training, other families and ablation studies are outside the implemented result. Optional per-action PPO likelihood and per-member training-time traces are not exported by the wrapper.
6. The Mac test uses 8M, one reward net, a small number of training examples and one PPO epoch. It exercises the algorithms and file boundaries. The locked CUDA environment, historical 650M results, full ensemble, full annealing and released-checkpoint arm remain unverified by execution. No paid hardware was started.

## Throughput mode on the RTX A6000

The updated launcher uses a fresh `run-fast` and passes `--fast` through preparation,
reward training, holdout, SFT, PPO, evaluation and reporting. The original CLI without
that flag retains the serial path. Ship both `fast_reward.py` and `fast_policy.py`
with `reproduce.py`, the deploy scripts, reference YAMLs, lockfile, audit and vocab
helper. Do not replace a running deployment in place. The original scalar reward
trainer and original experiment outputs are separate. No timing sweep runs on startup.

Reward training uses one GPU process with zero loader subprocesses. It stores FP32
one-hot inputs once, packs independent MLP weights on a leading member axis, and
uses batched GEMM, compiled dropout/ReLU, fused Adam, and CUDA Graph replay. The last
batch is padded and loss-masked. The 55 training and 57 validation batches still
include all 6,925 and 7,202 rows. All 100 members start together on the dedicated A6000. The member RNG draws are independent draws from a common stream.
Validation minima and patience are tracked separately. Best weights are kept in VRAM
and written atomically when each member stops. They can be lost on interruption before
that point. The exported checkpoint supports scoring, not optimizer resume. When at
least half of a group has stopped, surviving weights and both Adam moments are compacted.

For the custom MLP holdout/scoring operation, the actual model is a frozen identity
embedding and two dense layers; there is no corresponding standard vLLM scoring
architecture in this run. The ESM evaluation needs token-level masked vocabulary logits
including its original MLM head. A pooling embedding or causal next-token API cannot
substitute for those outputs. Throughput mode uses the resident PyTorch/Transformers
implementations for these operations. In-update computations also need live weights
and PPO gradients. Use batched tensors on the GPU; there is no inference server or
client concurrency setting. Holdout retains member order, labels and split membership.

Study-level differences include TF32 eligibility for reward GEMMs, fused optimizer and
different reductions and random number consumption. Plot-only policy surveys and
heatmaps are omitted. The standalone sampler processes independent designs in waves,
so a seed does not reproduce the serial sequence list. PPO still collects two then
three rollouts. It saves the exact masked input and chosen token when a normal edit
is accepted, batches their likelihood computation before the update, and uses
activation checkpointing for the actor replay; the high-confidence joint-mask pass
remains separate. The original clipped objective, fixed denominator, layer schedule
and raw/EMA exports remain in the training path. No throughput mode end-to-end
execution or equivalence claim is implied.

To use the remote monitor, set `CREILOV_SSH_TARGET` to an SSH host alias or
user@host and `CREILOV_REMOTE_DIR` to the remote reproduction directory.
Optionally set `CREILOV_SSH_KEY` to the local identity file path.
These can also be set in the ignored `deploy/connection.local`.
Run `./watch-a6000.sh --once` for a snapshot or `./watch-a6000.sh` to follow.
