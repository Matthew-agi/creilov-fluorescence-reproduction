# GPU performance on one NVIDIA RTX A6000

## Predictor training

I compared the first two completed predictors in the serial run with all 100 in the batched run. Both ran on the same A6000 with PyTorch 2.6.0 and CUDA 12.4. Both used batches of 128 and completed 2,000 epochs of 55 updates per predictor. One batched optimizer step counts once for each participating predictor.

| Run | Completed predictors | Elapsed time | Predictor updates | Updates per second |
| --- | ---: | ---: | ---: | ---: |
| Serial | 2 | 1,254.47 s | 220,000 | 175.37 |
| Batched | 100 | 1,465.54 s | 11,000,000 | 7,505.76 |

Dividing the two rates gives **42.8×**. This compares observed throughput over different amounts of work. The serial run stopped partway through a third predictor. I excluded its work and time. There is no measured serial duration for all 100 predictors.

The [timing record](../results/experiments/throughput/judge-training.csv) uses each runner’s UTC reward-stage start and the last metrics file write for the completed predictors. This includes setup, training and validation through the final logged epoch. Stage starts have one-second precision. The serial hashes identify the two original Lightning metrics files in run order. The batched hash identifies the uncompressed [epoch log](../results/implementation/judge/reward-epochs.jsonl.gz). The full serial logs remain on the host.

The [batched trainer](../implementation/reward_model/batched.py) kept inputs and labels on the GPU, combined the predictors’ matrix operations, used fused Adam and replayed CUDA graphs. Each predictor retained its own optimizer state, shuffle order, validation minimum and stopping decision. The two runs measured these changes together. The [launch record](../results/implementation/judge/reward-capacity.json) shows that all 100 predictors fit in one group.

## ESM-2 forward passes

The [forward benchmark](../experiments/throughput/forward.py) processed the same ordered set of 1,024 inputs at every batch size. Each input had 121 tokens. Model weights and inputs were already resident on the GPU. The benchmark used the corrected SFT checkpoint, PyTorch 2.6.0 with CUDA 12.4, FP16 autocast and one synchronous caller. Each point is the median of three timed passes after warm-up.

![Throughput by batch size](../results/figures/throughput.png)

| Batch size | Model calls | Seconds for 1,024 inputs | Inputs/s | Peak allocated GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 33.753 | 30.34 | 3.73 |
| 8 | 128 | 4.671 | 219.23 | 3.77 |
| 32 | 32 | 3.872 | 264.44 | 3.94 |
| 512 | 2 | 3.663 | 279.54 | 7.27 |
| 1,024 | 1 | 3.665 | 279.38 | 10.81 |

Batch 32 achieved 94.6% of the fastest measured throughput. The 512 and 1,024 timings overlap across repetitions. These numbers cover masked-language-model forward calls only. The 100 extension rounds took 41.25 minutes in total, summing the [per-round durations](../results/extension/training-rounds.csv). That total includes collection, optimization and checkpoint writes.

[Raw repetitions](../results/experiments/throughput/timings.jsonl) · [All batch sizes](../results/experiments/throughput/curve.csv) · [Benchmark configuration](../results/experiments/throughput/config.json)

## Implementation choices

The recorded policy runs used resident Transformers models because the masked-language-model head supplies token-level vocabulary logits and training replay needs live parameters. The judge is a custom ensemble of small dense networks. The [autocast investigation](ppo-investigation.md) explains the difference between the archived and optimized PPO results.

The [training settings inventory](hyperparameters.md) identifies historical and
recreation settings separately. [SFT v6](../implementation/configs/sft-650m-v6.yaml) and
[PPO v12](../implementation/configs/ppo-650m-v12.yaml) give the archived policy values.
The [pinned release](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703)
contains the reward trainer and saved splits.

| Our setting | Reason for that value |
|---|---|
| Train 100 together. one GPU process. zero reward loader workers | The study supplies 100 independent members. One process owns the stacked tensors. The entire dataset is already on the GPU, so no loader subprocess has data to deliver. Zero SFT workers also avoids starting 32 processes for 86 in-memory rows. |
| Pad 2,499 to 2,500 | TF32 uses FP32 storage. A multiple of four elements gives 16-byte row alignment. One zero is the minimum padding. [NVIDIA GEMM alignment guidance](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#tensor-core-requirements). |
| Three real batches on a side stream before capture | Follows the [PyTorch whole-network capture example](https://docs.pytorch.org/docs/2.15/notes/cuda.html#whole-network-capture). The batches count normally. This is a documented example, not a claim that three is the minimum. |
| Compact at half or fewer remaining | At each rebuild at least half the lanes can be eliminated. Widths at least halve, giving at most six rebuilds from 100 and fewer than 100 surviving member states copied cumulatively. |
| One held-out scoring batch | The 2,401 rows by 100 models by 400 hidden units use 384,160,000 bytes for one FP32 activation. This fits comfortably within the 48 GiB device even allowing several such tensors. No reason to inherit the training batch size of 128. |
| One PPO replay batch per trajectory | A trajectory contains at most 15 accepted normal action slots for the configured 15-edit target, fewer if high-confidence edits fill slots. This keeps each backward recomputation within one trajectory, independent of how many rollouts the update has. The SFT batch width is irrelevant. |
| One masked prediction per currently active design | The next edit depends on previous edits, while designs at the same step are independent. The evaluation loop takes all active designs and bisects only on a real allocator failure. A survey of the parent independently has 119 contexts because the protein has 119 sites. |
| First 100 draws, then remaining 900 | Both published budgets can be reported from one 1,000-draw pass. Processing the 100-draw group first keeps its RNG consumption independent of the larger group. The two summaries share draws. |
| Fixed reward seed 0 | The original seeds are unknown. A fixed seed makes a run reproducible under the same environment. Zero has no claimed quality advantage. |
| Two epochs per displayed row, 10-second refresh, six rows | Two epochs are 110 updates, the closest whole-epoch interval to the requested 100. Ten seconds limits terminal churn. six short rows fit in a small terminal with headers. These settings affect only display. |
