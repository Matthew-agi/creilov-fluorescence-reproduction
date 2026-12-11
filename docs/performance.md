# How much faster was the reproduction?

On one NVIDIA RTX A6000, the optimized program trained all 100 fluorescence predictors in **24 minutes and 26 seconds**. In roughly the same time, the original program had finished two predictors and started a third.

That comparison covers one part of the study. The language model, ESM-2, had its own training workload. I timed individual steps for that model. The longer reinforcement learning experiment has a separate record of how it spent its time.

| Question | Measurement | Source |
| --- | --- | --- |
| How much predictor training did the GPU complete each second? | 175 updates originally, 7,506 after batching | [Timing boundaries](../results/experiments/throughput/judge-training.csv) |
| How long did one ESM-2 training step take? | Four paired measurements across two stages | [Reported step times](../results/experiments/throughput/training-steps.csv) |
| How long did the extended experiment run? | 41.25 minutes across 100 rounds | [Round log](../results/extension/training-rounds.csv) |

## Training the fluorescence predictors

The authors released a table pairing CreiLOV sequences with measured fluorescence. Each predictor used 6,925 rows for training and another 7,202 to decide which version of its weights to keep. All 100 predictors read the same rows.

The original trainer worked through the predictors one at a time. The optimized version stored the encoded sequences and measured values on the GPU. Those arrays occupied about 135 MiB of the 48 GiB available. Each predictor could draw a different batch from the same data.

The [batched implementation](../implementation/reward_model/batched.py) grouped the matrix calculations for the 100 models. CUDA graphs let the GPU replay the repeated operations. Each predictor still had separate weights, optimizer history and validation results. Both runs used PyTorch 2.6.0 with CUDA 12.4. The optimized version kept 32-bit values in memory and allowed TF32 arithmetic for matrix multiplication.

### How the 42.8× figure was calculated

Each full pass through the 6,925 training examples took 55 batches of up to 128 rows. Every completed predictor made 2,000 passes. That gives 110,000 updates to one predictor. When the GPU updated 100 predictors in a single operation, I counted 100 predictor updates.

| Run | Completed predictors | Elapsed time | Predictor updates | Updates per second |
| --- | ---: | ---: | ---: | ---: |
| Serial | 2 | 1,254.47 s | 220,000 | 175.37 |
| Batched | 100 | 1,465.54 s | 11,000,000 | 7,505.76 |

I divided each update count by elapsed seconds, then divided the batched rate by the serial rate. The resulting **42.8×** measures aggregate training throughput. The serial run stopped during the third predictor. I excluded that partial predictor and its time. There is no measured completion time for training all 100 serially.

The clock started when the runner entered predictor training and stopped at the last metrics write for the completed predictors. That interval includes setup and validation. Start times have one-second precision.

The [verification code](../evaluation/__main__.py) checks the uncompressed [batched log](../results/implementation/judge/reward-epochs.jsonl.gz) against its recorded file hash and counts updates across the active predictors. The two serial logs are represented by their hashes and recorded timing boundaries. The original files are unavailable in this checkout.

## Training ESM-2

Supervised fine-tuning (SFT) teaches ESM-2 to predict hidden letters in 86 examples. The optimized code avoided launching 32 separate data-loading processes for those examples and skipped loading the fluorescence predictors during this stage. The correct letters were already present in the teaching data.

During proximal policy optimization (PPO), the model generates sequences and learns from their scores. The optimized implementation saved what the model saw at each decision and grouped calculations for those inputs when computing gradients.

| Stage | Step | Archived | Optimized | Reported speedup |
| --- | ---: | ---: | ---: | ---: |
| SFT | 1 | 9.77 s | 0.84 s | 11.7× |
| SFT | 2 | 9.22 s | 0.20 s | 45.4× |
| PPO | 1 | 79.44 s | 13.93 s | 5.7× |
| PPO | 2 | 62.22 s | 11.97 s | 5.2× |

The first SFT step took more than four times as long as the second in the optimized run. Using only the second measurement to describe the whole run would overstate what we measured. The two PPO steps also involved different amounts of work, with two generated sequences in the first and three in the second.

The benchmark summary records elapsed seconds to two decimal places and speedups to one. Recalculating a ratio from the displayed times can therefore give a slightly different number. The verifier checks whether the reported values are compatible with rounding. I don’t have the raw high-precision step timings.

These measurements establish how long the steps took. They cannot establish whether two implementations made identical changes to model weights. The [three-run comparison](ppo-investigation.md) used the archived PPO code for all three runs.

## Time spent on the extension

The [extended run](extension.md) generated 1,024 training sequences per round for 100 rounds. I summed each recorded activity across those rounds.

| Work across 100 rounds | Minutes |
| --- | ---: |
| Generate and score 102,400 sequences | 30.76 |
| Apply 6,400 optimizer updates | 9.51 |
| Save progress and finish each round | 0.99 |
| Total time in the training rounds | **41.25** |

Generating and scoring sequences accounted for about three quarters of the time. The remainder after subtracting generation and optimization includes saving progress and finishing each round. Each row is rounded independently.

The total excludes dataset preparation, predictor training, SFT and final evaluation. I have no matched serial timing for the extended run.

[Reproduction guide](reproduction.md) · [Training settings](hyperparameters.md) · [Back to the README](../README.md)
