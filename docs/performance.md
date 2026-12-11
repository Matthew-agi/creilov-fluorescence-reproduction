# How long did the CreiLOV experiment take?

I used one NVIDIA RTX A6000 with 48 GiB of memory. There were three things I wanted to time. How quickly could I train 100 fluorescence predictors? How many inputs could the ESM-2 language model process per second? How long did my extended reinforcement learning run take?

The first two measurements compare different ways of doing the same kind of work. The last is the time for one completed training run. I used PyTorch 2.6.0 and CUDA 12.4.

## Training 100 fluorescence predictors

Each row in the [study data](reproduction.md#where-the-data-came-from) contains a protein sequence and its measured log fluorescence. A predictor takes the sequence as input and tries to predict that measurement. All 100 predictors use the same 6,925 training rows and 7,202 validation rows. They start from different weights and see the training rows in different orders.

The original program trained one predictor, saved it and started another. Two predictors took almost 21 minutes. I stopped during the third.

### How much data did I need to keep on the GPU?

The code represents each of 119 letters with 21 numbers. That gives 2,499 numbers per sequence. I added a final zero so each row would occupy a multiple of 16 bytes. With four bytes per number, the training and validation inputs together took about **135 MiB**. The measured values took another 55 KiB.

I copied those arrays to the GPU once. Each predictor could then select a different batch of 128 rows from the same arrays. The GPU calculated the predictions and weight changes for all 100 models together. Each kept its own weights, optimizer history, validation scores and best saved model.

### How did I count the updates?

One pass through 6,925 training rows takes 55 batches, including a shorter last batch. Each predictor finished 2,000 passes through the data. That’s 110,000 updates per predictor. A single batched step that updates 100 predictors counts as 100 predictor updates.

| Run | Completed predictors | Elapsed time | Predictor updates | Updates per second |
| --- | ---: | ---: | ---: | ---: |
| Serial | 2 | 1,254.47 s | 220,000 | 175.37 |
| Batched | 100 | 1,465.54 s | 11,000,000 | 7,505.76 |

The ratio of those rates is **42.8×**. I measured the time from the start of predictor training to the last logged measurements for the completed predictors. This includes setup and validation. I excluded the unfinished third predictor from the serial timing. I never timed a complete serial run of 100 models.

The [timing record](../results/experiments/throughput/judge-training.csv) includes UTC timestamps and file hashes. The start times have one-second precision. The two serial hashes identify the original metrics files, which remain on the host. The batched hash identifies the uncompressed [epoch log](../results/implementation/judge/reward-epochs.jsonl.gz). The verification command checks that log and calculates both rates from the recorded times.

### What else changed?

I used one GPU process. Once the data was on the GPU there were no batches for CPU workers to deliver. I used [batched matrix multiplication](../implementation/reward_model/batched.py) to evaluate the 100 networks together, fused Adam to group the optimizer’s arithmetic and CUDA graphs to replay the same operations each step. The timing measures the combined effect of those changes.

I stored the values as 32-bit floats and allowed TF32 for matrix multiplication. TF32 uses less precision for part of the calculation. The two implementations also draw different random numbers. I expected the trained weights to differ, so I checked the resulting predictors against [2,401 measured examples](../results/implementation/judge/held-out.json).

The training log shows that all 100 predictors ran through the final epoch. The code can drop models that finish early when half or fewer remain. That feature contributed no speedup here.

## How many questions could ESM-2 answer at once?

I gave the fine-tuned ESM-2 model 1,024 copies of a fill-in-the-blank task. Each input had 119 protein letters and two special tokens. The model predicted the missing letter. I kept the inputs in the same order and changed the number of questions in each call.

The model and inputs were already on the GPU. I used one caller, waited for each batch to finish and measured three passes after warm-up. The table reports the median time. PyTorch automatically used 16-bit arithmetic for eligible operations.

| Batch size | Model calls | Seconds for 1,024 inputs | Inputs/s | Peak allocated GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,024 | 33.753 | 30.34 | 3.73 |
| 8 | 128 | 4.671 | 219.23 | 3.77 |
| 32 | 32 | 3.872 | 264.44 | 3.94 |
| 512 | 2 | 3.663 | 279.54 | 7.27 |
| 1,024 | 1 | 3.665 | 279.38 | 10.81 |

![The number of inputs processed per second rises quickly and levels off near 280](../results/figures/throughput.png)

A batch of 32 reached 94.6% of the fastest throughput I measured. Batches of 512 and 1,024 took almost exactly the same time. Their individual measurements overlapped, while the larger batch used another 3.54 GiB of memory.

Going from one input per call to 512 gave a **9.21×** speedup. This test covered a forward pass, the calculation that produces predictions. Generating a whole sequence, scoring it and updating ESM-2 all involve additional work.

[Benchmark code](../experiments/throughput/forward.py) · [Configuration](../results/experiments/throughput/config.json) · [Individual timings](../results/experiments/throughput/timings.jsonl) · [All 11 batch sizes](../results/experiments/throughput/curve.csv)

## Where did the 41 minutes go?

In the [extended PPO experiment](extension.md), I collected 1,024 complete sequences per round for 100 rounds. I summed the times recorded in the [training log](../results/extension/training-rounds.csv).

| Work across 100 rounds | Minutes |
| --- | ---: |
| Generate and score 102,400 sequences | 30.76 |
| Apply 6,400 optimizer updates | 9.51 |
| Save progress and finish each round | 0.99 |
| Total time in the training rounds | **41.25** |

The last category is the time left after subtracting generation, scoring and optimization. I rounded the rows independently. The total excludes initial setup, training the 100 predictors, supervised fine-tuning and the separate evaluation runs.

About three quarters of the time went into collecting and scoring sequences. I didn’t run the same 100 rounds with the original implementation, so I have no end-to-end speedup for PPO.

[Back to the README](../README.md) · [Training settings and sources](hyperparameters.md)
