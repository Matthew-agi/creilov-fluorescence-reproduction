# Training performance on one RTX A6000

There are two different measurements in the README. For the 100 fluorescence predictors I counted how many updates the GPU completed per second. For ESM-2 I compared the time spent on individual training steps. The results describe different parts of the experiment and cannot be combined into a single speedup.

## Training the fluorescence predictors

Each predictor learned from the same [6,925 training rows and 7,202 validation rows](reproduction.md#where-the-data-came-from). Each row contains a protein sequence and a measured fluorescence value. The original program trained one predictor at a time. The optimized program kept the encoded sequences and measurements on the GPU and trained all 100 together.

The encoded inputs occupied about 135 MiB. Separate shuffles gave the models different batches. Each model retained its own weights, optimizer history, validation results and stopping decision. The [batched implementation](../implementation/reward_model/batched.py) grouped the matrix calculations and used CUDA graphs to replay repeated operations. The two runs used PyTorch 2.6.0 and CUDA 12.4. The optimized trainer stored 32-bit values and allowed TF32 for matrix multiplication.

### What counts as an update?

A batch of 128 rows updates one predictor once. With 6,925 rows, a complete pass through the data takes 55 batches. All completed models trained for 2,000 passes, or 110,000 updates each. When a batched operation updates 100 models, I count 100 predictor updates.

| Run | Completed predictors | Elapsed time | Predictor updates | Updates per second |
| --- | ---: | ---: | ---: | ---: |
| Serial | 2 | 1,254.47 s | 220,000 | 175.37 |
| Batched | 100 | 1,465.54 s | 11,000,000 | 7,505.76 |

The ratio of the two rates is **42.8×**. The serial run stopped during the third predictor. Its timing covers only the first two completed predictors. The batched run includes all 100. I didn’t extrapolate a completion time for the serial run.

### Where did the times come from?

The [timing record](../results/experiments/throughput/judge-training.csv) gives the UTC start of each training stage and the final metrics write for the completed predictors. The interval includes setup and validation. The starts have one-second precision.

The [verification command](reproduction.md#check-the-numbers-in-the-readme) checks the hash of the uncompressed [batched training log](../results/implementation/judge/reward-epochs.jsonl.gz), the number of active models and the update count. The two original serial log files are absent from the repository. Their hashes and timing boundaries are preserved in the timing record.

## Training ESM-2

Supervised fine-tuning (SFT) trains the language model on 86 examples. The optimized path avoids starting 32 data-loading processes for that small dataset and skips loading the judge when the training loss only uses the teaching examples.

During proximal policy optimization (PPO), the optimized implementation records what the model saw at each decision. It groups the calculations for those saved inputs when computing gradients. The times below cover training steps, including work beyond a single prediction.

| Stage | Step | Archived | Optimized | Reported speedup |
| --- | ---: | ---: | ---: | ---: |
| SFT | 1 | 9.77 s | 0.84 s | 11.7× |
| SFT | 2 | 9.22 s | 0.20 s | 45.4× |
| PPO | 1 | 79.44 s | 13.93 s | 5.7× |
| PPO | 2 | 62.22 s | 11.97 s | 5.2× |

I kept the first and second steps separate because their timings differ substantially. The [benchmark summary](../results/experiments/throughput/training-steps.csv) preserves the reported times and speedups. The original high-precision timings are unavailable here. Dividing rounded seconds can give a slightly different ratio.

The verifier checks that the reported ratios are compatible with the rounding of the displayed times. This is a consistency check. It cannot establish whether the two programs made identical weight updates. The [three-run analysis](ppo-investigation.md) uses the archived PPO procedure throughout.

## Time spent on the extension

The extended experiment ran for **41.25 minutes** across 100 training rounds. I summed the times recorded in the [round log](../results/extension/training-rounds.csv).

| Work across 100 rounds | Minutes |
| --- | ---: |
| Generate and score 102,400 sequences | 30.76 |
| Apply 6,400 optimizer updates | 9.51 |
| Save progress and finish each round | 0.99 |
| Total time in the training rounds | **41.25** |

The last category is the difference between the total round time and the two explicitly timed activities. Rounding each row independently accounts for the small difference in their sum. These times exclude preparation, predictor training, SFT and the final comparisons.

[Back to the README](../README.md) · [Extension results](extension.md)
