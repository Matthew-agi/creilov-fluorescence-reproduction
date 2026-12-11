# How much of the PPO result was noise?

In [the CreiLOV study](https://www.nature.com/articles/s41467-026-77557-2), Blalock et al. first taught a protein language model to predict missing letters in 86 examples. This was supervised fine-tuning (SFT). They then used proximal policy optimization (PPO) to train it on scores for sequences it generated itself.

The authors reported a mean predicted log fluorescence of 4.184 after SFT and 4.199 after PPO. How often would I get that **+0.015** if I trained again?

I had two sources of randomness to consider. I could ask the same trained model for another sample of sequences. I could also go back to the SFT model, run PPO again and end up with a different model. I looked at both.

## What if I just sampled again?

The paper’s [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) reports 100 draws per model. I had 1,000 draws from my SFT model, each scored by the same 100 fluorescence predictors. The score for each draw was the median prediction.

I drew two groups of 100 scores at random from those 1,000, allowing repeats. I subtracted one group’s average from the other and repeated the comparison 200,000 times.

In 95% of comparisons, the difference fell between **−0.00406 and +0.00405**. None reached 0.014 in either direction. I used 0.014 because the authors rounded both means to three decimals.

I would have been surprised to see a difference as large as the paper’s just from sampling my SFT model twice. This calculation only describes the scores I observed from my model. I didn’t have the authors’ SFT weights.

## What if I trained again?

I ran the authors’ archived PPO code three times. Each run started with the same SFT weights and used the same 100 predictors. I changed the training seed, the number that starts the random number generator.

Each run had two updates. ESM-2 generated two complete sequences for the first and three for the second. After each update I evaluated the model’s exponential moving average (EMA), a running average of the weights. I asked for 1,000 sequences with five edits and used the same evaluation seed, 7028, every time.

| Training seed | After update 1 | After update 2 | Final change from SFT | Distinct final sequences / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| [SFT baseline](../results/implementation/sft) | 4.19470 | 4.19470 | — | 567 |
| [2549](../results/experiments/seed-variance/seed-2549/) | 4.19381 | 4.19441 | −0.00029 | 538 |
| [2550](../results/experiments/seed-variance/seed-2550/) | 4.19512 | 4.21053 | +0.01583 | 1 |
| [2551](../results/experiments/seed-variance/seed-2551/) | 4.19497 | 4.17849 | −0.01622 | 998 |

![Each row follows a training run from its first to its second update. Zero means it scored the same as SFT.](../results/figures/seeds.png)

With seed 2550 I reproduced a gain about the size of the published one. That model gave me the same sequence all 1,000 times. With seed 2551 I got 998 different sequences and a loss of roughly the same size.

### How much confidence do I have in the average?

I have three independent PPO runs from one starting model. Drawing 1,000 sequences from each gives me a better estimate of each model’s score. It still leaves me with three observations of how training varies.

| Checkpoint | Mean change | Standard deviation across runs | 95% interval for mean change | Two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Update 1 | −0.00007 | 0.00071 | [−0.00184, +0.00170] | 0.878 |
| Update 2 | −0.00023 | 0.01602 | [−0.04002, +0.03957] | 0.983 |

For each update I subtracted the SFT mean from each run’s mean. The table uses a one-sample Student’s t interval and a two-sided test against zero, with two degrees of freedom. With only three runs the interval depends heavily on the assumptions of that test.

The average change after PPO was **−0.00023**. The interval includes gains and losses considerably larger than 0.015. I couldn’t tell whether the expected gain was positive. I also didn’t run a control with random rewards or randomly perturbed weights, so these results can’t show that PPO behaved like either one.

[Three-run summary](../results/experiments/seed-variance/summary.json) · [Saved predictions](../results/experiments/seed-variance/) · [Analysis code](../experiments/seed_variance/analyze.py)

## What feedback did PPO receive?

Suppose the model produces two sequences. One gets a high score and the other gets a low score. I would expect those two scores to affect how the model learns from the two sequences.

The [archived configuration](../implementation/configs/ppo-650m-v12.yaml) uses the higher score to calculate one reward for the entire batch. The edits have different probabilities, so their contributions to the update can differ. But the reward itself gives no indication of which sequence scored better.

There’s a useful mathematical consequence. For a fixed batch, a positive reward that stays constant during differentiation factors out of both terms in the clipped PPO loss. Multiplying the whole loss by the same positive number changes the size of its gradient and leaves its direction unchanged. The next batch and the optimizer can still affect how training evolves. I didn’t isolate the effect of the reward in a separate training run.

## Why the optimized run diverged

I also ran a version of PPO that grouped calculations to save time. I saved the input the model saw at each decision and replayed those inputs together when calculating gradients. I expected the update to stay approximately the same.

With training seed 2549 the archived code returned 538 distinct five-edit sequences. My implementation returned one eight-edit sequence over and over. The [sampling rule](extension.md#why-did-i-get-73-edits) explains how a request for five edits could produce eight. It didn’t explain why the two models differed in the first place.

### How large should the first update have been?

I compared the weights directly, before averaging them. I subtracted the starting SFT weights from the weights after the first PPO update and measured the length of that difference, called the L2 norm.

The two lengths were **0.510608 and 11.573489**. A 22.7-fold difference seemed large for a change in how I grouped the calculations. I checked which weights actually moved. In the archived run only 11 of the 27 selected tensors changed. A tensor here is one named array of weights or biases. Those 11 arrays contained only 12,833 values. All 27 together contained 27,879,713.

That gave me a way to check the explanation. On the first step of Adam, the optimizer used here, a weight with a sufficiently large gradient moves by roughly its learning rate. If array $i$ has $n_i$ participating values and learning rate $\eta_i$, the approximate length of the update is

$$
\lVert\Delta w\rVert_2 \approx \sqrt{\sum_i n_i\eta_i^2}.
$$

This approximation assumes the gradient is large relative to Adam’s small numerical stabilizer. Using the [recorded learning rates](../implementation/configs/ppo-650m-v12.yaml), I got the following estimates.

| Weights included | Estimated length | Measured length |
| --- | ---: | ---: |
| 10 normalization arrays and the output bias | 0.510612 | 0.510608 |
| All 27 selected arrays | 11.575133 | 11.573489 |

That accounted for the size of the discrepancy. Why were the other 16 arrays missing?

### What happened when I disabled the cache?

PyTorch can run some operations at lower precision to save time. Its autocast feature can keep a lower-precision copy of a weight and reuse it. The archived loop first made those copies while gradient tracking was off. Later it reused them for a calculation that needed gradients. PyTorch had no connection back to the original linear weights.

I reran the archived code with caching disabled. I kept the same code, configuration, starting model and training seed. All 27 arrays changed. I also checked the direction of the update. A cosine similarity of 1 means two updates point in exactly the same direction. Zero means they’re perpendicular.

| Implementation | Cache setting | Tensors changed / 27 | First update length | Similarity to optimized run with replay cache off | Mean after both updates | Actual edits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Archived | On throughout | 11 | 0.510608 | 0.0441 | 4.19441 | 5 |
| Archived | Off throughout | 27 | 11.573473 | 0.9957 | — | — |
| Optimized | Off during replay | 27 | 11.573489 | 1.0000 | 3.99885 | 8 |
| Optimized | On during replay | 27 | 11.573358 | 0.9048 | 3.98061 | 8 |

![Disabling the cache in the archived loop brought its first update close to the optimized update in both size and direction](../results/figures/autocast.png)

The final two columns use the averaged model after both updates. The archived run with caching disabled stopped after saving the first update. The two eight-edit results fall outside the five-edit comparison. Changing the scope of gradient clipping alone produced identical first-update weights in the optimized runs.

[Recorded weight comparisons](../results/experiments/autocast/first-update.csv)

### Could I reproduce this without ESM-2?

I used a small linear layer followed by a normalization layer. I gave it random inputs on an RTX A6000 running PyTorch 2.6.0 and CUDA 12.4. I checked whether PyTorch calculated gradients for the linear layer after the initial pass with tracking off.

| What I did after the initial pass | Linear layer received gradients |
| --- | --- |
| Cache enabled, ordinary backward | No |
| Cache disabled, ordinary backward | Yes |
| Cache enabled, one checkpoint replay | No |
| Cache enabled, two checkpoint replays | Yes |
| Two replays with worker cache clearing suppressed | No |
| Two replays after restoring cache clearing | Yes |

A replay means repeating a calculation while working backwards through the network. The first replay on PyTorch’s worker thread reused the disconnected copies. Leaving that replay cleared the cache. The second replay created new copies with gradient tracking on. Preventing the worker from clearing the cache made the gradients disappear again.

This accounts for the difference between the two implementations **in my environment**. I don’t know which weights received gradients in the authors’ original training run.

[PyTorch weight cache](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/autocast_mode.cpp#L34-L44) · [When PyTorch clears the cache](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/amp/autocast_mode.py#L357-L360) · [Synthetic test](../experiments/autocast/check.py)

## Verify the evidence

From the repository root, `uv run --locked --python 3.11 python -m evaluation` recalculates the training and sampling statistics from the stored predictions. It checks the recorded weight comparisons against the saved summary. Measuring those weight changes again would require the original remote checkpoints.

The separate CUDA command `uv run --locked --python 3.11 python -m experiments.autocast.check` runs the small network with synthetic inputs.

[Back to the README](../README.md) · [What I changed in the extension](extension.md)
