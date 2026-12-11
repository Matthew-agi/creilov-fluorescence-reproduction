# Did PPO improve the model, or did we get a good draw?

Blalock and colleagues reported a gain of **0.015** in predicted log fluorescence after applying proximal policy optimization (PPO) to a model that had already completed supervised fine-tuning (SFT). Their [100-draw comparison](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) gave an average score of 4.184 for SFT and 4.199 for PPO.

There are two ways a repeated experiment could give a different result. The same model could produce a different set of sequences. Or I could train the model again and end up with different weights. I measured those effects separately.

## 1. How much does the score change if I keep the model fixed?

I had [1,000 predictions from my SFT model](../results/implementation/sft/). Each prediction was the median log fluorescence estimated by 100 neural networks for one sequence.

I sampled 100 scores from that file, allowing repeats, and calculated their mean. I drew a second group the same way and subtracted one mean from the other. Both groups came from the same model, so the only reason for a difference was which scores happened to be drawn.

Across 200,000 comparisons, the middle 95% of differences fell between **−0.00406 and +0.00405**. Even allowing for rounding, the paper’s two means differ by at least 0.014. None of the simulated differences was that large in either direction.

A gain of 0.015 would be surprising if I simply sampled my SFT model twice. The authors’ SFT weights were unavailable, so I can’t say how much their model would have varied.

## 2. How much does the score change if I repeat training?

I started PPO three times from the same SFT weights. I kept the 100 fluorescence predictors fixed. Only the training seed changed. That seed determines the random draws made during training.

Each run had two updates. The first used two generated sequences. The second used three. I evaluated the saved moving average of the weights after each update. I used the same evaluation seed, 7028, and requested 1,000 five-edit sequences from each model. Every sequence in this comparison had exactly five edits.

| Training seed | After update 1 | After update 2 | Final change from SFT | Distinct final sequences / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| [SFT baseline](../results/implementation/sft) | 4.19470 | 4.19470 | — | 567 |
| [2549](../results/experiments/seed-variance/seed-2549/) | 4.19381 | 4.19441 | −0.00029 | 538 |
| [2550](../results/experiments/seed-variance/seed-2550/) | 4.19512 | 4.21053 | +0.01583 | 1 |
| [2551](../results/experiments/seed-variance/seed-2551/) | 4.19497 | 4.17849 | −0.01622 | 998 |

![For each seed, the plot shows the change from SFT after the first and second updates.](../results/figures/seeds.png)

After one update, every run was within 0.001 of SFT. After two, seed 2550 gained about as much as seed 2551 lost. The average across seeds was close to zero.

## 3. What did the highest average conceal?

A model can earn a high average by repeatedly returning one high-scoring sequence. That is exactly what happened with seed 2550. I counted how many times each model’s most frequent output appeared in its 1,000 draws.

| Training seed | After the first update | After the second update |
| --- | ---: | ---: |
| 2549 | 13 | 11 |
| 2550 | 14 | 1,000 |
| 2551 | 13 | 2 |

The highest **average** came from seed 2550. The highest **individual score** came from seed 2551, the run with the lowest average. Its best draw scored 4.21299. Which model looks better depends on whether we care about a typical draw, the best draw or the variety of outputs.

These counts describe what the sampling procedure returned. They cannot establish that the model itself assigned all its probability to one sequence. The [sampling experiment](extension.md) shows why that distinction matters.

## 4. How precise is the estimate?

I subtracted the SFT mean from each run’s mean. I then calculated the standard deviation of those three differences and a 95% confidence interval for their average.

| Checkpoint | Mean change | Standard deviation across runs | 95% interval for mean change | Two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Update 1 | −0.00007 | 0.00071 | [−0.00184, +0.00170] | 0.878 |
| Update 2 | −0.00023 | 0.01602 | [−0.04002, +0.03957] | 0.983 |

The intervals and two-sided p-values use a one-sample Student’s t test against zero with two degrees of freedom. With only three observations, the intervals depend heavily on the assumptions of that test. Collecting more draws from each model improves the estimates of those models’ means. It leaves the number of independent PPO runs at three.

The final standard deviation of **0.01602** was about as large as the published improvement. The results leave room for both a meaningful gain and a meaningful loss. They do not tell us whether five training sequences caused the variation or whether random changes to the weights would have produced similar outcomes.

## Why this motivated the extension

The authors’ archived code gave every action in a batch a shared reward based primarily on the best sequence. If two sequences scored differently, the reward itself didn’t tell the model which had done better.

For a fixed batch, a positive shared reward held constant during differentiation factors out of both terms of the clipped PPO objective. It scales the gradient without changing its direction. Individual edits can still contribute different gradients because their probabilities differ.

That observation motivated the change to individual rewards in the extension. The extension also changed the training budget and sampling procedure, so it cannot isolate the effect of reward assignment.

[Saved predictions](../results/experiments/seed-variance/) · [Summary statistics](../results/experiments/seed-variance/summary.json) · [Analysis code](../experiments/seed_variance/analyze.py) · [Back to the README](../README.md)
