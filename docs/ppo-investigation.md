# How consistently did PPO improve on supervised fine-tuning?

Blalock and colleagues reported mean predicted log fluorescence of 4.184 after supervised fine-tuning (SFT) and 4.199 after proximal policy optimization (PPO). The difference was **+0.015**. I wanted to know whether I could reliably reproduce that gain. [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf)

Two experiments can give different answers to that question. Drawing another 100 sequences from the same trained model tells me how much the evaluation varies. Repeating PPO from the same SFT model tells me how much the training outcome varies.

## What happened when I repeated training?

I ran the archived PPO code with three random seeds. Every run started from the same SFT weights and used the same 100 fluorescence predictors. The first update used two complete sequences and the second used three.

After each update I evaluated the exponential moving average of the model’s weights. This is the saved model that combines the latest weights with earlier weights. I used evaluation seed 7028 for every model and requested 1,000 five-edit sequences. All draws in this comparison contained exactly five edits.

Each sequence’s score is the median of 100 predictions. I counted repeated sequences each time they appeared. The SFT row gives the reference score for both comparisons.

| Training seed | After update 1 | After update 2 | Final change from SFT | Distinct final sequences / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| [SFT baseline](../results/implementation/sft) | 4.19470 | 4.19470 | — | 567 |
| [2549](../results/experiments/seed-variance/seed-2549/) | 4.19381 | 4.19441 | −0.00029 | 538 |
| [2550](../results/experiments/seed-variance/seed-2550/) | 4.19512 | 4.21053 | +0.01583 | 1 |
| [2551](../results/experiments/seed-variance/seed-2551/) | 4.19497 | 4.17849 | −0.01622 | 998 |

![After update one all three scores were near SFT. The second update produced a gain, a loss and a nearly unchanged result.](../results/figures/seeds.png)

The run with seed 2550 came closest to reproducing the published gain. It returned one distinct sequence. The run with seed 2551 had 998 distinct outputs and the lowest mean. These three observations aren’t enough to establish a general tradeoff between diversity and brightness.

## How uncertain is the average change?

For each seed I subtracted the SFT score from the PPO score. I then calculated the mean and sample standard deviation of the three differences. The standard deviation measures how far the runs spread out. The interval estimates how precisely three runs determine the mean.

| Checkpoint | Mean change | Standard deviation across runs | 95% interval for mean change | Two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Update 1 | −0.00007 | 0.00071 | [−0.00184, +0.00170] | 0.878 |
| Update 2 | −0.00023 | 0.01602 | [−0.04002, +0.03957] | 0.983 |

The intervals and two-sided p-values come from a one-sample Student’s t test against zero with two degrees of freedom. There are only three independent PPO runs. More evaluation draws improve the estimate for each model but they don’t increase the number of training runs. With so few runs the intervals depend heavily on the test’s assumptions.

The final interval includes substantial gains and losses. I couldn’t establish a consistent improvement. The experiment also cannot identify the cause of the variation. I didn’t compare PPO with random weight changes or randomized rewards.

## Could the evaluation alone explain a gain of 0.015?

I drew two groups of 100 scores from the same 1,000 SFT predictions. Each draw could repeat a previous one. I subtracted the group means and repeated the comparison 200,000 times.

- The central 95% of differences ranged from −0.00406 to +0.00405.
- No absolute difference reached 0.014. That is the smallest gap consistent with the paper’s two means rounded to three decimal places.

For my SFT model, a difference of 0.015 would be unusual from sampling alone. It was comparable to the **0.01602** standard deviation across trained models. I didn’t have the authors’ SFT model, so this calculation describes my reproduction.

## Why investigate the reward?

The archived procedure used the highest-scoring sequence in a batch to calculate a reward shared by every action. Different edits could still contribute different gradients because the model assigned them different probabilities. The shared reward itself gave no indication of which sequence had scored better.

For a fixed batch and a positive reward held constant during differentiation, that common scalar factors out of the clipped PPO loss. It changes the magnitude of the gradient while preserving its direction. This observation motivated the [extended experiment](extension.md). I changed several training choices together, so I can’t attribute the outcome to the reward alone.

[Analysis code](../experiments/seed_variance/analyze.py) · [Three-run summary](../results/experiments/seed-variance/summary.json) · [Saved predictions](../results/experiments/seed-variance/) · [README](../README.md)
