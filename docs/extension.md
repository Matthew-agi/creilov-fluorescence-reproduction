# Why did the ranking change when I changed the sampler?

The longer PPO run produced three results that look contradictory at first glance.

| What I compared | SFT | Extended PPO | Higher value |
| --- | ---: | ---: | --- |
| Average training reward on 1,024 new sequences | 0.963303 | 0.968200 | Extended PPO |
| Mean predicted log fluorescence when each output had five edits | 4.19470 | 4.07475 | SFT |
| Mean predicted log fluorescence for 1,000 random combinations from equal-sized lists | 4.03436 | 4.07603 | Extended PPO |

The first comparison asks whether the model improved on its training objective. The second asks what a user would receive after requesting a five-edit sequence. The third asks how the models’ proposals compare when they have the same number of chances to contribute to a sequence.

## Why I changed the training experiment

The authors of [the CreiLOV study](https://www.nature.com/articles/s41467-026-77557-2) wanted a model that could repeatedly generate different sequences with high fluorescence. In my [three repetitions of the original training](ppo-investigation.md), the highest-scoring model returned the same sequence 1,000 times.

Their archived PPO implementation primarily rewards the highest-scoring sequence in a batch through a shared reward. Their research claims concern the quality and diversity of the resulting distribution.

Consider two sequences with different scores. The same reward applies to both, even though one performed much worse. I wanted to see what would happen if the model received feedback about each sequence separately. I also wanted to observe more than two training updates and to evaluate the same number of edits the model practiced during training.

## Experiment 2. Did the extended model earn a higher reward?

I began with the same supervised fine-tuning (SFT) model and the same 100 fluorescence predictors used in the reproduction. A rollout is one complete sequence produced by the language model. Proximal policy optimization (PPO) uses the feedback from those rollouts to change the model’s weights.

| Question | Archived PPO | My extension |
| --- | --- | --- |
| How much experience did the model get? | Two sequences, then three | 1,024 sequences in each of 100 rounds |
| What did it receive credit for? | The best score in the batch contributed to a common reward | Each sequence’s score relative to a fixed SFT average |
| Which probabilities did PPO compare? | The current model’s and the starting SFT model’s | The current model’s and those recorded when the sequence was generated |
| What did a training example look like? | A target of 15 changes, with the most confident changes applied together | Five different positions chosen at random, with each letter predicted after the previous change |

The extended model generated 102,400 training sequences. I used each group of 1,024 twice, in batches of 32. This gave 64 weight updates per round and 6,400 across all 100 rounds. I ran this configuration once, so the results describe the combined effect of the changes.

### Reading the training curve

Each of the 100 predictors gives a slightly different estimate of log fluorescence. For training I used a value near the low end of those estimates, the fifth percentile. I divided that value by 4.1498, the reference score for the starting protein. This produces a normalized reward close to 1. It would be incorrect to interpret the difference between two such rewards as a percentage change in physical brightness.

![Average reward during training, with the fixed SFT baseline shown in orange](../results/figures/training.png)

The orange line marks the reference I used during training. I calculated the mean SFT reward once, before training, and kept it fixed at 0.963129. A sequence above that line received positive feedback. A sequence below it received negative feedback.

I then asked each model for 1,024 fresh sequences. The SFT mean below differs slightly from the orange line because it comes from a separate sample.

| Model | Mean reward on fresh sequences |
| --- | ---: |
| [My starting SFT model](../results/extension/before.json) | 0.963303 |
| [The authors’ released PPO model](../results/extension/eval-study/released-random-sites.json) | 0.963277 |
| [My extended PPO model](../results/extension/after.json) | 0.968200 |

Extended PPO earned **0.004897 more reward than SFT** on average. Would a user requesting five edits also receive sequences with higher predicted fluorescence?

[Experiment configuration](../extension/configs/recorded.json) · [Training history](../results/extension/training-rounds.csv) · [Elapsed time](performance.md#time-spent-on-the-extension)

## Experiment 3. How did the model behave under different sampling rules?

The following comparisons keep the trained models fixed. They all use the median predicted log fluorescence for each sequence. Only the way the sequences were selected changes.

### The original rule could finish before making a random choice

The sampler first considered each position in the unmodified protein. It applied every replacement above 90% confidence together. At that point it checked whether the sequence already had the requested number of changes.

When more edits were necessary, the sampler reassessed the edited sequence once to determine how likely it was to choose each position. It kept those position probabilities fixed. Each later prediction of a replacement letter still saw the sequence as edited so far.

For the authors’ released model, four proposals passed the initial threshold. That left room for another choice. Of the [1,000 saved draws](../results/implementation/released/), 996 retained all four initial proposals. The other four retained three because later choices could revisit a position. I counted 514 distinct final sequences.

For my extended model, 73 proposals passed the threshold. All 73 were already present when the sampler checked the requested count of five. It returned one sequence with a score of 2.75224 every time. I excluded that result from the five-edit comparisons.

### Holding the edit count fixed

I kept the study’s rule for models that proposed fewer than five initial changes. When the list exceeded five, I randomly selected five from the list. The extended model now returned 1,000 distinct sequences.

![The same extended model returned one distinct sequence under the original rule and 1,000 under the five-edit limit](../results/figures/diversity.png)

| Model | Mean of 1,000 draws | Best draw | Distinct sequences |
| --- | ---: | ---: | ---: |
| SFT | 4.19470 | 4.21161 | 567 |
| Released PPO | 4.19565 | 4.21161 | 514 |
| Extended PPO | 4.07475 | 4.18131 | 1,000 |

Under this rule, SFT and the authors’ released model both outscored extended PPO. The extended model’s increase in output diversity came from changing the selection rule. Its weights were identical in both evaluations.

[Original rule](../results/extension/eval-study/) · [Five-edit limit](../results/extension/eval-exact-five/)

### Holding the number of proposals fixed

The preceding comparison gave one model 73 initial proposals and the others four. I next used each model’s highest-ranked proposals at 73 distinct positions. For every model, there were 15,020,334 ways to choose five entries from its list.

I drew the same 1,000 combinations of list indices for each model. For example, if one draw used entries 1, 6, 14, 20 and 40, it used those indices in each list. The entries themselves could be different. I also compared the full set of combinations to see whether the random sample was representative.

| Model | Random 1,000 mean | Best of 1,000 | Mean over all combinations | Best over all combinations |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03436 | 4.17867 | 4.03388 | 4.21298 |
| Released PPO | 4.05149 | 4.18092 | 4.04979 | 4.21221 |
| Extended PPO | 4.07603 | 4.19339 | 4.07511 | 4.21298 |

The random sample and the full comparison gave the same ordering by average score. Extended PPO led both. Its best random draw also scored highest. When I scored every combination, SFT and extended PPO tied for first.

### How could two different lists have identical top results?

The [SFT list](../results/extension/search/sft/pool.csv) and [extended PPO list](../results/extension/search/ppo/pool.csv) agreed on 32 of 73 proposals. Agreement requires both the same position and the same replacement.

A five-edit sequence can belong to both lists only if all five proposals come from those 32 shared entries. There are 201,376 ways to choose five from 32. That represents **1.34%** of the 15,020,334 combinations in either list.

![Only 1.34% of the combinations overlapped. The same ten sequences occupied the top ten positions in both lists.](../results/figures/overlap.png)

All ten highest-scoring sequences fell in that intersection, in the same order. The models differed much more in the average quality of their proposals than in the best results available from them.

The [single-edit control](../results/extension/search/control.json) scored 4.22164, higher than the best five-edit result of 4.21298. All these comparisons use the same predictors that supplied training feedback. They leave the actual brightness of the new sequences unresolved.

[Results table](../results/extension/search/summary.csv) · [Top ten lists](../results/extension/search/top-ten-per-model.csv) · [Archive verification](reproduction.md#check-all-45061002-scores) · [Back to the README](../README.md)
