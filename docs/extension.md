# Training and sampling answer different questions

The authors of [the CreiLOV study](https://www.nature.com/articles/s41467-026-77557-2) wanted a model they could sample repeatedly for diverse proteins with high fluorescence. A high average score and a large number of distinct outputs measure different aspects of that goal.

In my [three repetitions of PPO](ppo-investigation.md), the highest-scoring model returned the same sequence 1,000 times. I wanted to understand how much that result depended on training and how much depended on the way I asked the model for sequences.

## Experiment 2. What did the extended model learn?

The archived PPO implementation primarily rewards the highest-scoring sequence in a batch through a shared reward. The research claims concern the quality and diversity of the resulting distribution. A model can achieve a high score by repeatedly generating a single exceptional sequence.

I changed how the model received credit, increased the number of examples and matched the training task to the five-edit evaluation. I kept the starting language model and the 100 fluorescence predictors fixed.

| Question | Archived PPO | My extension |
| --- | --- | --- |
| How much experience did the model get? | Two sequences, then three | 1,024 sequences in each of 100 rounds |
| What did it receive credit for? | The best score in the batch contributed to a common reward | Each sequence’s score relative to a fixed SFT average |
| Which probabilities did PPO compare? | The current model’s and the starting SFT model’s | The current model’s and those recorded when the sequence was generated |
| What did a training example look like? | A target of 15 changes, with the most confident changes applied together | Five different positions chosen at random, with each letter predicted after the previous change |

The extended run collected 102,400 training sequences. Each group of 1,024 supplied two passes of 32 batches each. That gave 64 weight updates per round and 6,400 overall.

[Recorded settings](../extension/configs/recorded.json) · [Round log](../results/extension/training-rounds.csv) · [Training time](performance.md#time-spent-on-the-extension)

### Why are the rewards near 1 instead of 4?

The fluorescence comparisons use the median of 100 predictions. Training used a more conservative score, the fifth percentile. I divided this score by 4.1498, the reference score for the starting protein. A normalized reward of 1 means the two log scores are equal. The ratio cannot be read as a percentage of physical brightness.

![Average normalized reward across 100 rounds of training](../results/figures/training.png)

The orange line marks the fixed SFT baseline, 0.963129. I subtracted it from each sequence’s reward during training. A sequence above that line received positive feedback. One below it received negative feedback.

I then drew 1,024 fresh sequences per model. The SFT score below differs slightly from the orange line because I used a new sample.

| Model | Mean reward on fresh sequences |
| --- | ---: |
| [My starting SFT model](../results/extension/before.json) | 0.963303 |
| [The authors’ released PPO model](../results/extension/eval-study/released-random-sites.json) | 0.963277 |
| [My extended PPO model](../results/extension/after.json) | 0.968200 |

The average reward increased by 0.004897. This is a result for one training run and one scoring rule. I next asked whether the same model would perform better when I changed how I drew the sequences.

## Experiment 3. How did sampling affect the comparison?

A sampler converts model probabilities into a sequence. I used three different rules to evaluate the same trained models. Each comparison below uses median predicted log fluorescence.

### 1. The published sampling rule

The sampler considers every position in the unchanged starting protein. It accepts all replacements assigned more than 90% probability before checking the requested edit count. Those decisions share the same starting sequence. None takes the other proposed changes into account.

If more changes are needed, the sampler reassesses the resulting sequence once to determine the probabilities of choosing each position. Those probabilities remain fixed. The next replacement letter, however, depends on the sequence as edited so far. A later draw can revisit an earlier edit. This differs from applying several changes together. It also differs from processing independent sequences together on a GPU.

For the authors’ released model, four changes cleared the threshold. In my 1,000 draws, 996 retained all four and four retained three. The result was 514 distinct five-edit sequences. That count describes [my evaluation of the released model](../results/implementation/released/summary.json).

For the extended model, 73 changes cleared the threshold. The sampler finished before making a random choice. It returned the same 73-edit sequence 1,000 times, with a score of 2.75224. This output falls outside the five-edit comparison.

![The original rule returned one sequence. A random five-edit subset produced 1,000 distinct outputs from the same model.](../results/figures/diversity.png)

### 2. Five edits per output

In this evaluation, when more than five proposals passed the threshold I drew five of them at random. SFT and the authors’ released model had only four initial proposals, so their behavior stayed the same.

| Model | Mean of 1,000 draws | Best draw | Distinct sequences |
| --- | ---: | ---: | ---: |
| SFT | 4.19470 | 4.21161 | 567 |
| Released PPO | 4.19565 | 4.21161 | 514 |
| Extended PPO | 4.07475 | 4.18131 | 1,000 |

Extended PPO scored below both comparison models. The 1,000 distinct outputs also show why a count of unique sequences needs context. Random selection from a fixed list created much of that diversity.

[Study sampler results](../results/extension/eval-study/) · [Five-edit results](../results/extension/eval-exact-five/)

### 3. The same number of proposals per model

The previous comparison fixed the number of edits but left the models with very different numbers of proposals. I compared lists of 73 proposals from each model, one per position. There are 15,020,334 ways to select five entries from each list.

For the random sample I used the same 1,000 sets of list indices across models. A draw using entries 1, 6, 14, 20 and 40 used those entry numbers in all three lists. The entries themselves could differ. I also scored every combination in each list.

| Model | Random 1,000 mean | Best of 1,000 | Mean over all combinations | Best over all combinations |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03436 | 4.17867 | 4.03388 | 4.21298 |
| Released PPO | 4.05149 | 4.18092 | 4.04979 | 4.21221 |
| Extended PPO | 4.07603 | 4.19339 | 4.07511 | 4.21298 |

Extended PPO had the highest mean and the best result among the 1,000 draws. SFT and extended PPO tied when I considered every combination. The full comparison covers only the proposals on these lists.

### Why the identical top ten surprised me

Two proposals match if they specify the same position and the same replacement. The [SFT list](../results/extension/search/sft/pool.csv) and [extended PPO list](../results/extension/search/ppo/pool.csv) shared 32 of 73 proposals. A five-edit sequence can appear on both lists only when all five proposals are shared.

There are 201,376 ways to choose five entries from the shared 32. Dividing by 15,020,334 gives 1.34% of each list. Every one of the ten highest-scoring sequences fell within that intersection, in the same order.

![Only 1.34% of either list overlapped, yet all top ten ranks matched.](../results/figures/overlap.png)

The [single-edit control](../results/extension/search/control.json) scored 4.22164, above the maximum of 4.21298 in these five-edit lists. All these scores come from the same predictors that supplied training feedback. No new laboratory measurements were available to test the rankings.

[Summary](../results/extension/search/summary.csv) · [Top ten for each model](../results/extension/search/top-ten-per-model.csv) · [Archive verification](reproduction.md#check-all-45061002-scores) · [README](../README.md)
