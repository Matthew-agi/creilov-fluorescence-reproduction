# What did I get out of a longer PPO run?

I extended the CreiLOV experiment in [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2). My starting point was the ESM-2 language model I had trained on the authors’ 86 examples. I call that model SFT, short for supervised fine-tuning.

I wanted to see if I could improve on SFT by letting ESM-2 generate its own examples and learn from their predicted fluorescence. The authors had already done this with proximal policy optimization (PPO). What surprised me was how few examples they used and how they assigned credit.

## What did I change?

One rollout is one complete sequence generated during training. The archived PPO run used five rollouts in total. It also assigned every edit in a batch the same reward, even when the sequences scored very differently. When I [repeated that training three times](ppo-investigation.md), the results varied by about as much as the gain reported in the paper.

I wanted each sequence’s score to matter. I also wanted the model to practice the task I was going to evaluate, making five changes to the starting protein.

| Question | Archived PPO | My extension |
| --- | --- | --- |
| How much experience did the model get? | Two sequences, then three | 1,024 sequences in each of 100 rounds |
| What did it receive credit for? | The best score in the batch contributed to a common reward | Each sequence’s score relative to a fixed SFT average |
| Which probabilities did PPO compare? | The current model’s and the starting SFT model’s | The current model’s and those recorded when the sequence was generated |
| What did a training example look like? | A target of 15 changes, with the most confident changes applied together | Five different positions chosen at random, with each letter predicted after the previous change |

The extended run produced 102,400 training sequences. I used each group of 1,024 twice, in batches of 32. That works out to 64 weight updates per round and 6,400 overall. I ran one experiment with all four changes. It tells me how that combination performed. It can’t tell me which change mattered most.

[Recorded settings](../extension/configs/recorded.json) · [Training history](../results/extension/training-rounds.csv) · [Where the time went](performance.md#where-did-the-41-minutes-go)

## Did reward increase?

I used the same 100 fluorescence predictors throughout. They often disagree. During training I used the fifth percentile of their predictions, a value near the low end of the 100 scores. I divided it by 4.1498, the reference score for the starting protein. I call the result the normalized reward. A value of 1 means the two scores are equal. It is a ratio of scores on a log scale, so it doesn’t tell us the percentage change in physical brightness.

![The mean reward per training round and the running average over five rounds](../results/figures/training.png)

The orange line is the SFT average I calculated before training, **0.963129**. I subtracted this fixed number from each sequence’s reward to tell PPO how well it had done. A sequence above the line received positive feedback. One below it received negative feedback.

After training, I drew a fresh set of 1,024 sequences from each model. That’s why the SFT value in the following table differs slightly from the orange line.

| Model | Mean reward on fresh sequences |
| --- | ---: |
| [My starting SFT model](../results/extension/before.json) | 0.963303 |
| [The authors’ released PPO model](../results/extension/eval-study/released-random-sites.json) | 0.963277 |
| [My extended PPO model](../results/extension/after.json) | 0.968200 |

My average reward increased by **0.004897**. I then went back to the paper’s evaluation, which uses the median prediction for each sequence. The first result looked terrible.

## Why did I get 73 edits?

I asked for 1,000 variants with five edits. I got the same sequence 1,000 times. It had 73 edits and a predicted log fluorescence of **2.75224**.

The study sampler asks ESM-2 about each position in the original protein. If ESM-2 assigns a replacement more than 90% probability, the sampler accepts it. It applies that whole group of changes before it checks whether it has reached five.

With my SFT model and the authors’ released model, four replacements passed that test. The sampler still had to draw another change. It chose a position using fixed probabilities and asked ESM-2 what belonged there in the updated sequence. With my extended model, 73 replacements passed at once. It never got to the random draw.

Making one change could affect what the model would suggest at another position. All 73 proposals came from the original protein. I had trained the extended model to see each change before predicting the next one. The evaluation above never asked it to do that.

## What if I stopped at five edits?

I kept the initial proposals and drew five of them whenever there were too many. This changed the result for extended PPO. SFT and the released model still needed another draw after the initial four changes.

| Model | Mean of 1,000 draws | Best draw | Distinct sequences |
| --- | ---: | ---: | ---: |
| SFT | 4.19470 | 4.21161 | 567 |
| Released PPO | 4.19565 | 4.21161 | 514 |
| Extended PPO | 4.07475 | 4.18131 | 1,000 |

**SFT did better here.** All three models produced five-edit sequences, but I was comparing two very different ways of choosing those five edits. [Saved draws](../results/extension/eval-exact-five/)

## What if I gave every model 73 proposals?

I took the highest-ranked replacements at 73 distinct positions for each model. I then compared the same 1,000 randomly chosen combinations of list positions. For example, a draw using entries 1, 6, 14, 20 and 40 used those entry numbers in all three lists. The corresponding edits could be different.

I also scored every combination in each list. There are 15,020,334 ways to choose five entries from 73. This covers the full list for each model. Many possible five-edit sequences fall outside those lists.

| Model | Random 1,000 mean | Best of 1,000 | Mean over all combinations | Best over all combinations |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03436 | 4.17867 | 4.03388 | 4.21298 |
| Released PPO | 4.05149 | 4.18092 | 4.04979 | 4.21221 |
| Extended PPO | 4.07603 | 4.19339 | 4.07511 | 4.21298 |

**Extended PPO did better here.** Its average rose relative to SFT and its best draw out of 1,000 scored higher. When I scored all the combinations, SFT and extended PPO tied for first.

I checked how often the two models even proposed the same thing. Of their 73 entries, 32 matched in both position and replacement. There are 201,376 ways to choose five from those 32. That’s **1.34%** of either model’s list of five-edit sequences. All ten of the highest-scoring sequences were in that small intersection, in exactly the same order.

The [single-edit control](../results/extension/search/control.json) scored 4.22164, higher than any five-edit sequence in these lists. The same judge supplied the training feedback and these rankings. I have no laboratory measurements for my new predictions.

[Scores for the three lists](../results/extension/search/summary.csv) · [Highest-scoring sequences](../results/extension/search/top-ten-per-model.csv) · [How to verify the archive](reproduction.md#check-all-45061002-scores) · [Back to the README](../README.md)
