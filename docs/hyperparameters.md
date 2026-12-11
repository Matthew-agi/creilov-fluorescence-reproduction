# What did each training run actually use?

The [CreiLOV paper](https://www.nature.com/articles/s41467-026-77557-2) describes the research method. The [released configurations](../implementation/configs/) record the settings for particular runs. This guide explains how those settings translate into training examples, model updates and evaluation draws. It also identifies the decisions I made when reproducing and extending the study.

## Four different training budgets

| Model | What counts as one example? | Examples per batch | Training completed |
| --- | --- | --- | --- |
| Each fluorescence predictor | One sequence paired with a lab measurement | 128 rows | 2,000 passes through 6,925 rows |
| ESM-2 during SFT | One of the authors’ teaching sequences with letters hidden | 8 sequences | One pass through 86 sequences, or 11 updates |
| ESM-2 during archived PPO | One complete sequence generated from the same starting protein | 2 sequences, then 3 | 2 updates |
| ESM-2 during my extension | One complete sequence generated during that round | 1,024 collected per round, 32 per update | 100 rounds, or 6,400 updates |

A batch size of one can be misleading here. In the archived PPO run it refers to one starting protein. The language model generated multiple sequences from that same protein before updating its weights. Each completed sequence is one rollout.

The **1,000 trials** reported for supervised fine-tuning were separate experiments to choose settings. The **1,000 draws** used for evaluation were sequences sampled after training. Neither number describes the number of weight updates.

[Predictors](#fluorescence-predictors) · [Teaching examples](#how-the-authors-obtained-86-examples) · [SFT](#supervised-fine-tuning) · [PPO](#the-authors-ppo-run) · [Extension](#what-i-changed-in-the-extension) · [Evaluation](#how-to-read-the-scores)

## Fluorescence predictors

The 100 predictors learned to estimate log fluorescence from a sequence. They shared the same training measurements. Each had its own initial weights, validation scores and saved model.

[Supplementary Tables 2–4](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) describe a grid search. I used the values in the authors’ `Training_MLP_Ensemble.py`. The release doesn’t establish every combination they tried, each trial’s score or the original initialization seeds.

| Setting | Value in the reproduction | Where it came from |
| --- | --- | --- |
| Input and target | 119 letters and one measured log fluorescence value | The authors’ processed sequence and `log_mean` columns |
| Training, validation and test rows | 6,925, 7,202 and 2,401 | Row numbers in the authors’ release |
| Input representation | 21 numbers per letter, including a fallback category | The authors’ fixed encoding |
| Network | 2,499 inputs, 400 hidden units and one output | The authors’ two linear layers with a ReLU activation |
| Dropout | 0.1 | The model code replaces an earlier value of 0.2. During training it randomly sets some activations to zero. |
| Error measure | Mean squared error | The authors averaged the squared differences between measurements and predictions. |
| Optimizer | Adam, learning rate 0.000001, weight decay 0.001 | The authors’ training code kept the learning rate fixed. |
| Model selection | Lowest validation error per predictor | The code checked once per epoch and kept the best weights seen so far. |
| When to stop | 400 checks without improvement or 2,000 epochs | The authors’ limits. All 100 of my predictors reached 2,000 epochs. |
| Random seed | 0, set once for all 100 models | I needed a repeatable starting point. Each model still received different initial weights. |
| Arithmetic | 32-bit storage with TF32 allowed for matrix multiplication on the A6000 | My batched implementation. [Timing and precision details](performance.md) |

Across the original training stages, the Adam optimizer inherited PyTorch’s default decay factors of 0.9 and 0.999, its numerical stabilizer of 0.00000001 and the default of leaving AMSGrad disabled. The [lock file](../uv.lock) fixes the software versions. The [performance guide](performance.md) explains which calculations I batched.

## How the authors obtained 86 examples

Before training the language model, the authors searched for examples their fluorescence predictors scored highly. Their search method, simulated annealing, sometimes accepts a lower-scoring proposal. That becomes less likely as the search progresses.

The authors kept the highest-scoring sequence from each of 100 searches. Several searches returned the same sequence. After removing duplicates, they had 86 examples. I used these released examples so the reproduction would start supervised training with the same answers.

The table summarizes the search recorded in the authors’ `Running_SA.py`, saved parameter file and [Supplementary Table 5](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The paper and released code give different values for one setting.

| Setting | What the authors recorded |
| --- | --- |
| Starting sequence | The 119-letter CreiLOV parent in the PPO configuration. All positions were eligible. |
| Search budget | 100 searches with 50,000 proposals each |
| Distance from the parent | Five changed positions |
| Changes proposed at a time | A Poisson rate of 2, limited to one through four changes. The Methods text gives 1. The saved code and Table 5 give 2. |
| Temperature | A logarithmic schedule from $10^{-1.6}$ to $10^{-3.1}$. As the temperature fell, the search became less likely to accept a decrease in score. |
| Acceptance probability | The smaller of 1 and the exponential of the score change divided by temperature |
| Score | Fifth percentile of the 100 predictions |
| Random seed | 1 for Python and NumPy |

## Supervised fine-tuning

During supervised fine-tuning (SFT), ESM-2 predicted the hidden letters of a sequence whose correct answers were known. With 86 examples and batches of eight, one pass through the data took ten full batches and a final batch of six.

I used [SFT configuration 6](../implementation/configs/sft-650m-v6.yaml). The authors report 1,000 trials with Optuna in [Supplementary Table 6](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The saved configuration tells us which values they used together. It doesn’t establish which individual fields they varied.

### Which examples did the model see?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `dataset` | `1` | Identifier the authors used for this dataset. |
| `dataset_version` | `5` | Identifies the distinct examples from the authors’ search. |
| `model_identifier` | `esm2_t33_650M_UR50D` | The starting ESM-2 model. |
| `batch_size` | `8` | Number of examples the data loader supplies at once. |
| `epochs` | `1` | Complete passes through the training examples. |
| `seed` | `42` | Seed for the random number generator. |
| `random_masking` | `0` | The examples specify which letters to hide. |
| `use_weights` | `1` | The score of each teaching sequence determines how much its errors count. |

### Which weights could change?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `num_unfrozen_layers` | `25` | Number of arrays selected for the first update. |
| `num_layers_unfreeze_each_epoch` | `1` | Number of arrays the schedule adds at the end of an epoch, up to the limit. |
| `max_num_layers_unfreeze_each_epoch` | `82` | Maximum number of named weight arrays the optimizer can include. |
| `training_pos_emb` | `0` | The optimizer has no separate group for position embeddings. |

### How large were the updates?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `learning_rate` | `0.0051114990195524` | Starting learning rate for the first group of weights. |
| `lr_mult` | `0.8897135219977205` | Factor applied to the learning rate for each successive group of weights. |
| `lr_mult_factor` | `1.5704059582871683` | The code stores this factor. There was no second epoch in which to use it. |
| `WD` | `0.003506385543831778` | Adam’s weight decay, which penalizes large weights. |
| `grad_clip_threshold` | `3` | Upper limit on the gradient norm before an update. |
| `reinit_optimizer` | `0` | The optimizer keeps its state. |
| `use_scheduler` | `1` | The learning rate changes during training. |
| `warm_restart` | `1` | The learning rate follows a cosine curve and periodically restarts. |

### Decisions made during the reproduction

The authors’ masked examples were unavailable. I used the natural protein as the reference described in the paper. The [reproduction guide](reproduction.md#the-86-teaching-sequences) explains why that gave six hidden positions per example. The authors weighted each example’s prediction error by $(\mathrm{fitness} - 4.1498)/(4.201938 - 4.1498)$.

The configuration uses “layers” for named arrays of weights and biases. A single transformer layer contains several such arrays. Each selected array had its own learning rate. The cosine schedule restarted after ten updates.

I restricted gradient clipping to arrays the optimizer could change. The SFT run used 32-bit precision. The original loader requested 32 worker processes. My optimized version used none because the teaching examples already fit in memory.

## The authors’ PPO run

Proximal policy optimization (PPO) used the judge’s predictions to update ESM-2. I used [configuration 12](../implementation/configs/ppo-650m-v12.yaml). The authors credit Optuna in [Supplementary Table 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The [18 released configurations](../results/implementation/verification/archived-ppo-configs.csv) all have the same rollout count. There is insufficient information to reconstruct the complete set of trials or how the authors ranked them.

### How much training took place?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `batch_size` | `1` | One copy of the parent per batch. See num_sequences for the rollout count. |
| `num_sequences` | `2` | Initial number of sequences generated per parent. |
| `inc_batch_size` | `1` | One more rollout in the second epoch. |
| `max_batch_size` | `10` | Upper limit on the number of rollouts. The run never reached it. |
| `epochs` | `2` | Two passes through the single parent. |
| `iterations` | `1` | One weight update per batch of rollouts. |
| `num_updates` | `1` | Length of the first learning rate cycle. There were two optimizer updates in total. |
| `seed` | `2549` | Seed for the random number generator. |

### How did the code select changes?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `WT` | Parent sequence in the YAML | One starting sequence, shared by every rollout. |
| `num_mutations` | `15` | Target number of changed letters during training. |
| `high_conf_threshold` | `0.9` | Starting threshold for accepting a proposed replacement immediately. |
| `cum_prob_threshold` | `0.22164310879955906` | Initial cutoff for the combined probability of changing a letter. |

### Whose score contributed to the reward?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `num_reward_models` | `100` | Number of predictors that scored each sequence. |
| `average_type` | `2` | Use the highest predicted score in the group. |
| `rel_to_WT` | `1` | Use the starting protein’s reference score as the denominator. |
| `pairwise_hd_aver_factor` | `1e-06` | Weight given to the average number of differing letters between sequences. |
| `dkl_scale_init` | `1e-08` | Weight on the penalty for drifting from SFT in both epochs. |
| `dkl_scale` | `1e-07` | The later penalty for drifting from SFT would start at epoch index 10. Training ended earlier. |
| `average_type_loss` | `0` | Average the loss over all edits and sequences. |
| `epsilon` | `0.17377598245568548` | How far the probability ratio can depart from 1 before PPO clips it. |

### Which weights and learning rates did the run use?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `num_unfrozen_layers` | `27` | Number of arrays selected for the first update. |
| `num_layers_unfreeze_each_epoch` | `69` | Number of arrays the schedule adds at the end of an epoch, up to the limit. |
| `max_num_layers_unfreeze_each_epoch` | `82` | Maximum number of named weight arrays the optimizer can include. |
| `epoch_threshold_to_unlock_ESM2` | `1` | The code reconsidered which weights to train after every epoch. |
| `training_pos_emb` | `0` | The optimizer has no separate group for position embeddings. |
| `learning_rate` | `0.008656618973037239` | Starting learning rate for the first group of weights. |
| `lr_mult` | `0.8847762860054206` | Factor applied to the learning rate for each successive group of weights. |
| `lr_mult_factor` | `1` | The multiplier stayed the same between epochs. |
| `WD` | `0.009951801658490985` | Adam’s weight decay, which penalizes large weights. |
| `clip_type` | `1` | Limit the size of the gradient. |
| `grad_clip_threshold` | `6.824466143373183` | Upper limit on the gradient norm before an update. |
| `grad_clip_threshold_factor` | `1.2` | Used only for extra passes over the same batch. There were none. |
| `use_scheduler` | `1` | The learning rate changes during training. |
| `warm_restart` | `1` | The learning rate follows a cosine curve and periodically restarts. |

### Which models were loaded and saved?

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `model_identifier` | `esm2_t33_650M_UR50D` | The starting ESM-2 model. |
| `sft_model_path` | Path in the YAML | The authors’ original file location. My runs started from my own saved SFT model. |
| `filepath` | `Aligning_SFT_ESM2s_wpPPO` | Name of the authors’ log directory. |
| `logger_version` | `12` | Identifies the authors’ saved run. It says nothing about its rank. |
| `decay` | `0.8` | Requested decay for the moving average. The library adjusts it for early updates. |
| `reduce_EMA_impact` | `1` | Affects extra updates to the same batch. There were none. |
| `saving_models_threshold` | `1.012` | The archive records this threshold, but the loop saved the model after both epochs. |

### What those settings meant in practice

The first update used two rollouts and selected 27 arrays of weights and biases. The second used three rollouts and selected 82 arrays. The learning rate schedule’s first cycle lasted one update. The second cycle was twice as long. The GPU implementation used mixed 16-bit precision and stored some intermediate values in BF16.

The largest component of the shared reward came from the highest-scoring sequence in each batch. The authors took the fifth percentile of the 100 predictions for each sequence and divided the best result by 4.1498. Other terms reflected differences between sequences and divergence from the starting SFT model.

The probability ratio for each edit compared the likelihood of that letter under the current and starting models. It excluded the probability of choosing the position. The final loss averaged the contributions from the individual edits.

The saved files numbered 0 and 1 correspond to the first and second updates in the [results](ppo-investigation.md). Each update produced the current weights and a running average of the weights. I used the latter for the three-run comparison.

## What I changed in the extension

I wanted to observe repeated updates and give each generated sequence feedback based on its own score. I used one configuration for this experiment. These settings describe the run I completed. I didn’t measure whether other settings would have performed better.

| Choice | What I used and why |
| --- | --- |
| Starting weights | My SFT model and the 27 arrays selected for the first archived PPO update. This kept the starting point common. |
| Training budget | 100 rounds of 1,024 sequences. I wanted to observe repeated updates with many more samples. I didn’t determine an optimal rollout count. |
| Task | Five different positions chosen uniformly without replacement. The replacement had to differ from the original letter. This matched the five-edit count in the evaluation. |
| Sampling temperature | 1, leaving the relative probabilities of eligible letters unchanged |
| Reward | The study’s fifth percentile divided by 4.1498, calculated separately for each sequence |
| Baseline | The SFT average on a separate sample, held constant so every round used the same reference |
| Updates | Two passes over each group in batches of 32, giving 64 updates per round |
| Optimizer | Fused Adam with learning rate 0.00001, probability ratio clipping width 0.2 and gradient norm limit 1. These were fixed for this run. |
| Arithmetic | BF16 for selected calculations and saved intermediate values, with 32-bit master weights |
| Seeds | 2549 for training, 8031 for the baseline and 7028 for evaluation. The separate baseline sample kept it independent of evaluation. |

The [recorded configuration](../extension/configs/recorded.json) identifies the starting model by file hash and lists the selected weights. The [extension analysis](extension.md) explains which changes the results can support.

## How to read the scores

Training reward and predicted log fluorescence summarize the same 100 predictions differently. Training uses a normalized value near the low end of the predictions. Most evaluation tables use the median. The laboratory comparison uses measured values from the authors’ workbook.

| Item | Source and interpretation |
| --- | --- |
| 1,000 draws per model | The authors’ Figure 3 evaluation. I counted repeats when calculating the mean. |
| First 100 draws | The smaller sample size used in Supplementary Table 11. These draws also appear in the 1,000-draw results. |
| Evaluation seed 7028 | The authors’ evaluation code |
| Five edits | The comparison in Figure 3. The sampler can exceed the request, so I also report the actual count. |
| Sampling thresholds | The archived evaluation used 0.90 for individual replacements and 0.25 for the combined probability of a change at one position. Training used a different starting cutoff. |
| Predictor accuracy | Pearson 0.940 and Spearman 0.933 were the published results I compared against. |
| Predicted log fluorescence | Published means of 4.030 for pretrained ESM-2, 4.184 after SFT and 4.199 after PPO |
| Extra summaries | The comparison code counts strict wins against the same draw number from the base model. Ties don’t count as wins. I used 30 shared bins for histograms and the first 30 draws for letter frequencies and entropy in bits. |
| Measurements in cells | The workbook groups results below 0.69 times the parent, from 0.69 through 1.00 and above 1.00. I averaged three measurements per variant and used a two-sided, equal-variance t test for group comparisons. |
| Quantum yield | I averaged the three values in the authors’ workbook. I didn’t fit the raw spectra. |

[Back to the README](../README.md) · [Reproduction](reproduction.md) · [Source records](../results/implementation/verification/manifest.json)
