# Which settings came from the paper?

I used the saved settings for the CreiLOV experiment in [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2). The paper describes the experiments. The [authors’ code and data](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) tell me which values they actually saved for each run. Where those sources differ, I’ve identified what I used.

The authors released a configuration for supervised fine-tuning (SFT) and several for proximal policy optimization (PPO). A configuration records the values for one run. It doesn’t tell me every value the authors tried or why they picked a particular one.

## How much training did each model get?

| Model | What counts as one example? | Examples per batch | Training completed |
| --- | --- | --- | --- |
| Each fluorescence predictor | One sequence paired with a lab measurement | 128 rows | 2,000 passes through 6,925 rows |
| ESM-2 during SFT | One of the authors’ teaching sequences with letters hidden | 8 sequences | One pass through 86 sequences, or 11 updates |
| ESM-2 during archived PPO | One complete sequence generated from the same starting protein | 2 sequences, then 3 | 2 updates |
| ESM-2 during my extension | One complete sequence generated during that round | 1,024 collected per round, 32 per update | 100 rounds, or 6,400 updates |

The 100 and 1,000 draws in the results tables are evaluation samples. They don’t increase the number of training examples. The [reproduction guide](reproduction.md) describes where the examples came from.

## The 100 fluorescence predictors

The authors report a grid search in [Supplementary Tables 2–4](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). I used the settings in their `CreiLOV/reward_models/Training_MLP_Ensemble.py`. I couldn’t establish the full grid, the scores for individual trials or the original random seeds.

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

For the original training stages, Adam inherited PyTorch’s default decay factors of 0.9 and 0.999, a numerical stabilizer of 0.00000001 and AMSGrad disabled. The [environment lock](../uv.lock) records the library versions.

## Where did the 86 teaching sequences come from?

Before SFT, the authors used a search procedure called simulated annealing. They kept the best sequence from each of 100 searches and removed duplicates. That left 86 examples. I reused those examples so that a different search result wouldn’t change the data I used for SFT.

The following are the authors’ settings from `CreiLOV/simulated_annealing/Running_SA.py`, the saved parameter file and [Supplementary Table 5](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The numbers describe how they obtained the examples.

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

The authors report 1,000 Optuna trials in [Supplementary Table 6](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). A trial is a separate training run with a set of proposed settings. The selected SFT run lasted **one epoch**, meaning one pass through the teaching examples. With 86 examples and batches of eight, the last batch had six.

I reconstructed which letters to hide by comparing each example with natural CreiLOV, as described in the paper. I trained ESM-2 to predict the hidden letters. The authors gave a larger weight to errors on examples with higher predicted fluorescence. Their formula for that weight was $(\mathrm{fitness} - 4.1498)/(4.201938 - 4.1498)$.

The [SFT configuration, version 6](../implementation/configs/sft-650m-v6.yaml) uses the word “layers” for named arrays of weights and biases. Several arrays can belong to one transformer layer. The first update selected 25 arrays.

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `WD` | `0.003506385543831778` | Adam’s weight decay, which penalizes large weights. |
| `batch_size` | `8` | Number of examples the data loader supplies at once. |
| `dataset` | `1` | Identifier the authors used for this dataset. |
| `dataset_version` | `5` | Identifies the distinct examples from the authors’ search. |
| `epochs` | `1` | Complete passes through the training examples. |
| `grad_clip_threshold` | `3` | Upper limit on the gradient norm before an update. |
| `learning_rate` | `0.0051114990195524` | Starting learning rate for the first group of weights. |
| `lr_mult` | `0.8897135219977205` | Factor applied to the learning rate for each successive group of weights. |
| `lr_mult_factor` | `1.5704059582871683` | The code stores this factor. There was no second epoch in which to use it. |
| `max_num_layers_unfreeze_each_epoch` | `82` | Maximum number of named weight arrays the optimizer can include. |
| `model_identifier` | `esm2_t33_650M_UR50D` | The starting ESM-2 model. |
| `num_layers_unfreeze_each_epoch` | `1` | Number of arrays the schedule adds at the end of an epoch, up to the limit. |
| `num_unfrozen_layers` | `25` | Number of arrays selected for the first update. |
| `random_masking` | `0` | The examples specify which letters to hide. |
| `reinit_optimizer` | `0` | The optimizer keeps its state. |
| `seed` | `42` | Seed for the random number generator. |
| `training_pos_emb` | `0` | The optimizer has no separate group for position embeddings. |
| `use_scheduler` | `1` | The learning rate changes during training. |
| `use_weights` | `1` | The score of each teaching sequence determines how much its errors count. |
| `warm_restart` | `1` | The learning rate follows a cosine curve and periodically restarts. |

The training code used Adam with a separate learning rate for each selected array. It restarted the cosine schedule every ten updates. I used 32-bit precision for SFT. The original data loader requested 32 worker processes. My optimized version used zero because all 86 examples already fit in memory. I clipped gradients only for arrays the optimizer updated.

## The authors’ PPO run

I used [PPO configuration 12](../implementation/configs/ppo-650m-v12.yaml). The authors attribute their PPO settings to Optuna in [Supplementary Table 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). I found [18 saved configurations](../results/implementation/verification/archived-ppo-configs.csv) with the same rollout budget. I don’t know how many other trials they ran, which values they searched or what score they used to rank them.

Three names in the file are easy to misread. `batch_size` counts starting proteins. `num_sequences` counts how many sequences the model generated for each starting protein. `num_updates` sets the first learning rate cycle. In this run, one parent gave two rollouts in the first epoch and three in the second.

| Name in the file | Saved value | What it means |
| --- | --- | --- |
| `WD` | `0.009951801658490985` | Adam’s weight decay, which penalizes large weights. |
| `WT` | Parent sequence in the YAML | One starting sequence, shared by every rollout. |
| `average_type` | `2` | Use the highest predicted score in the group. |
| `average_type_loss` | `0` | Average the loss over all edits and sequences. |
| `batch_size` | `1` | One copy of the parent per batch. See num_sequences for the rollout count. |
| `clip_type` | `1` | Limit the size of the gradient. |
| `cum_prob_threshold` | `0.22164310879955906` | Initial cutoff for the combined probability of changing a letter. |
| `decay` | `0.8` | Requested decay for the moving average. The library adjusts it for early updates. |
| `dkl_scale` | `1e-07` | The later penalty for drifting from SFT would start at epoch index 10. Training ended earlier. |
| `dkl_scale_init` | `1e-08` | Weight on the penalty for drifting from SFT in both epochs. |
| `epoch_threshold_to_unlock_ESM2` | `1` | The code reconsidered which weights to train after every epoch. |
| `epochs` | `2` | Two passes through the single parent. |
| `epsilon` | `0.17377598245568548` | How far the probability ratio can depart from 1 before PPO clips it. |
| `filepath` | `Aligning_SFT_ESM2s_wpPPO` | Name of the authors’ log directory. |
| `grad_clip_threshold` | `6.824466143373183` | Upper limit on the gradient norm before an update. |
| `grad_clip_threshold_factor` | `1.2` | Used only for extra passes over the same batch. There were none. |
| `high_conf_threshold` | `0.9` | Starting threshold for accepting a proposed replacement immediately. |
| `inc_batch_size` | `1` | One more rollout in the second epoch. |
| `iterations` | `1` | One weight update per batch of rollouts. |
| `learning_rate` | `0.008656618973037239` | Starting learning rate for the first group of weights. |
| `logger_version` | `12` | Identifies the authors’ saved run. It says nothing about its rank. |
| `lr_mult` | `0.8847762860054206` | Factor applied to the learning rate for each successive group of weights. |
| `lr_mult_factor` | `1` | The multiplier stayed the same between epochs. |
| `max_batch_size` | `10` | Upper limit on the number of rollouts. The run never reached it. |
| `max_num_layers_unfreeze_each_epoch` | `82` | Maximum number of named weight arrays the optimizer can include. |
| `model_identifier` | `esm2_t33_650M_UR50D` | The starting ESM-2 model. |
| `num_layers_unfreeze_each_epoch` | `69` | Number of arrays the schedule adds at the end of an epoch, up to the limit. |
| `num_mutations` | `15` | Target number of changed letters during training. |
| `num_reward_models` | `100` | Number of predictors that scored each sequence. |
| `num_sequences` | `2` | Initial number of sequences generated per parent. |
| `num_unfrozen_layers` | `27` | Number of arrays selected for the first update. |
| `num_updates` | `1` | Length of the first learning rate cycle. There were two optimizer updates in total. |
| `pairwise_hd_aver_factor` | `1e-06` | Weight given to the average number of differing letters between sequences. |
| `reduce_EMA_impact` | `1` | Affects extra updates to the same batch. There were none. |
| `rel_to_WT` | `1` | Use the starting protein’s reference score as the denominator. |
| `saving_models_threshold` | `1.012` | The archive records this threshold, but the loop saved the model after both epochs. |
| `seed` | `2549` | Seed for the random number generator. |
| `sft_model_path` | Path in the YAML | The authors’ original file location. My runs started from my own saved SFT model. |
| `training_pos_emb` | `0` | The optimizer has no separate group for position embeddings. |
| `use_scheduler` | `1` | The learning rate changes during training. |
| `warm_restart` | `1` | The learning rate follows a cosine curve and periodically restarts. |

### What happened during the two updates?

The first update selected 27 arrays of weights and biases. The second selected 82 after applying the configured limit. A selected array can still receive no gradient. That distinction mattered in the [autocast investigation](ppo-investigation.md#why-the-optimized-run-diverged).

The authors’ code took the fifth percentile of the predictions for each sequence, chose the highest of those scores and divided it by 4.1498. That was the main term in the reward shared by the batch. The code also included small terms for differences between sequences and for drifting from the SFT model.

For each edited letter, the code compared its probability under the current model with its probability under the frozen SFT model. The probability of choosing the position was absent from that ratio. The code averaged the resulting losses across sequences and edits.

Adam used a cosine schedule with a first cycle of one update and a second cycle twice as long. The CUDA run used automatic 16-bit mixed precision. The archived code stored some intermediate values in BF16. It saved the current weights and an exponential moving average after each update. The files label those updates 0 and 1. The charts call them the first and second updates.

## My five-edit extension

These are **my experiment settings**. I wanted a longer run in which each sequence received credit for its own score. I used a single configuration and did no search for the best values. The [recorded configuration](../extension/configs/recorded.json) includes the starting model’s file hash and the exact list of trainable arrays.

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

## What did I measure after training?

I used the median prediction for the fluorescence comparisons. The normalized fifth percentile belongs to the training reward. The [extension results](extension.md) show both and explain why they answer different questions.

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

[Back to the README](../README.md) · [Reproduction guide](reproduction.md) · [Source hashes](../results/implementation/verification/manifest.json)
