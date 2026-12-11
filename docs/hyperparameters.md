# Training settings and their sources

The same word can describe very different amounts of work in this experiment. A batch of 128 examples trains one fluorescence predictor. A batch of one in the authors’ reinforcement learning code refers to a single starting protein. The language model can generate several complete sequences from that one starting point.

This guide separates settings in [the paper](https://www.nature.com/articles/s41467-026-77557-2), values in the [authors’ code and data](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) and choices I made for the extension. The saved configurations identify particular runs. They don’t show that the authors compared every possible value.

## How much training took place?

| Model | What counts as one example? | Examples per batch | Training completed |
| --- | --- | --- | --- |
| Each fluorescence predictor | One sequence paired with a lab measurement | 128 rows | 2,000 passes through 6,925 rows |
| ESM-2 during SFT | One of the authors’ teaching sequences with letters hidden | 8 sequences | One pass through 86 sequences, or 11 updates |
| ESM-2 during archived PPO | One complete sequence generated from the same starting protein | 2 sequences, then 3 | 2 updates |
| ESM-2 during my extension | One complete sequence generated during that round | 1,024 collected per round, 32 per update | 100 rounds, or 6,400 updates |

The authors also evaluated 100 and 1,000 draws. These are counts of sequences sampled after training. The [reproduction guide](reproduction.md) explains how they enter the reported results.

## Fluorescence prediction

The authors trained 100 neural networks to estimate log fluorescence from a sequence. Each network learned from the same measurements, starting from different random weights. I used the archived data split and the settings in the authors’ `Training_MLP_Ensemble.py`.

[Supplementary Tables 2–4](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) describe a grid search for predictor settings. The complete grid, individual trial scores and original initialization seeds were unavailable.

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

The archived training stages used Adam’s default decay factors of 0.9 and 0.999, a numerical stabilizer of 0.00000001 and AMSGrad disabled. See the [environment lock](../uv.lock) for the exact library versions.

## Selecting examples for supervised training

The authors used simulated annealing to search for sequences with high predicted fluorescence. This search sometimes accepts a lower score, especially early on. The authors kept the highest-scoring sequence from each search. Removing duplicates left 86 examples. I reused those examples so that rerunning the search wouldn’t introduce another source of variation.

The settings below come from the released `Running_SA.py`, its saved parameter file and [Supplementary Table 5](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). They describe the search that produced the teaching examples.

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

The 1,000 Optuna trials in [Supplementary Table 6](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) refer to the authors’ search for training settings. Their selected supervised fine-tuning (SFT) run took one pass through 86 sequences. At eight sequences per batch that gives ten full batches and one final batch of six.

The model had to predict the hidden letters in each example. I reconstructed the masks using the natural sequence described in the Methods section. Errors on examples with higher predicted fluorescence contributed more to the loss. The weight assigned to each example was $(\mathrm{fitness} - 4.1498)/(4.201938 - 4.1498)$.

The [SFT configuration](../implementation/configs/sft-650m-v6.yaml) counts individually named arrays of weights and biases as “layers.” Several of these arrays can belong to a single transformer layer. The optimizer initially selected 25 arrays.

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

The SFT run used 32-bit precision and a separate learning rate for each selected array. The learning rate followed a cosine curve with a restart every ten updates. I limited gradient clipping to the selected arrays. The original data loader requested 32 worker processes. The optimized code used none because the 86 examples already fit in memory.

## The authors’ PPO run

The authors used proximal policy optimization (PPO) to train the model on feedback from the predictors. I used [configuration 12](../implementation/configs/ppo-650m-v12.yaml). [Supplementary Table 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) attributes the settings to Optuna. The [18 archived configurations](../results/implementation/verification/archived-ppo-configs.csv) all have the same rollout budget. They don’t establish how many other trials ran or how the authors ranked them.

Three settings explain why the whole run took two updates.

- `batch_size` counts the starting proteins. There was one.
- `num_sequences` counts the sequences generated from that protein. There were two in the first epoch and three in the second.
- `iterations` counts the times the optimizer used each group. It used each group once. The similarly named `num_updates` determines the first learning rate cycle.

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

### How the saved values affected training

The optimizer selected 27 weight arrays for the first update and 82 for the second. Adam’s first learning rate cycle lasted one update. The next cycle was twice as long. The GPU run used mixed 16-bit precision and stored some intermediate values in BF16.

For each sequence the authors used the fifth percentile across the 100 predictors. The highest of these scores divided by 4.1498 supplied the main part of the shared reward. Two smaller terms accounted for differences between sequences and divergence from the SFT model.

For each edit the code compared the probability of the chosen letter under the current model with its probability under the SFT model. That ratio excluded the probability of selecting the position. The code averaged the losses across edits and sequences.

The program saved both the current weights and an exponential moving average after each update. Files numbered 0 and 1 correspond to updates 1 and 2 in the [training comparison](ppo-investigation.md).

## Extended PPO

I wanted each sequence to receive feedback on its own score. I also wanted to observe training over many rounds. I ran one configuration. These settings document what I tested and leave the question of the best values open.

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

The [run record](../extension/configs/recorded.json) includes the starting checkpoint’s file hash and the names of all selected weights.

## Evaluation

The headline fluorescence tables use the median of the 100 predictions. The training reward uses the normalized fifth percentile. Each summarizes the same predictors differently. [How the evaluations compare](extension.md)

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

[README](../README.md) · [Reproduction guide](reproduction.md) · [Original file hashes](../results/implementation/verification/manifest.json)
