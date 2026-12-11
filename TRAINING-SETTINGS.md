# CreiLOV 650M training settings and their sources

This records the implemented reproduction, including settings that have no effect in the selected run. An archived setting shows what was configured. It does not prove the authors swept that field individually or that its value was optimal.

**The 1,000-epoch reward-model run was a timing scenario I chose.** The trainer actually allows up to 2,000 epochs per reward model, stops after 400 validation checks without improvement, and keeps the checkpoint with the lowest validation loss. The ensemble’s actual stopping epochs are unknown before training.

## Sources

- [Authors’ release at the pinned commit](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703). Paths below starting with `CreiLOV/` refer to `paper_analysis/CreiLOV/` inside that release’s analysis archive.
- [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13662182/) and [supplementary tables](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). Tables 2–4 cover the reward models, Table 5 annealing, Table 6 SFT, Table 7 PPO and Table 11 evaluation.
- [Local reproduction runner](reproduce.py), [environment lock](uv.lock), [source hashes](verification/manifest.json), [SFT v6](reference/sft-650m-v6.yaml), [PPO v12](reference/ppo-650m-v12.yaml), and [all 18 archived PPO configs](verification/archived-ppo-configs.csv).

## Reward model

The supplement attributes the CreiLOV reward-model hyperparameters to a grid search. The implementation values below come from `CreiLOV/reward_models/Training_MLP_Ensemble.py`, including settings omitted from the paper table. The full grid, individual scores, and historical ensemble initialization seeds have not been established.

| Setting | Value | Source or interpretation |
|---|---|---|
| Training input | Full 119-residue sequence | Author dataset and MLP. |
| Training target | Supplied `log_mean` fluorescence | Archived frame, column 8 zero-based. |
| Training rows | 6,925, distances 0–4 | Saved positional split. Includes 6,905 distinct sequences. |
| Validation rows | 7,202, distance 5 | Same split. Used for stopping and checkpoint selection. |
| Test rows | 2,401, distance 5 | Same split. Used for held-out reporting. |
| Ensemble size | 100 | Author training loop. Independent initializations, same split. |
| Encoding | Frozen 21-channel identity embedding | 20 amino acids and gap/fallback index 20. |
| Network | Flatten 119 × 21 → 400 → 1 | Author MLP. One scalar per variant. |
| Activation | ReLU | Author forward pass. |
| Dropout | 0.1 | Effective author module. It overwrites an earlier assignment of 0.2. |
| Loss | Mean squared error | Author training and validation steps. |
| Optimizer | Adam | Author optimizer, no scheduler configured. |
| Learning rate | 0.000001 | Author trainer. |
| Weight decay | 0.001 | Author optimizer. |
| Batch size | 128 | Author data module used for training and validation. |
| Epoch cap | 2,000 per member | Author trainer and reproduction. |
| Early stopping | 400 validation checks with no improvement | Author callback, minimize validation loss, minimum improvement 0. Check once per epoch. |
| Checkpoint selection | Best validation loss, one per member | Author checkpoint callback. Final epoch and selected checkpoint can differ. |
| Initialization seed | 0 by default | **Our choice.** Seed the run once before training all members. Members do not reset to seed 0 individually. |
| Numerical precision | FP32 | Current reward trainer default. Our M5 timing used FP32. |

Across the reward, SFT and PPO optimizers, the author code inherits Adam’s betas (0.9, 0.999), epsilon 1e-8 and AMSGrad off from PyTorch. These are library defaults, with versions fixed by our lock.

## Simulated annealing and teaching panel

Source for each value below is `CreiLOV/simulated_annealing/Running_SA.py` and its saved `parameters.txt`, unless indicated.

| Setting | Value | Interpretation |
|---|---|---|
| Parent | Archived CreiLOV sequence | Same literal sequence as the PPO YAML. |
| Editable window | Start 0, length 119, fixed-window length 0 | All 119 positions eligible. |
| Search trials | 100 | Independent search trajectories in a single seeded run. |
| Steps per trial | 50,000 | Five million proposals in total. |
| Distance from parent | 5 | Five substitutions per teaching candidate. |
| Proposal mutation rate | Poisson rate 2, bounded to 1–4 for distance 5 | Executable and Table 5. Methods describes rate 1. |
| Starting temperature | 10^−1.6 | Saved value −1.6 is a log10 exponent. |
| Final temperature | 10^−3.1 | Log-spaced schedule. |
| Acceptance | min(1, exp(change in fitness / temperature)) | Archive code. |
| Fitness | 5th percentile across 100 reward models | Author fitness handler. |
| Random seed | 1 | Python and NumPy in author launcher. |
| Panel selection | Best candidate per trial, deduplicate by sequence | Author panel; wrapper applies this to regenerated trials. |
| 86 unique sequences | Observed output of published search | **Not a quota.** A fresh search may return a different number. |
| Default panel for reproduction | Archived 86 | **Our choice** to isolate SFT/PPO from differences in retraining the ensemble and repeating stochastic search. |


## SFT saved run settings

Every value in this table comes directly from [sft-650m-v6.yaml](reference/sft-650m-v6.yaml). The supplement reports 1,000 Optuna TPE trials for SFT, terminating non-finite trials. It does not identify every field as individually searched.

| Saved field | Exact value | Meaning in the selected run |
|---|---|---|
| `WD` | `0.003506385543831778` | Adam weight decay. |
| `batch_size` | `8` | Loader batch size. |
| `dataset` | `1` | Archived dataset selector metadata. |
| `dataset_version` | `5` | Archived selector for unique maximum-fitness SA examples. |
| `epochs` | `1` | Number of epochs. |
| `grad_clip_threshold` | `3` | Maximum gradient norm. |
| `learning_rate` | `0.0051114990195524` | Initial top parameter-group learning rate. |
| `lr_mult` | `0.8897135219977205` | Multiply LR by this factor for successive parameter groups. |
| `lr_mult_factor` | `1.5704059582871683` | Stored by the archived class; no effective LR multiplier change in this one-epoch run. |
| `max_num_layers_unfreeze_each_epoch` | `82` | Cap on named parameter entries included in the optimizer, not transformer blocks. |
| `model_identifier` | `esm2_t33_650M_UR50D` | Base ESM-2 model identifier. |
| `num_layers_unfreeze_each_epoch` | `1` | Scheduled addition to the number of selected parameter entries after each epoch. |
| `num_unfrozen_layers` | `25` | Initial number of selected parameter entries. |
| `random_masking` | `0` | Off. Use the differences from the parent as masks. |
| `reinit_optimizer` | `0` | Off. Do not reconstruct the optimizer at epoch end. |
| `seed` | `42` | Training seed. |
| `training_pos_emb` | `0` | Do not separately add the position embedding to the optimizer. |
| `use_scheduler` | `1` | Enable learning-rate scheduler. |
| `use_weights` | `1` | Weight per-mask cross-entropy by teaching-sequence fitness. |
| `warm_restart` | `1` | Use cosine annealing with warm restarts. |

Additional SFT settings from `CreiLOV/sft/SFT_ESM2_curated_data_from_SA.py` and the launcher:

| Setting | Value and origin |
|---|---|
| Initialization | Author pretrained 650M base. Our pinned base revision is in the source manifest. No initialization from the released aligned model. |
| Mask reference | Literal parent in consolidated author code. Our reconstructed teaching frame uses masks at all differing positions. The serialized masked frame was unavailable; Methods describes the natural sequence before C43A. |
| Loss | Author mean of weighted cross-entropy over masked positions only. Per-sequence weight = (Fitness − 4.1498) / (4.201938 − 4.1498). |
| Optimizer | Adam, one group per selected named parameter. |
| Restart settings | T₀ = 10 optimizer steps, T_mult = 1. Scheduler stepped each batch. |
| Realized batch count | 86 archived examples / batch 8 → 11 updates for one epoch, final batch 6. Expansion at epoch end has no subsequent update. |
| Loading | Author seeded shuffle, 32 loader workers and pinned memory. These are archived runtime choices, not a Mac responsiveness recommendation. |


## PPO saved run settings

Every value in this table comes directly from [ppo-650m-v12.yaml](reference/ppo-650m-v12.yaml). The supplement attributes PPO settings to Optuna on CreiLOV. The PPO trial count, search ranges, ranking objective and individual results are unverified. The 18 released run configs hold the rollout budget fixed.

| Saved field | Exact value | Meaning in the selected run |
|---|---|---|
| `WD` | `0.009951801658490985` | Adam weight decay. |
| `WT` | `MAGLRHTFVVADATLPDCPLVYASEGFYAMTGYGPDEVLGHNARFLQGEGTDPKEVQKIRDAIKKGEACSVRLLNYRKDGTPFWNLLTVTPIKTPDGRVSKFVGVQVDVTSKTEGKALA` | Fixed parent prompt. The loader contains one parent. |
| `average_type` | `2` | Maximum fitness across policy sequences in the current batch. |
| `average_type_loss` | `0` | Mean of the clipped losses across sequence and mutation entries. |
| `batch_size` | `1` | Loader batch size. |
| `clip_type` | `1` | Enable gradient norm clipping. |
| `cum_prob_threshold` | `0.22164310879955906` | Initial cutoff for combined probability of non-parent residues. |
| `decay` | `0.8` | Configured exponential moving average decay. See effective behavior below. |
| `dkl_scale` | `1e-07` | KL coefficient from epoch index 10 onward. Never reached. |
| `dkl_scale_init` | `1e-08` | KL coefficient in both executed epochs. |
| `epoch_threshold_to_unlock_ESM2` | `1` | Apply the optimizer-entry expansion schedule at every epoch end. |
| `epochs` | `2` | Number of epochs. |
| `epsilon` | `0.17377598245568548` | PPO probability-ratio clipping width. |
| `filepath` | `Aligning_SFT_ESM2s_wpPPO` | Author logger name, not a training parameter. |
| `grad_clip_threshold` | `6.824466143373183` | Gradient norm limit for the first update on a batch. |
| `grad_clip_threshold_factor` | `1.2` | Divisor for clipping on later iterations of the same batch. Never used here. |
| `high_conf_threshold` | `0.9` | Initial cutoff on one replacement amino acid. |
| `inc_batch_size` | `1` | Add one policy sequence per epoch. |
| `iterations` | `1` | Updates per collected batch. With one, samples are not reused for additional updates. |
| `learning_rate` | `0.008656618973037239` | Initial top parameter-group learning rate. |
| `logger_version` | `12` | Author run identifier, not trial rank. |
| `lr_mult` | `0.8847762860054206` | Multiply LR by this factor for successive parameter groups. |
| `lr_mult_factor` | `1` | Epoch multiplier on lr_mult. One leaves it unchanged. |
| `max_batch_size` | `10` | Cap on generated sequences per epoch. Not reached. |
| `max_num_layers_unfreeze_each_epoch` | `82` | Cap on named parameter entries included in the optimizer, not transformer blocks. |
| `model_identifier` | `esm2_t33_650M_UR50D` | Base ESM-2 model identifier. |
| `num_layers_unfreeze_each_epoch` | `69` | Scheduled addition to the number of selected parameter entries after each epoch. |
| `num_mutations` | `15` | Initial target distance from parent in training. |
| `num_reward_models` | `100` | Frozen ensemble member count. |
| `num_sequences` | `2` | Initial policy sequences per parent. Increases to three on the second update. |
| `num_unfrozen_layers` | `27` | Initial number of selected parameter entries. |
| `num_updates` | `1` | First cosine restart period, derived by the launcher as max(1, int(epochs / 100 × iterations)). Not the total optimizer steps. |
| `pairwise_hd_aver_factor` | `1e-06` | Weight on mean pairwise Hamming distance for generated designs. |
| `reduce_EMA_impact` | `1` | Skip EMA on extra iterations within a batch. No extra iterations in this run. |
| `rel_to_WT` | `1` | Divide best policy fitness by fixed predicted parent fitness. |
| `saving_models_threshold` | `1.012` | Stored threshold. The archived training loop saves unconditionally each epoch. |
| `seed` | `2549` | Training seed. |
| `sft_model_path` | `../RLXF_SFT_from_pretrained_ESM2_GPU/logs/SFT_pretrained_ESM2_models/version_6/SFT_esm2_t33_650M_UR50D_v6.pt` | Historical path. Our runner loads local sft.pt into both the frozen reference and the trainable policy. |
| `training_pos_emb` | `0` | Do not separately add the position embedding to the optimizer. |
| `use_scheduler` | `1` | Enable learning-rate scheduler. |
| `warm_restart` | `1` | Use cosine annealing with warm restarts. |

Additional PPO settings from `CreiLOV/ppo/PPO_with_psampling_and_model_saving.py` and its launcher:

| Setting | Value and origin |
|---|---|
| Realized update count | One parent batch per epoch × two epochs × one optimizer iteration = two updates. |
| Realized rollout count | Two then three policy designs; the fixed reference also generates two then three. The paper says initial batch size 1. The saved run distinguishes loader size 1 from initial sequence count 2. |
| Optimizer entries | Starts with 27. Adding 69 with a cap of 82 yields 82 for update two. The source excludes the contact head from the candidate parameter list. |
| Position sampler | Survey each of 119 positions. Add high-confidence substitutions, then draw eligible positions proportional to non-parent probability. The cutoff is multiplied by 0.99 until ≥25 positions qualify. |
| High-confidence fallback | If too many substitutions qualify, multiply the threshold by 1.01 up to 0.99. At the maximum the code can increase the mutation target. |
| Letter sampler | Sample among 20 amino acids from current policy probabilities; revisits and parent letters are allowed. |
| Fitness reducer | 5th percentile across frozen scorers per sequence, then maximum across the policy batch. |
| Parent normalization | Fixed denominator 4.1498. No learned critic, GAE, or per-sequence centering. |
| PPO ratio | Sampled residue probability under the current policy divided by its probability under frozen SFT. Position-selection probabilities are not included. |
| Optimizer and schedule | Adam; cosine warm restarts, T₀ = 1 and T_mult = 2. Scheduler advances after each optimizer step. |
| EMA and files | torch-ema with its default update-count adjustment; raw and EMA weights saved at epochs 0 and 1. |
| Precision | The wrapper requests FP16 mixed precision for CUDA PPO and FP32 for SFT and CPU training. The archived PPO code also explicitly uses BF16 for some intermediate arrays. No verified Metal training precision has been selected. |


## Evaluation choices and numerical reference points

| Quantity | Value | Why it is here |
|---|---|---|
| Main sampling budget | 1,000 draws per model | Author Fig. 3 launcher; post-training only. |
| Smaller reporting budget | 100 draws per model | Supplementary Table 11; separate summary. |
| Evaluation parent and distance | Same parent, five substitutions by default | Author Figure 3 comparison. CLI also accepts requested distances 1–20; that range is our interface choice. |
| Evaluation sampling seed | 7028 | Author plotting/evaluation launcher. |
| Evaluation high-confidence threshold | 0.90 | Author evaluation block. |
| Evaluation cumulative threshold | 0.25 | Author evaluation block; PPO training starts at 0.22164310879955906. |
| Predictions per sequence | Median and fifth percentile across 100 members | Median for distribution/holdout comparison, lower percentile retained separately for reward. |
| Reward-model test metrics | Pearson correlation 0.940 and Spearman rank correlation 0.933 | Published rounded references, not training thresholds. |
| Generated-sequence metrics | Mean of per-sequence medians, unique count, realized mutation distance | Evaluation summary. Table 11 mean references are 4.030 pretrained, 4.184 SFT, 4.199 aligned. |
| Win rate | Fraction strictly beating same-index base draws; ties lose | **Our explicit pairing convention.** Exact author pairing unresolved. |
| Per-position analysis | First 30 draws; frequencies and Shannon entropy in bits | Paper panel uses 30; first 30 and bit-based diagnostic are our implementation choices. |
| Histogram | 30 shared bins per budget and distance | Our plotting choice. |
| Comparison arms | Base, SFT and aligned; both EMA epochs and public final checkpoint available | Published arms plus our separate checks for ambiguous epoch provenance. Raw policies are also retained. |
| Cell-assay bins | Below 0.69× parent, 0.69–1.00× inclusive, above 1.00× | Published bins. Tests use variant means over three replicates; wrapper assumes an equal-variance, two-sided t-test for in-vivo groups. |
| Quantum yield | Mean of three workbook replicates | Workbook replay. No new measurements or raw-spectrum fitting. |

## Mac budget and proposed alternatives

| Number or choice | Status and source |
|---|---|
| 1,000 reward-training epochs per member | **My illustrative timing assumption**, half the 2,000 cap. No evidence it is the historical average, a stopping criterion, or required for convergence. |
| 0.0693 s per member-epoch | Median of four [measured M5 Metal epoch times](verification/m5-local-budget.json), after warmup. FP32 synthetic inputs of the correct shape, one optimizer, full train and validation row counts; excludes framework, checkpoint and I/O overhead. |
| ~1.9 h or ~3.9 h ensemble compute | 100 members × 1,000 or 2,000 epochs × 0.0693 s / 3,600. Actual stopping epochs drive the total. |
| Batch 4 for local ESM inference | Our throughput choice from [measured FP16 M5 timings](verification/m5-650m-fp16.json). Independent masked inputs; unrelated to SFT batch 8 or PPO rollout count. |
| 100 annealing chains scored together | Our timing scenario batching existing trials. Not implemented in the archived sequential search. |
| 5–15 attempted masks per five-edit evaluation draw | My budgeting scenario, not a bound or measured mean from trained 650M. The six-to-eighteen-minute estimate used three arms × 1,000 draws × attempts / ~41 draws of masked logits per second. |
| One GPU process, two CPU threads, ~50% daytime GPU duty | One process and 50% duty were responsiveness proposals; the wrapper caps PyTorch intra-op threads at two. That cap does not limit the archived SFT data-loader workers. The duty cycle is not implemented or measured. |
| 6–12 h overnight | My conditional planning allowance, not an end-to-end measurement or a sourced training parameter. Metal SFT/PPO fit and steady-state responsiveness remain unverified. |
| Alternative PPO with random positions and branching | Discussion only. Fixed horizon, optional shared first edit, uniformly sampled unused positions, policy-sampled replacement and a per-endpoint judge reward were proposed. Horizon 5 and T7S were examples. No horizon, branch count, PPO batch size, epoch budget or production learning rate has been selected for that alternative. |
| Around 1,000 rollouts per update | Earlier throughput planning suggestion for a larger experiment. Not the published protocol, not selected for our training and not evidence of the optimal batch. |

