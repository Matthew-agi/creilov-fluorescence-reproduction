# Reproducing and extending reinforcement learning from experimental feedback for protein language models

## 1. Introduction

Can reinforcement learning teach a protein language model to generate many different proteins with a desired property? How much does it improve on supervised training alone?

I reproduced the computational CreiLOV experiment from [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2) (*Nature Communications*, 2026). The authors wanted a model they could sample repeatedly to produce different fluorescent proteins with a good chance of being brighter than the original.

I rebuilt their fluorescence predictors, reproduced the two stages of language model training and compared my results with the model they released. I then extended the reinforcement learning experiment to investigate how training and sampling affected the results.

**I reproduced the accuracy of the fluorescence predictors. The improvement from reinforcement learning was less consistent.** One of three runs matched the authors’ reported gain. That run produced the same sequence on all 1,000 evaluation draws. In the longer experiment, which model performed best depended on how I sampled it.

[Reproduction](#part-i--reproduction) · [Experiments](#part-ii--investigating-the-methodology) · [Discussion](#part-iii--discussion) · [Verify the results](#12-reproducing-this-work)

## 2. Background

CreiLOV is a fluorescent protein. It absorbs light and emits some of it at a different wavelength. The version used in this study has 119 amino acids. We can represent each amino acid with one letter. A sequence with five letters changed is a five-edit variant of the original protein.

The study uses two kinds of models that answer different questions.

- **Which letter belongs here?** [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D) is a protein language model. Hide a letter in a sequence and it assigns probabilities to the possible replacements. Pretraining taught it which letters tend to occur together. That alone tells us little about how brightly a particular protein will fluoresce.
- **How bright might this protein be?** [Chen et al.](https://doi.org/10.1021/acssynbio.2c00662) measured fluorescence for thousands of CreiLOV variants. Blalock and colleagues used those measurements to train 100 small neural networks. Together these predictors serve as a judge that can score a new sequence before anyone measures it.

The authors call their approach Reinforcement Learning from eXperimental Feedback (RLXF). The laboratory measurements train the judge. The judge then supplies feedback to the language model.

![Figure 1. Measurements train the judge. The study uses its predictions to select teaching examples and to score sequences proposed by ESM-2.](results/figures/methodology.png)

# Part I — Reproduction

## 3. Reproducing the study

### Training and testing the judge

I used the [authors’ code and data](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) to reconstruct the original dataset splits. Each row pairs a protein sequence with its measured fluorescence on a logarithmic scale. Higher values indicate brighter proteins.

| Data | Rows | Purpose |
| --- | ---: | --- |
| Training | 6,925 | Teach each predictor the relationship between sequence and fluorescence |
| Validation | 7,202 | Choose which saved version of each predictor to keep |
| Test | 2,401 | Measure how closely the final predictions agree with laboratory measurements |

The training examples differed from the original protein by at most four letters. Every validation and test example differed by five. The authors were asking the predictors to estimate fluorescence one edit beyond the training data.

### Training ESM-2

**Supervised fine-tuning (SFT).** The authors searched for sequences their judge scored highly and released 86 distinct examples. I hid selected letters in each example and trained ESM-2 to predict all the missing letters in one pass. The complete sequence supplied the correct answers.

**Proximal policy optimization (PPO).** ESM-2 now generated its own sequences. Generating one complete sequence is a rollout. The judge scored the results and PPO used that feedback to update the model’s weights. The first update used two rollouts. The second used three. That was the entire PPO run.

The training task targeted 15 edits. The five-edit comparison below was a separate evaluation. The 1,000 sequences drawn during evaluation contributed no training updates.

| Component | What the authors released | What I reproduced | Remaining uncertainty |
| --- | --- | --- | --- |
| Measurements | Processed data and row assignments | The original training, validation and test groups | I relied on the published measurements. |
| Judge | Architecture and training code | 100 independently trained predictors | The original trained predictors were unavailable. |
| SFT | 86 sequences, code and settings | Training examples with hidden letters and a fine-tuned model | I reconstructed the masks from the Methods section. The authors’ masks and SFT weights were unavailable. |
| PPO | Code, settings and [final model](https://huggingface.co/RomeroLab-Duke/creilov-rlxf-esm2-650m) | Three runs from the same SFT model | The authors’ variation across training runs is unknown. |
| Evaluation | Sampling code and published summaries | Predictions from my models and their released model using the same judge | The authors’ individual random draws may differ. |

[Reproduction details](docs/reproduction.md) · [Training settings and sources](docs/hyperparameters.md)

## 4. Computational performance

The original trainer finished two predictors in almost 21 minutes on one NVIDIA RTX A6000. All 100 predictors used the same training and validation data. The encoded sequences and their measured fluorescence values occupied about 135 MiB of the GPU’s 48 GiB of memory.

I kept those arrays on the GPU and grouped the calculations across all 100 networks. Each network retained its own weights, ordering of examples and validation history. **All 100 predictors finished in 24 minutes and 26 seconds.**

<!-- throughput:start -->

| Workload on one A6000 | One at a time | Batched | Throughput gain |
| --- | ---: | ---: | ---: |
| Predictor updates per second | 175 | 7,506 | **42.8×** |

<!-- throughput:end -->

I stopped the serial run during the third predictor. The comparison counts updates per second across the completed predictors. I didn’t measure the time for all 100 to finish serially.

For ESM-2, the optimized implementation reduced repeated work during SFT and grouped calculations for previously recorded decisions during PPO. The table reports the first two training steps of each stage.

<!-- steps:start -->

| Stage | Step | Archived | Optimized | Reported speedup |
| --- | ---: | ---: | ---: | ---: |
| SFT | 1 | 9.77 s | 0.84 s | **11.7×** |
| SFT | 2 | 9.22 s | 0.20 s | **45.4×** |
| PPO | 1 | 79.44 s | 13.93 s | **5.7×** |
| PPO | 2 | 62.22 s | 11.97 s | **5.2×** |

<!-- steps:end -->

These are individual step timings. They don’t establish that both implementations produced identical weight updates. The PPO results below use the authors’ archived training code. [Timing records and scope of the comparison](docs/performance.md)

## 5. Reproduction results

### How well did the judge predict fluorescence?

I took the median prediction from the 100 networks for each test sequence. Pearson correlation measures how closely predictions follow the measured values along a straight line. Spearman correlation measures how well predictions rank the sequences. Both matched the paper to three decimal places.

<!-- correlations:start -->

| Correlation with measured fluorescence | Published | My predictors |
| --- | ---: | ---: |
| Pearson | 0.940 | 0.93992 |
| Spearman | 0.933 | 0.93269 |

<!-- correlations:end -->

![Figure 2. Each dot compares the predicted and measured log fluorescence of one test example. The histogram shows the prediction errors.](results/figures/holdout.png)

### How well did the language model perform?

I asked each model for 1,000 five-edit variants. To compare with [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf), I averaged the judge’s scores for the first 100 draws, counting repeated sequences. The PPO row averages my three training runs. For the last row I evaluated the authors’ released model with my judge.

<!-- reproduction:start -->

| Mean predicted log fluorescence | Published | My evaluation |
| --- | ---: | ---: |
| Pretrained ESM-2 | 4.030 | 4.02837 |
| SFT | 4.184 | 4.19484 |
| PPO | 4.199 | 4.19525 |
| Authors’ released PPO model scored by my judge | — | 4.19571 |

<!-- reproduction:end -->

The final scores were close. But my SFT model had already reached **4.19484** before PPO began. The authors reported an improvement of **0.015** after SFT. How consistently could I reproduce that improvement?

# Part II — Investigating the methodology

## 6. What is the reinforcement learning model optimizing?

**Their archived PPO implementation primarily rewards the highest-scoring sequence in a batch through a shared reward. Their research claims concern the quality and diversity of the resulting distribution.**

These objectives are related, but they are mathematically different. A model that generates one exceptional sequence repeatedly could satisfy the former while failing the latter.

I wanted to distinguish three effects.

1. **Training variation.** With five rollouts in the entire run, how much would the outcome change if I repeated training with a different random seed?
2. **Reward assignment.** If one sequence scores well and another scores poorly, the archived code gives the edits in both sequences the same reward. What happens when each sequence receives credit for its own result?
3. **Sampling.** How much of the diversity we observe comes from the model, and how much comes from the rule that turns its probabilities into sequences?

During SFT, ESM-2 predicts several hidden letters together. During evaluation, the study sampler first considers each position separately in the unchanged starting sequence. It applies all sufficiently confident replacements together. If it needs more changes, it predicts the next letter using the sequence as edited so far.

That distinction matters. Once the first group of replacements meets or exceeds the requested count, the sampler never makes a random choice. The following example uses the same trained model in both evaluations.

![Figure 3. The same model produced one distinct output with the study sampler and 1,000 with a randomized five-edit limit.](results/figures/diversity.png)

## 7. Experiment 1 — How consistently did PPO improve on SFT?

I repeated the archived PPO training three times. I changed the training seed, which controls the random draws, and kept the SFT weights, judge and evaluation seed fixed. After each update I evaluated the moving average of the model weights on 1,000 draws.

| Training seed | Final change from SFT | Distinct sequences in 1,000 draws |
| --- | ---: | ---: |
| 2549 | −0.00029 | 538 |
| 2550 | +0.01583 | 1 |
| 2551 | −0.01622 | 998 |

![Figure 4. All three runs stayed close to SFT after the first update. After the second, one improved, one barely changed and one declined.](results/figures/seeds.png)

The highest-scoring run produced one distinct sequence. Another run lost about as much as the first gained.

<!-- gains:start -->

| Comparison | SFT | PPO | Change |
| --- | ---: | ---: | ---: |
| Paper, 100 draws | 4.184 | 4.199 | +0.015 |
| My three runs, 100 draws per model | 4.19484 | 4.19525 | +0.00042 |
| My three runs, 1,000 draws per model | 4.19470 | 4.19448 | −0.00023 |

<!-- gains:end -->

The changes use unrounded scores. The standard deviation across the three runs was **0.01602**, roughly the size of the published improvement.

Could I have seen a similar difference just by asking the same model for another sample? I drew two groups of 100 scores from my SFT results and compared their means 200,000 times. The central 95% of differences fell within about ±0.004. Training varied considerably more. Three runs still leave substantial uncertainty about the average effect of PPO. [Statistical analysis](docs/ppo-investigation.md)

## 8. Experiment 2 — What changed with more training and individual rewards?

I started again from the same SFT model. I wanted each sequence’s score to influence the feedback for that sequence. I also wanted the model to practice the five-edit task used in evaluation.

| Training choice | Archived PPO | Extended PPO |
| --- | --- | --- |
| Experience | Two rollouts, then three | 1,024 rollouts per round for 100 rounds |
| Feedback | One reward shared across the batch | Each sequence’s reward relative to a fixed SFT average |
| Model used for comparison | Starting SFT model | Model that generated that round’s sequences |
| Edits | Target of 15, with initial changes made together | Five distinct random positions, with each prediction seeing the earlier changes |

I collected 102,400 sequences and made 6,400 weight updates over 41.25 minutes. I ran this experiment once. The comparison measures the combined effect of these changes.

Training used a different score from the earlier tables. I took the fifth percentile of the 100 predictions, a value near the low end, and divided it by the starting protein’s reference score. The resulting reward is close to 1. It measures a ratio of log scores, so it cannot be interpreted as a percentage increase in physical brightness.

![Figure 5. Mean training reward by round, with a five-round moving average and the initial SFT baseline.](results/figures/training.png)

| Model | Mean reward on 1,024 fresh rollouts |
| --- | ---: |
| SFT | 0.963303 |
| Authors’ released PPO | 0.963277 |
| Extended PPO | **0.968200** |

The extended model earned a higher reward on new sequences. Would it also perform better under the paper’s evaluation procedure?

## 9. Experiment 3 — How much did the sampling rule affect the result?

### The study sampler

I requested five changes. With SFT and the authors’ released model, four proposals exceeded the sampler’s 90% confidence threshold. That left room for a random choice. With extended PPO, **73 proposals** exceeded the threshold. The sampler applied all of them before checking the count. It returned one 73-edit sequence scoring **2.75224** on every draw.

### Limiting the output to five changes

When the initial list exceeded five changes, I drew five from it at random. All three models now produced five-edit sequences. The released model and SFT both outscored extended PPO.

| Model | Mean of 1,000 draws | Best draw | Distinct sequences |
| --- | ---: | ---: | ---: |
| SFT | 4.19470 | **4.21161** | 567 |
| Released PPO | **4.19565** | **4.21161** | 514 |
| Extended PPO | 4.07475 | 4.18131 | 1,000 |

The models still had very different numbers of proposals to choose from. The random subset rule itself introduced diversity.

### Giving every model the same number of proposals

I took each model’s highest-ranked proposals at 73 distinct positions. Each list contained 15,020,334 possible five-edit combinations. I compared 1,000 randomly chosen combinations per list and then scored every combination.

<!-- search:start -->

| Model | Mean of all combinations | Mean of 1,000 random draws | Best of 1,000 | Best overall |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03388 | 4.03436 | 4.17867 | 4.21298 |
| Released PPO | 4.04979 | 4.05149 | 4.18092 | 4.21221 |
| Extended PPO | 4.07511 | 4.07603 | 4.19339 | 4.21298 |

<!-- search:end -->

Extended PPO had the highest average and the highest score among the random draws. SFT and extended PPO tied when I considered every combination.

### How much did the two models agree?

The SFT and extended PPO lists shared 32 of 73 proposals. Only 201,376 five-edit combinations appeared in both lists, or **1.34%** of each. Yet their ten highest-scoring sequences were identical and appeared in exactly the same order.

![Figure 6. The lists shared 1.34% of their five-edit combinations and agreed at every rank in the top ten.](results/figures/overlap.png)

[Sampling comparisons and recorded results](docs/extension.md)

# Part III — Discussion

## 10. What did we learn?

- **Reproduction.** I matched the reported predictor correlations and came close to the authors’ final predicted fluorescence score. My model started PPO from a higher SFT score.
- **Consistency.** One of three runs reproduced the reported gain. Its 1,000 draws all returned the same sequence. The other two runs showed little change or a decline.
- **Extension.** Longer training with individual rewards increased average reward. Extended PPO also performed better when all models had equally sized proposal lists. It scored below SFT when I simply capped each output at five changes.
- **Diversity.** Repeated output can result from the sampler exhausting its edit budget before making a random choice. Counting unique outputs alone cannot establish that the model learned only one sequence.

## 11. Limitations

The authors’ trained judge, original masked examples and intermediate SFT weights were unavailable. My three reproduction runs share one SFT model. The extension has one training seed and changes several aspects of training at once.

The judge also supplied the feedback used in training. A higher predicted score does not establish that a protein is brighter in the lab. The authors’ [laboratory comparison](results/implementation/verification/assay-bins.csv) included pretrained and fully trained models, with no SFT-only group. I checked their published measurements and made no new laboratory measurements.

## 12. Reproducing this work

From a fresh checkout with [uv](https://docs.astral.sh/uv/), install the locked dependencies and verify the saved results on CPU. These commands require no model weights.

```sh
uv sync --locked --python 3.11
uv run --locked python -m evaluation
```

| Question | Documentation | Files |
| --- | --- | --- |
| How do I check the results or repeat the study? | [Reproduction guide](docs/reproduction.md) | [Implementation](implementation/) · [Tests](tests/) |
| Which settings came from the authors? | [Training settings](docs/hyperparameters.md) | [Archived configurations](implementation/configs/) |
| How were the speedups measured? | [Performance](docs/performance.md) | [Timing records](results/experiments/throughput/) |
| How much did training vary? | [Three-run comparison](docs/ppo-investigation.md) | [Saved predictions](results/experiments/seed-variance/) |
| What changed in the extension? | [Training and sampling](docs/extension.md) | [Extension](extension/) · [Evaluation](evaluation/) |
| Where are the results? | [Verify the full archive](docs/reproduction.md#check-all-45061002-scores) | [Results](results/) · [Score archive](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/releases/tag/creilov-scores-v1) |
