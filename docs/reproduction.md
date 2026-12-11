# What can you reproduce from this repository?

I repeated the computational CreiLOV experiment in [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2). The authors asked whether a protein language model could learn to generate fluorescent proteins using feedback from a model trained on laboratory measurements.

There are three ways to examine the work. Each gives you a different kind of evidence.

| Question | Where to start | What you need |
| --- | --- | --- |
| Do the reported numbers follow from the saved predictions? | [Check the README](#check-the-numbers-in-the-readme) | The repository and a CPU |
| Do the full score arrays agree with the summaries and rankings? | [Check the score archive](#check-all-45061002-scores) | The public score archive |
| What did the authors release and what did I train myself? | [Trace the data and models](#where-the-data-came-from) | The source files and training records linked below |

## Check the numbers in the README

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). They use the saved results and require no model weights.

```sh
uv run --locked --python 3.11 python -m evaluation
uv run --locked python -m evaluation --render
```

The first command checks the calculations and compares the generated tables with the current README. The second writes those six tables and regenerates the six figures. It can change files in your checkout.

The [verification code](../evaluation/__main__.py) covers several different kinds of results.

- **Predictor accuracy.** It reads the 100 predictions for each of 2,401 test examples, calculates their median and compares it with the experimental measurement.
- **Training variation.** It calculates scores after each of the two updates for all three training seeds. It also checks the sampling comparison against the saved summary.
- **Performance.** It uses the predictor training log and timing boundaries to calculate throughput. It checks the supplied step timings for consistency with their reported precision.
- **Extension.** It checks the completed training rounds, the starting model’s file hash, the evaluation summaries and the saved rankings.

These checks tell you whether the results agree with the files in the repository. They cannot tell you whether retraining will produce identical weights.

### Check all 45,061,002 scores

The [public release](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/releases/tag/creilov-scores-v1) contains three arrays with 15,020,334 scores each. The same sequence can appear in multiple arrays. [Download the ZIP](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/releases/download/creilov-scores-v1/creilov-scores-v1.zip) into the repository root and run the verification command below.

```sh
uv run --locked python -m evaluation.verify_search creilov-scores-v1.zip
```

The [archive check](../evaluation/verify_search.py) reads the ZIP directly. It verifies the [checksum](../results/extension/search/SHA256SUMS), checks every value, recomputes means and maxima, and compares the top ten and the 1,000 random draws for each model with the saved rows. It never runs a model to generate a new prediction.

To interpret an array, start with the row order in that model’s `pool.csv`. The scores follow the five-element combinations of those row numbers sorted from left to right. The first index is zero. Each chunk name gives its starting index. The shortlists were scored separately, so the verifier allows an absolute rounding difference of 0.00002.

## Where the data came from

Two sets of examples served different purposes. The measurements taught the judge to estimate brightness. The teaching sequences showed the language model which letters to predict.

### Laboratory measurements

[Chen et al.](https://doi.org/10.1021/acssynbio.2c00662) released measurements of CreiLOV variants in supplementary datasets S1 and S2. Blalock and colleagues published a processed table containing the sequences, log fluorescence measurements and the row assignments for their experiments. I retained their assignments.

| Rows | How far the sequences were from the original protein | What I used them for |
| ---: | --- | --- |
| 6,925 | Zero to four changes | Train each of the 100 predictors |
| 7,202 | Five changes | Choose the best saved weights for each predictor |
| 2,401 | Five changes | Compare the final predictions with measurements |

The 6,925 training rows contained 6,905 distinct sequences. None appeared in the other two groups. All final test examples differed from the fluorescent parent at five positions. That put them one edit beyond the most distant training examples.

The [preparation code](../implementation/data/prepare.py) reads the archived files and checks those counts. The [source record](../results/implementation/verification/manifest.json) identifies the release, model revisions and changes to the archived modules.

### The 86 teaching sequences

The authors used their predictors to search for promising sequences. They released 86 distinct examples. I reused those examples for supervised fine-tuning (SFT) so that differences in a fresh search wouldn’t affect the comparison.

The paper describes hiding letters that differ from natural CreiLOV. The fluorescent starting protein already differs from the natural protein at position 43. All 86 examples kept the fluorescent parent’s letter there. Each example therefore had five changes relative to the fluorescent parent and six hidden letters relative to the natural protein. The original masked training file was unavailable.

![The study used laboratory measurements for the predictors and selected sequences for supervised fine-tuning.](../results/figures/methodology.png)

## Which results came from which model?

| Part of the experiment | What I used |
| --- | --- |
| Starting language model | The pretrained [650 million parameter ESM-2 model](https://huggingface.co/facebook/esm2_t33_650M_UR50D) |
| Fluorescence judge | I retrained all 100 predictors. The authors’ fitted predictors were unavailable. |
| SFT | I used the authors’ 86 examples and reconstructed which letters to hide during training. The original masked examples and SFT weights were unavailable. |
| PPO | I trained from my SFT model. The three runs in the main comparison used the archived PPO code and different training seeds. |
| Released model | I evaluated [the authors’ final weights](https://huggingface.co/RomeroLab-Duke/creilov-rlxf-esm2-650m) with my judge. |
| Laboratory measurements | I checked the authors’ workbook. I did no new laboratory work. |

I restricted gradient clipping during SFT to weights the optimizer could change. During the three PPO runs I retained the archived clipping behavior. The [settings reference](hyperparameters.md) distinguishes the authors’ values from my choices.

## Evaluation protocols

The table below includes all the results from the study sampling comparison. Each model received 1,000 requests for five edits using evaluation seed 7028. I took the median of 100 predictions per draw and counted repeats. The first score column uses the first 100 draws to match the sample count in [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The remaining columns cover all 1,000.

| Policy and sampler | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Distinct sequences | Actual edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained | 4.02837 | 4.02846 | 4.12807 | 999 | 5 |
| Reconstructed SFT | 4.19484 | 4.19470 | 4.21161 | 567 | 5 |
| Archived PPO, seed 2549 | 4.19428 | 4.19441 | 4.21161 | 538 | 5 |
| Archived PPO, seed 2550 | 4.21053 | 4.21053 | 4.21053 | 1 | 5 |
| Archived PPO, seed 2551 | 4.18096 | 4.17849 | 4.21299 | 998 | 5 |
| Authors’ released model | 4.19571 | 4.19565 | 4.21161 | 514 | 5 |
| Extended PPO, study sampler | 2.75224 | 2.75224 | 2.75224 | 1 | 73 |
| Extended PPO, exact-five subset | 4.07713 | 4.07475 | 4.18131 | 1,000 | 5 |

The last column shows why the extended model needs a separate analysis. The original sampling rule returned a sequence with 73 edits. Only the last row limited that model to five. The [extension guide](extension.md) also reports a comparison using the same number of proposals per model.

### Which outcomes were measured in the laboratory?

I checked the [198 published measurements](../results/implementation/verification/assay-replicates.csv) across 66 rows, with three measurements per row. The [authors’ workbook summary](../results/implementation/verification/release-check.json) includes the following counts for ESM-2.

| Variants brighter than the starting protein | Pretrained model | Fully trained model |
| --- | ---: | ---: |
| Five edits | 0 of 10 | 6 of 10 |
| Ten edits | 0 of 10 | 3 of 10 |

The authors didn’t include a model evaluated immediately after SFT in this comparison. The measurements tell us how the full training procedure compared with pretraining. They leave PPO’s individual contribution unresolved. The extension uses computational predictions only.

## Reproduction workflow

The archived path below starts a new training run. It uses the serial predictor trainer and one PPO seed, 2549. It ends after PPO training. The reported three-seed experiment used a common batched judge and a shared SFT checkpoint. Running this example once won’t regenerate the full comparison.

```sh
uv sync --locked --python 3.11
uv run --locked python -m implementation --help
uv run --locked python -m implementation prepare
uv run --locked python -m implementation reward
uv run --locked python -m implementation holdout
uv run --locked python -m implementation sft --gradient-scope optimizer
uv run --locked python -m implementation ppo
```

The default output is `runs/implementation/`. Use a fresh directory for each training run and keep the checkpoints and optimizer state on the training host. Preparation accepts an existing release archive via `--archive PATH` and records the original and adapted source hashes.

The [A6000 launcher](../infrastructure/deployment/run-a6000.sh) uses the optimized path throughout. It includes evaluation and reporting. The [PPO comparison](ppo-investigation.md) uses saved results from the archived PPO code with training seeds 2549, 2550 and 2551. The PPO configuration controls that seed. The command-line option `--member-seed` belongs to the predictors.

## Extension workflow

The extension reads the SFT weights and the original list of trainable arrays from the study directory. It writes its own results to `runs/extension/`. The three evaluations correspond to the original sampler, the five-edit limit and the equal-sized proposal lists.

```sh
uv run --locked python -m extension.trainer
uv run --locked python -m evaluation.subsets --archived-overshoot
uv run --locked python -m evaluation.subsets
uv run --locked python -m evaluation.search
```

Both directories live under `runs/` by default. The extension commands accept a different parent directory through `--runs PATH`.

## Tests

The first command checks individual components. The following two check the integration with a prepared release. The final command uses an existing small model on CPU to check file handling between stages. Its predictions contribute nothing to the reported scores.

```sh
uv run --locked python -m unittest discover -s tests/unit
uv run --locked python -m implementation prepare --run runs/test
CREILOV_RUN="$PWD/runs/test" uv run --locked python -m unittest discover
uv run --locked python -m tests.integration.smoke runs/test /path/to/8m-fixture
```

[README](../README.md) · [Training settings](hyperparameters.md) · [Performance](performance.md) · [PPO results](ppo-investigation.md) · [Extension](extension.md)
