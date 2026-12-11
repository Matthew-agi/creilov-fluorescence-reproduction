# Reproducing the CreiLOV experiment

This repository covers the computational CreiLOV experiment from [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2). You can check the reported results from the saved predictions or train new models. Those tasks use different files and answer different questions.

## Check the numbers in the README

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). The first checks the recorded results on CPU. The second rebuilds the six generated tables and six figures. Neither downloads model weights.

```sh
uv run --locked --python 3.11 python -m evaluation
uv run --locked python -m evaluation --render
```

The [verifier](../evaluation/__main__.py) recalculates correlations from the saved predictions, checks the three PPO runs, compares training times and verifies the recorded shortlists. It also checks the 100-round training history. The [performance guide](performance.md) distinguishes timing calculations from reported step measurements.

### Check all 45,061,002 scores

The repository includes summary tables and selected rows. The [private release](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/releases/tag/creilov-scores-v1) holds the complete score arrays. Downloading it requires the GitHub CLI and repository access.

```sh
gh release download creilov-scores-v1 --pattern creilov-scores-v1.zip
uv run --locked python -m evaluation.verify_search creilov-scores-v1.zip
```

The [archive verifier](../evaluation/verify_search.py) checks the [file checksum](../results/extension/search/SHA256SUMS), reads every score and recalculates each list’s mean and maximum. It checks the top ten indices and the 1,000 sampled indices against the stored results. This checks the consistency of existing predictions. It doesn’t run the models again.

Each of the three arrays has 15,020,334 entries. The same sequence can appear in more than one array. The row order follows the five-element combinations of each model’s `pool.csv` rows, sorted from left to right. Each chunk name contains its first index, counting from zero. The shortlist scores were calculated separately, so the check allows a rounding difference of 0.00002.

## Where the data came from

[Chen et al.](https://doi.org/10.1021/acssynbio.2c00662) published experimental measurements in supplementary datasets S1 and S2. Blalock and colleagues released the processed sequences, log fluorescence values and the row numbers for each split. I used those assignments.

| Rows | How far the sequences were from the original protein | What I used them for |
| ---: | --- | --- |
| 6,925 | Zero to four changes | Train each of the 100 predictors |
| 7,202 | Five changes | Choose the best saved weights for each predictor |
| 2,401 | Five changes | Compare the final predictions with measurements |

The 6,925 training rows contained 6,905 distinct sequences. No sequence appeared in two different groups. The [preparation code](../implementation/data/prepare.py) checks the split counts and edit distances. The [source record](../results/implementation/verification/manifest.json) identifies the archive, code and model revisions.

The authors also released 86 high-scoring examples from an earlier search. These supplied the answers for supervised fine-tuning (SFT). The lab measurements above supplied the targets for the fluorescence predictors.

## What I reconstructed

| Part of the experiment | What I used |
| --- | --- |
| Starting language model | The pretrained [650 million parameter ESM-2 model](https://huggingface.co/facebook/esm2_t33_650M_UR50D) |
| Fluorescence judge | I retrained all 100 predictors. The authors’ fitted predictors were unavailable. |
| SFT | I used the authors’ 86 examples and reconstructed which letters to hide during training. The original masked examples and SFT weights were unavailable. |
| PPO | I trained from my SFT model. The three runs in the main comparison used the archived PPO code and different training seeds. |
| Released model | I evaluated [the authors’ final weights](https://huggingface.co/RomeroLab-Duke/creilov-rlxf-esm2-650m) with my judge. |
| Laboratory measurements | I checked the authors’ workbook. I did no new laboratory work. |

The paper describes hiding letters that differ from natural CreiLOV. The fluorescent parent already differs from the natural sequence at position 43. All 86 teaching examples kept the parent’s letter there. Comparing them with the natural sequence therefore gave six hidden letters per example, even though each differed from the fluorescent parent at only five positions.

For SFT I limited gradient clipping to the weights the optimizer could update. For the three study PPO runs I retained the archived clipping behavior. The [training reference](hyperparameters.md) distinguishes these choices from the authors’ settings.

## Reproduction workflow

The commands below show the default archived path for **one seed**, 2549. They start a new training run and end after PPO. The README compares three separate runs with seeds 2549, 2550 and 2551 that shared one SFT model and a judge trained with the batched implementation.

```sh
uv sync --locked --python 3.11
uv run --locked python -m implementation --help
uv run --locked python -m implementation prepare
uv run --locked python -m implementation reward
uv run --locked python -m implementation holdout
uv run --locked python -m implementation sft --gradient-scope optimizer
uv run --locked python -m implementation ppo
```

The default output is `runs/implementation/`. Use a fresh directory for each independent training run. Keep model weights and optimizer state on the training host. Preparation verifies the release archive and records hashes of the original modules and the adapted copies. It accepts an existing archive through `--archive PATH`.

The [GPU launcher](../infrastructure/deployment/run-a6000.sh) uses the optimized implementation throughout, including preparation. It also evaluates the saved models and writes a report. This is a different run from the archived three-seed comparison. The PPO seed comes from its configuration file. The `--member-seed` option controls the fluorescence predictors.

## Extension workflow

The [extension](extension.md) reads the saved SFT model and the study’s list of trainable weights. Its outputs go under `runs/extension/`. The evaluation commands correspond to the published sampling rule, the five-edit limit and the comparison of equal-sized proposal lists.

```sh
uv run --locked python -m extension.trainer
uv run --locked python -m evaluation.subsets --archived-overshoot
uv run --locked python -m evaluation.subsets
uv run --locked python -m evaluation.search
```

The commands use `runs/` as the parent of both study and extension directories. The extension accepts a different parent via `--runs PATH`.

## Evaluation protocols

I requested 1,000 five-edit variants per model with evaluation seed 7028. Each score is the median of the 100 predictors. I counted repeats. The first score column uses the first 100 draws to match [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The remaining columns use all 1,000 draws.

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

The last column gives the actual number of letters changed. The 73-edit output shows why I separated the three [sampling comparisons](extension.md). I excluded it from comparisons that required exactly five changes.

## What the laboratory comparison establishes

The [workbook](../results/implementation/verification/assay-replicates.csv) contained 198 measurements across 66 rows. I checked the three measurements per row against the authors’ summaries. The authors compared pretrained and fully trained models. There was no SFT-only group, so the measurements cannot isolate the contribution of PPO.

## Tests

The first command tests individual components. The next two check the prepared data and integration between components. The last uses an existing small model on CPU to check file handling between stages. Its scores do not appear in the research results.

```sh
uv run --locked python -m unittest discover -s tests/unit
uv run --locked python -m implementation prepare --run runs/test
CREILOV_RUN="$PWD/runs/test" uv run --locked python -m unittest discover
uv run --locked python -m tests.integration.smoke runs/test /path/to/8m-fixture
```

[README](../README.md) · [Training settings](hyperparameters.md) · [PPO variability](ppo-investigation.md) · [Extension](extension.md)
