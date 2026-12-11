# Reproducing the CreiLOV results

I reproduced the computational CreiLOV experiment from [Blalock et al., *Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2). There are two ways to check my work. You can recalculate the results from the files I saved, or you can train new models. The first takes no model weights. The second starts a new experiment and can give different answers.

## Check the numbers in the README

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). The first checks the saved results. The second regenerates the five tables and five figures in the README.

```sh
uv run --locked --python 3.11 python -m evaluation
uv run --locked python -m evaluation --render
```

The [verification code](../evaluation/__main__.py) takes the median of the 100 saved predictions for each test row, compares it with the measured fluorescence and recalculates both correlations. It also checks the three PPO runs, the timing calculations, the training history and the lists of highest-scoring sequences. The smaller files needed for these checks are in [results](../results/).

### Check all 45,061,002 scores

I put the full arrays of scores in a [private GitHub release](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/releases/tag/creilov-scores-v1). The download requires the GitHub CLI and an account with access to the repository.

```sh
gh release download creilov-scores-v1 --pattern creilov-scores-v1.zip
uv run --locked python -m evaluation.verify_search creilov-scores-v1.zip
```

The [archive check](../evaluation/verify_search.py) compares the file’s [SHA-256 checksum](../results/extension/search/SHA256SUMS) with the one I recorded. It reads every score, checks that all values are finite, recalculates each group’s mean and maximum, and checks the rankings and the 1,000 random selections. It uses saved predictions throughout. It never asks a model to score a sequence again.

The archive has 15,020,334 entries per model. A sequence can appear in more than one model’s list. Each model’s `pool.csv` gives the order of its proposals. The arrays follow the order of five-element combinations of those row numbers, sorted from left to right. Each file name gives the first index in that file, starting at zero. The separately scored shortlists allow an absolute difference of 0.00002 for rounding.

## Where the data came from

[Chen et al.](https://doi.org/10.1021/acssynbio.2c00662) published measurements of CreiLOV variants in their supplementary datasets S1 and S2. Blalock and colleagues supplied a processed table of sequences, the corresponding log fluorescence measurements and the row numbers they used for each part of the experiment. I used those row numbers so I could test on the same examples.

| Rows | How far the sequences were from the original protein | What I used them for |
| ---: | --- | --- |
| 6,925 | Zero to four changes | Train each of the 100 predictors |
| 7,202 | Five changes | Choose the best saved weights for each predictor |
| 2,401 | Five changes | Compare the final predictions with measurements |

The training rows contain 6,905 distinct sequences. No sequence appears in two different groups. The [preparation code](../implementation/data/prepare.py) reads the archived files, checks the groups and saves the sequences, row numbers, measurements and edit counts together. The [source record](../results/implementation/verification/manifest.json) identifies the exact archive, model revisions and code I used.

There is a second dataset in this experiment. The authors searched for sequences their predictors scored highly and released 86 distinct examples. I used those 86 examples for supervised fine-tuning (SFT). They are separate from the measurements used to train the predictors.

## Which parts did I reconstruct?

| Part of the experiment | What I used |
| --- | --- |
| Starting language model | The pretrained [650 million parameter ESM-2 model](https://huggingface.co/facebook/esm2_t33_650M_UR50D) |
| Fluorescence judge | I retrained all 100 predictors. The authors’ fitted predictors were unavailable. |
| SFT | I used the authors’ 86 examples and reconstructed which letters to hide during training. The original masked examples and SFT weights were unavailable. |
| PPO | I trained from my SFT model. The three runs in the main comparison used the archived PPO code and different training seeds. |
| Released model | I evaluated [the authors’ final weights](https://huggingface.co/RomeroLab-Duke/creilov-rlxf-esm2-650m) with my judge. |
| Laboratory measurements | I checked the authors’ workbook. I did no new laboratory work. |

The distinction between natural CreiLOV and the fluorescent starting sequence matters for SFT. The paper describes hiding letters that differ from natural CreiLOV. The fluorescent parent already differs at position 43. All 86 teaching sequences retained the parent’s letter there. Comparing every example to the natural sequence therefore hid that position in all 86 examples.

I also restricted SFT gradient clipping to the weights the optimizer could update. Clipping limits the size of a training step. If the calculation includes other weights, their gradients can change that limit. I retained the archived clipping behavior for the three PPO runs. [Training settings and sources](hyperparameters.md)

## Reproduction workflow

The [authors’ release](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) contains the training classes and settings. Preparation verifies the archive, copies the relevant modules into the run directory and records the original and adapted file hashes. The [compatibility code](../implementation/compatibility/) keeps the changes to those copies separate from the archived files.

The following commands show the default path for **one training seed**, 2549. They end after PPO training. They use the serial predictor trainer and the archived PPO implementation. The README’s judge used the batched trainer, and its three PPO runs shared one SFT model. This example alone won’t generate the three-run table.

```sh
uv sync --locked --python 3.11
uv run --locked python -m implementation --help
uv run --locked python -m implementation prepare
uv run --locked python -m implementation reward
uv run --locked python -m implementation holdout
uv run --locked python -m implementation sft --gradient-scope optimizer
uv run --locked python -m implementation ppo
```

The default output directory is `runs/implementation/`. Each independent training run needs a fresh directory. Keep the checkpoints and optimizer files on the training host. Preparation can read an existing release archive with `--archive PATH`.

The [A6000 launcher](../infrastructure/deployment/run-a6000.sh) selects `--fast` throughout, including during preparation. It also runs the evaluations and writes a report. That path includes my optimized PPO implementation. I found that its first update differed from the archived implementation on my machine. [What changed and how I checked it](ppo-investigation.md#why-the-optimized-run-diverged)

The [three-seed comparison](ppo-investigation.md) uses the saved results from training seeds 2549, 2550 and 2551. The authors’ configuration supplies the PPO seed. The command-line option `--member-seed` belongs to the fluorescence predictors.

## Extension workflow

The [extension](extension.md) starts from the SFT weights saved in the study directory. It uses the study’s list of trainable weights and writes its own files under `runs/extension/`. The evaluation commands cover the original sampling rule, a five-edit limit and a comparison using equally sized lists of proposals.

```sh
uv run --locked python -m extension.trainer
uv run --locked python -m evaluation.subsets --archived-overshoot
uv run --locked python -m evaluation.subsets
uv run --locked python -m evaluation.search
```

Both directories live under `runs/` by default. The extension commands accept `--runs PATH` for a different parent directory.

## Evaluation protocols

Each row below represents 1,000 requests for a five-edit sequence. For every sequence I took the median of 100 predictions of log fluorescence. I counted repeated draws in the mean. The first column of scores uses only the first 100 draws, which lets me compare with [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf). The remaining columns use all 1,000. I fixed the evaluation seed at 7028.

| Policy and sampler | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Distinct sequences | Actual edits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained | 4.02837 | 4.02846 | 4.12807 | 999 | 5 |
| Reconstructed SFT | 4.19484 | 4.19470 | 4.21161 | 567 | 5 |
| Archived PPO, seed 2549 | 4.19428 | 4.19441 | 4.21161 | 538 | 5 |
| Archived PPO, seed 2550 | 4.21053 | 4.21053 | 4.21053 | 1 | 5 |
| Archived PPO, seed 2551 | 4.18096 | 4.17849 | 4.21299 | 998 | 5 |
| Authors’ released model | 4.19571 | 4.19565 | 4.21161 | 514 | 5 |
| Optimized two-update PPO | 3.99885 | 3.99885 | 3.99885 | 1 | 8 |
| Extended PPO, study sampler | 2.75224 | 2.75224 | 2.75224 | 1 | 73 |
| Extended PPO, exact-five subset | 4.07713 | 4.07475 | 4.18131 | 1,000 | 5 |

The last column is the number of letters that actually changed. The study sampler can make more changes than requested before it checks the count. The eight-edit and 73-edit rows show what went wrong. I exclude both from comparisons that require exactly five edits.

The last row draws five proposals from one fixed list. The [extension analysis](extension.md) explains why its mean differs from the other 1,000-draw result in the README. The [training reward](../results/extension/training-rounds.csv) also uses a different calculation from the scores in this table.

## What the laboratory data can tell us

I checked [198 measurements](../results/implementation/verification/assay-replicates.csv) across 66 rows of the authors’ workbook. Each row had three measurements. Their comparison included the pretrained and fully trained models. It omitted a group trained only with SFT, so I can’t use those measurements to isolate PPO’s contribution. The [workbook summary](../results/implementation/verification/release-check.json) records the counts.

## Tests

The first command tests individual components. The next two check that the components work with a freshly prepared release. The last command uses an existing 8-million-parameter model on CPU to check that files pass correctly between stages. That small model contributed no results to the paper comparison.

```sh
uv run --locked python -m unittest discover -s tests/unit
uv run --locked python -m implementation prepare --run runs/test
CREILOV_RUN="$PWD/runs/test" uv run --locked python -m unittest discover
uv run --locked python -m tests.integration.smoke runs/test /path/to/8m-fixture
```

[Back to the README](../README.md) · [Code for the study](../implementation/) · [Code for the extension](../extension/) · [Evaluation](../evaluation/) · [GPU scripts](../infrastructure/)
