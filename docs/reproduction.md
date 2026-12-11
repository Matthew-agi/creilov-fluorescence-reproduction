# Reproduction guide

## What the repository implements

The [pinned RLXF release](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) supplies the original training classes, data splits, reference configurations and teaching panel. The [preparation stage](../implementation/data/prepare.py) verifies the archive digest before extraction. It stages the training modules in the run directory and records the original and adapted source hashes. The [compatibility layer](../implementation/compatibility/) isolates changes needed to use the pinned code, including the optional optimized transformations.

| Directory | Responsibility |
| --- | --- |
| [implementation](../implementation/) | Data preparation, reward models, SFT, study PPO and pinned settings |
| [extension](../extension/) | Five-edit policy, trainer and recorded configuration |
| [evaluation](../evaluation/) | Sampling, scoring, comparisons, figure generation and verification |
| [experiments](../experiments/) | Cache diagnosis, seed analysis and throughput measurements |
| [results](../results/) | Recorded data grouped by study, extension and experiment |
| [infrastructure](../infrastructure/) | Training host launch and monitoring scripts |
| [tests](../tests/) | Unit tests, release integration tests and small-model smoke test |

## Verify the saved results

From the repository root, run these commands with [uv](https://docs.astral.sh/uv/). The first command verifies the reported values against saved measurements. The second regenerates the README tables and five figures. Neither needs a model checkpoint.

```sh
uv run --locked --python 3.11 python -m evaluation
uv run --locked python -m evaluation --render
```

For the optional full check, download the [versioned score archive](https://github.com/Matthew-agi/creilov-fluorescence-reproduction/releases/tag/creilov-scores-v1) using an account with access to this private repository. The verifier checks the [SHA-256 digest](../results/extension/search/SHA256SUMS), all 45,061,002 scores, the top ten and all three 1,000-draw samples. It reads the zip directly.

```sh
gh release download creilov-scores-v1 --pattern creilov-scores-v1.zip
uv run --locked python -m evaluation.verify_search creilov-scores-v1.zip
```

Each policy’s score array follows lexicographic five-element combinations of the rows in its `pool.csv`. The chunk filename gives the first zero-based combination index. The shortlist CSVs use independently rescored medians. Minor rounding differences are covered by the 0.00002 absolute tolerance in the original score check.

## Reproduction workflow

The CLI uses `runs/implementation/` for generated artifacts. Keep model weights, optimizer state and caches on the training host. Use a fresh directory for each training lineage. Preparation accepts `--archive PATH` for the pinned archive. The default path stages the archived implementation. The optimized path requires `--fast` at preparation and on each subsequent stage.

```sh
uv sync --locked --python 3.11
uv run --locked python -m implementation --help
uv run --locked python -m implementation prepare
uv run --locked python -m implementation reward
uv run --locked python -m implementation holdout
uv run --locked python -m implementation sft --gradient-scope optimizer
uv run --locked python -m implementation ppo
```

I reconstructed the SFT masks by comparing every teaching sequence with natural CreiLOV, following the paper’s Methods. The authors’ original mask file was unavailable. The SFT run restricted gradient clipping to the parameters selected by the optimizer. The archived PPO runs kept the authors’ full-model clipping behavior.

The pinned study PPO configuration defaults to seed 2549. The recorded three-seed analysis used separate runs with seeds 2549, 2550 and 2551, sharing a reconstructed SFT checkpoint and retrained judge. Its evaluation used the batched comparator with the original sampler’s overshoot behavior. The single default run above covers one training seed. The [seed audit](ppo-investigation.md) uses the recorded draws for all three.

The [GPU launcher](../infrastructure/deployment/run-a6000.sh) runs the optimized pipeline on a dedicated training host. Its replay path yielded a different first update in our environment. Keep those results distinct from the archived PPO seed comparison. The [hyperparameter inventory](hyperparameters.md) documents each setting and its source.

## Extension workflow

The extension reads the SFT checkpoint and PPO optimizer layout from the completed study directory. It writes its own checkpoints to `runs/extension/`. These commands use the default directory layout. Use `--runs PATH` to select a different parent containing `implementation/` and `extension/`.

```sh
uv run --locked python -m extension.trainer
uv run --locked python -m evaluation.subsets --archived-overshoot
uv run --locked python -m evaluation.subsets
uv run --locked python -m evaluation.search
```

## Evaluation protocols

The table reports predicted log fluorescence. Each draw contributes the median score from 100 frozen predictors. The first 100 draws are a prefix of the 1,000-draw evaluation. Each row uses the same evaluation seed, 7028.

| Policy and sampler | Mean, first 100 | Mean, 1,000 | Best of 1,000 | Unique | Actual edits |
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

The study sampler applies all high-confidence proposals before checking the target distance. Only four positions cross its threshold for SFT and the released model, leaving one random choice. The [exact-five evaluation](../results/extension/eval-exact-five/) caps the count for the extension. The [equal-budget comparison](../results/extension/search/) uses 73 proposals per model and samples common combination ranks across models. This broadens the pool for the SFT and released checkpoints. The highest-scoring ten variants under SFT and extended PPO were identical. The predicted T7S control score was 4.22164, above every five-edit candidate in this comparison.

The [training reward history](../results/extension/training-rounds.csv) uses the fifth percentile across predictors divided by 4.1498. That metric differs from the median-based scores above. Fresh-rollout results are recorded for [SFT](../results/extension/before.json), [the released model](../results/extension/eval-study/released-random-sites.json) and [extended PPO](../results/extension/after.json).

## Verification and scope

The split has 6,925 training rows, 7,202 validation rows and 2,401 test rows. The runner checks split membership, masks and the authors’ workbook. The [workbook replay](../results/implementation/verification/assay-replicates.csv) checks 198 measurements across 66 rows. The original experimental comparison had pretrained and aligned arms. The new extension has predicted scores only.

Unit tests run independently. The integration checks use a freshly prepared directory. The optional smoke test takes an existing local 8M fixture and exercises file boundaries on CPU.

```sh
uv run --locked python -m unittest discover -s tests/unit
uv run --locked python -m implementation prepare --run runs/test
CREILOV_RUN="$PWD/runs/test" uv run --locked python -m unittest discover
uv run --locked python -m tests.integration.smoke runs/test /path/to/8m-fixture
```
