# Reproducing the CreiLOV fluorescence study

## Objective and definition of done

Reproduce the ESM-2 650M CreiLOV experiment in Blalock et al., *Functional alignment of protein language models via reinforcement learning*. The main comparison is the distribution of predicted fluorescence from pretrained ESM-2, SFT-only ESM-2, and SFT followed by PPO. The experimental comparison has only two ESM-2 arms. Keep predictions and experimental measurements in separate tables.

Deliver three independently labeled results: (1) a numerical replay of the published experimental measurements, (2) a computational reproduction from retrained models, and (3) a comparison with the authors’ released aligned checkpoint. Only new laboratory measurements would constitute an independent experimental replication. This is a fluorescence reproduction on CreiLOV, not the paper’s separate avGFP benchmark. There is no mBER trajectory, binding objective, ipTM reward, or need for a structure predictor during training. AlphaFold3 appears in a downstream illustration in Fig. 4c.

**Dependency graph**

```text
fixed CreiLOV DMS records + published row indices
  → 100 frozen fluorescence regressors
  → 100 simulated-annealing trials → 86 distinct teaching examples
pretrained ESM-2 + teaching examples → SFT checkpoint
SFT checkpoint (frozen and trainable copies) + regressors → PPO and EMA checkpoints
pretrained / SFT / aligned → same evaluation sampler → same frozen regressors → Fig. 3
archived plate measurements → WT normalization → independent replay of Fig. 4a,b
```

## 1. Freeze the inputs and create the run directory

| Input | Authoritative location | Use |
|---|---|---|
| Final [article and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13662182/) and [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf) | Figures 1, 3, 4 and supplementary tables 2–7, 11 | Verify methods, sample counts and numerical targets. |
| [Authors’ code and analysis archive](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) | Commit `ccf68ae56917f5794deadd5d91b1074924d43703` | Archive under `paper_analysis/CreiLOV`. Preserve relative source paths. |
| [Chen et al. original measurements](https://doi.org/10.1021/acssynbio.2c00662) | Supporting Information, Data Sets S1 and S2 | Original sequence–fluorescence provenance. For parity use the authors’ curated frame and matching split. |
| [Base checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D) and [aligned checkpoint](https://huggingface.co/RomeroLab-Duke/creilov-rlxf-esm2-650m/tree/146b8b5b739719e1a0e9986eaff88a70c3b8cd67) | Hugging Face | Record the resolved base revision. The aligned checkpoint is an independent reference output. Never initialize a reproduction run from the aligned model. |
| [Publisher’s source data](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM4_ESM.xlsx) | Also compare repository `experimental_data/experiment_data.xlsb` | The publisher’s file contains a binary workbook despite its extension. Copy it to an `.xlsb` name for Calamine. |

On the remote training machine, check out the pinned commit, unpack `paper_analysis.tar.gz` into a data directory, and record checksums before loading source pickles. Load only the pinned author artifacts in an isolated environment. Keep checkpoints, adapter/optimizer state and weight caches remote. Collect configs, code revisions, predictions, scores, logs and figures locally. Use separate directories for reference artifacts and for newly generated artifacts. Do not overwrite the official splits or compiled tables.

**Implementation layout** (names below are proposed entry points to implement, not commands already installed):

| Module | Inputs | Required output |
|---|---|---|
| `prepare.py` | archive, Chen source, reference configs | `variants.parquet`, `splits.parquet`, checksummed manifest |
| `reward.py` | prepared variants and splits | 100 checkpoints on remote, held-out per-member predictions, metrics |
| `anneal.py` | fixed parent, ensemble | one result per trial and a deduplicated SFT panel |
| `sft.py` | base checkpoint, panel, SFT YAML | SFT state, mask audit, trainable-parameter list, loss trace |
| `ppo.py` | SFT state, ensemble, PPO YAML | aligned raw and EMA states, epoch/update trace |
| `evaluate.py` | three model revisions and ensemble | one row per sampled design and checkpoint, ensemble scores and win rates |
| `assay.py` | archived workbook | replicate and variant tables, Fig. 4a,b, control checks |
| `report.py` | saved tables only | figures, results table, deviations and run manifest |

**Verified first command.** The handoff includes a working CPU audit. From this handoff directory, point it at an unpacked checkout. These commands fetch only source and paper artifacts; no model inference is involved.

```sh
git clone https://github.com/RomeroLab/RLXF.git upstream-rlxf
git -C upstream-rlxf checkout --detach ccf68ae56917f5794deadd5d91b1074924d43703
mkdir -p source-data
tar -xzf upstream-rlxf/paper_analysis.tar.gz -C source-data paper_analysis/CreiLOV
uv run --python 3.11 --with pyyaml --with python-calamine python audit_release.py source-data > release-check.json
diff -u reference/verified-release.json release-check.json
```

## 2. Environment and backend

Use Linux with CUDA for training. The upstream implementation uses Python, PyTorch, `pytorch_lightning` (including `CSVLogger` and checkpoint/early-stopping callbacks), `transformers.AutoTokenizer`, `AutoModelForMaskedLM`, `torch_ema.ExponentialMovingAverage`, `torchmetrics` and `torchtext.vocab`. Use NumPy and pandas for the source frames, SciPy for Spearman/Pearson and test statistics, scikit-learn for metrics and the MDS panel, matplotlib and seaborn for plotting. Add PyYAML for config, PyArrow for results and python-calamine for binary Excel. Optuna is needed only to repeat the original hyperparameter search. The reported-hyperparameter reproduction uses its selected settings.

The release does not establish an exact complete environment lock. Use a dedicated environment and archive its resolved lock, Python patch version, PyTorch/CUDA/cuDNN, Transformers, Lightning, GPU type, precision and deterministic settings. A practical compatibility choice is Python 3.11. If torchtext cannot load against the selected torch build, replace only its vocabulary lookup with the exact ordered mapping in section 3 and parity-test every symbol. Label this a compatibility change. Do not silently change optimizer, precision or gradient accumulation to make the run fit.

Use PyTorch autograd for training. Before **GPU inference**, check the actual vLLM entry point for per-mask **MLM-head** logits, vocabulary ordering, state-dict support, batching and client concurrency. A generation logprob or pooled embedding cannot substitute for this output. Use vLLM where supported and matched on fixed masks. For operations lacking that interface, document the run-specific reason and use the authors’ Transformers scorer. In-update policy evaluation must share current trainable weights and gradients. The independent reward ensemble is a set of custom PyTorch MLPs. No need to serve training forwards through an inference server.

## 3. Prepare the fluorescence labels and reproduce the scorer

1. Under `paper_analysis/CreiLOV/ppo/`, locate `CreiLOV_4cluster_df.pkl.gz` and `CreiLOV_EnsMLP_splits_df.pkl`. Open the gzip-compressed frame with pandas. Preserve its row ordering and index semantics as used by the archived `reward_models/Training_MLP_Ensemble.py` **before** applying the positional split. Preserve raw row order. Map source sequence, mutation count and `log_mean` to stable variant IDs. Keep the training label on its supplied log scale. Never substitute WT-normalized plate fluorescence.
2. Verify train counts by distance: 2 parent entries, 2,204 singles, 176 doubles, 978 triples, 3,565 quadruples. The saved index lists contain **6,925 train, 7,202 validation, 2,401 test** rows. The 9,603 five-mutants supply validation and test; the higher mutation counts are excluded. Verify index uniqueness/disjointness, range, mutation-count histogram and exact duplicates across splits. Investigate any discrepancy before fitting. Preserve the two parent entries rather than deduplicating them away.
3. Implement the released `MLP` and `SeqFcnDataset`. The reward alphabet is `ACDEFGHIKLMNPQRSTVWY`, with index 20 as the fallback. A frozen 21-channel identity embedding produces one-hot rows. Flatten the sequence, apply a linear map to width 400, dropout 0.1, ReLU and a linear scalar output. The ESM tokenizer is separate. Unit-test both encoders against the author functions.
4. Train **100 separately initialized** regressors on the same split, MSE, Adam, LR 1e-6, weight decay 0.001 in the archived optimizer, batch 128, up to 2,000 epochs, early stopping on validation loss with patience 400. Retain the best validation-loss checkpoint per member. Record initialization and loader seeds; do not claim exact historical seeds if the author script does not set them. The members can train independently. Preserve complete member-by-variant predictions.
5. For the independent held-out check, take the **median across the 100 predictions per variant**, then correlate with its measured log fluorescence. Reference targets are Pearson **0.940** and Spearman **0.933**. For annealing and PPO rewards, take the **5th percentile** instead. Test both reducers with a synthetic 100-member vector. Never average across sequences by accident.

## 4. Reproduce the SFT teaching set

Start with the authors’ archived `all_designs_from_100_SA_trials.csv` and `unique_designs_from_100_SA_trials.csv` in `CreiLOV/simulated_annealing/simulated_annealing_trials/`. Check 100 trial results and 86 unique teaching sequences. Use this panel first to isolate SFT and PPO from variation introduced by fitting a new ensemble. For the end-to-end reproduction, regenerate it with the retrained ensemble and label its provenance separately.

Port `simulated_annealing.py` and `simulated_annealing_utils.py` with the original CreiLOV parent, fixed distance five, 100 independent trials and 50,000 steps per trial. Temperature uses `np.logspace(-1.6,-3.1,50000)`. Score using the fifth percentile of the frozen ensemble. Preserve the reference proposal, acceptance and saved-best logic. Persist trial seed, starting and saved sequence IDs, Hamming distance and score. Deduplicate the saved sequences at the end. A stochastic rerun need not return the same 86 sequences.

**Source discrepancy:** Methods describes a Poisson parameter of one; supplementary table 5 and the consolidated launcher specify two mutations per proposal, and the launcher passes `mut_rate=2` to the bounded Poisson draw. Use the released executable settings for the rerun, record the discrepancy, and use the archived 86 to reproduce the downstream published-input condition.

## 5. Fit the SFT-only 650M model

Use the adjacent `reference/sft-650m-v6.yaml`, copied from the archive at `sft/logs/SFT_pretrained_ESM2_models/version_6/hparams.yaml`. Archived version 0 is an **8M** run. The PPO run explicitly names the version-6 SFT checkpoint.

- Start from pretrained `facebook/esm2_t33_650M_UR50D`. Use `SFT_ESM2_curated_data_from_SA.py` and `Running_SFT_wESM2_wSA_data.py` as the run references. For each teaching sequence construct the authors’ masked input and original residue labels. The Methods describe mutation positions relative to the natural sequence before C43A. Record the literal reference used by the archived masker and compare a full tokenized example; a position list defined against a different parent is a different task.
- Compute cross-entropy only where the input ID equals the ESM mask ID. Verify that special and padding tokens contribute no loss. Disable random masking. Use the selected pretrained parameters as configured; the paper identifies the LM head, final transformer block and LayerNorm weights/biases of the preceding block. The configuration’s count of 25 refers to trainable parameter entries, not 25 transformer blocks. Save the names actually unlocked and check frozen gradients.
- Seed 42, one epoch, batch 8, Adam, base LR 0.0051114990195524, layer-group multiplier 0.8897135219977205, weight decay 0.003506385543831778, gradient norm clip 3, cosine warm restarts with initial period 10 and multiplier 1. Port the authors’ group creation and scheduler stepping. Save the unmodified base and SFT checkpoint identifiers separately. An improved training loss is not the fluorescence result.

## 6. Reproduce PPO and the sampler

Use `reference/ppo-650m-v12.yaml` from `ppo/logs/Aligning_SFT_ESM2s_wpPPO/version_12/hparams.yaml` together with the archived `PPO_with_psampling_and_model_saving.py` and `Aligning_with_PPO_with_psampling.py`. Resolve the old machine-specific SFT path via the manifest. Initialize the trainable policy and frozen reference from the **same SFT checkpoint**. Keep a separate unmodified pretrained ESM-2 for evaluation. Use the authors’ PPO implementation; a stock TRL PPO or GRPO trainer would change the objective.

- **Generate.** Use only the archived CreiLOV parent. Obtain per-position masked-LM predictions, taking care of the leading special-token offset and canonical amino-acid order. Use the authors’ high-confidence substitution stage, recalculate probabilities on the resulting context, select eligible positions by cumulative non-parent probability, and draw residues from the policy distribution. Continue to the requested Hamming distance. Record selected positions and action probabilities to check the likelihood ratios. Replaying one seed should match a reference call before batching this code.
- **Score.** For each sampled sequence take the ensemble fifth percentile. In the saved `average_type=2, rel_to_WT=1` configuration, the fluorescence term is the **maximum** of those scores across the generated batch divided by **4.1498**, the reference predicted WT value used in code. Log the WT estimate from the retrained scorer as well. Add the authors’ weighted mean pairwise Hamming distance, subtract their weighted KL term, then apply the clipped likelihood-ratio objective and mean reduction. This is a shared batch reward; imposing per-sequence centered advantages or a learned critic would change it. Check the ratio axes and KL orientation against the archived methods on identical tensors.
- **Update.** PPO seed 2549, two epochs, one configured iteration, 15 mutations during training. High-confidence threshold 0.90 and positional cumulative threshold 0.22164310879955906. Clip epsilon 0.17377598245568548, diversity weight 1e-6, initial/subsequent KL weights 1e-8/1e-7, EMA decay 0.8. Adam LR 0.008656618973037239, layer multiplier 0.8847762860054206, weight decay 0.009951801658490985, initial grad clip 6.824466143373183. Retain the scheduler, clip schedule and unfreeze schedule in the archived YAML/code: initially 27 parameter entries, increment 69, cap 82. Log actual names and learning rates each epoch.
- **Count correctly.** Supplementary table 7 says initial batch size 1. The archived YAML has loader batch size 1 **and** `num_sequences=2`, increment 1 per epoch, cap 10. Log parent prompts, distinct generated variants, optimizer updates and EMA updates as separate counters. Do not budget thousands of updates based on a generic PPO implementation.
- **Preserve evidence.** Save raw and EMA checkpoints per epoch, per-member scores, rewards, KL, diversity, clipped loss, ratios and unique-sequence counts. The consolidated launcher reassigns the cumulative threshold to 0.25 before model construction. Keep training and evaluation configs separate. The archived plotting launcher sets evaluation epoch 0 in one block, while other files reference epoch 1. Retain both; identify each figure’s source checkpoint from its artifact/metadata, and mark unresolved figure provenance explicitly. Never choose an epoch because its curve looks closer.

## 7. Evaluate without changing the comparison

For the main ESM-2 component of Fig. 3a, sample **1,000 five-mutants per model** under identical evaluation conditions: base, SFT and aligned. The archived evaluation block uses sampling seed 7028, high-confidence threshold 0.90 and cumulative threshold 0.25. Generate from the same parent; score every sample with the same frozen ensemble. Preserve sample order and repeats when plotting the sampling distribution. Separately report unique count. Log median ensemble prediction per sampled variant for the histogram and keep the fifth-percentile score in a different column. The training target of 15 mutations is not the Fig. 3a evaluation target of five.

Reproduce the paper’s distribution plot, mutation-count-dependent win-rate plot and reported summary statistics. For win rate use the paper’s model-versus-base comparison, preserve the release’s pairing, sampling and tie convention, and record the denominator. A fraction above WT is a different metric. Separate **Supplementary Table 11’s 100 samples** from the 1,000 for Fig. 3a. Its 650M mean predicted log-fluorescence references are **4.030 base, 4.184 SFT and 4.199 aligned**. This makes the incremental PPO difference **0.015** on that summary, versus **0.154** for SFT over base. A reported 100% win rate against base does not quantify the increment from PPO. If sample-level data or the pair convention for a panel cannot be located, publish the reconstructed statistic under its explicit definition, without labeling it an exact numerical match.

Write `generated.parquet` with model/parent/checkpoint IDs, seed, sample index, mutation count and both ensemble reducers; store member scores keyed to sample ID. For each reference quantity report published value, reproduced value, difference, sample count and checkpoint. Distinguish rounding, sampling variation, retrained-scorer variation and implementation mistakes. Supplementary table 11 reports 92 unique samples among the first 100 aligned draws. Use that as a diagnostic; do not resample duplicates away.

**Remaining Figure 3 panels.** For 3a overlay the reference distribution of DMS scores from the reward model by mutation count, using the same scorer and units as the sampled designs. The complete 3a figure also includes the VAE arms. For 3c use the original DMS and model-generated sequences, the paper’s representation and MDS analysis. Record sequence membership, metric and random state; arbitrary rotations or reflections of an MDS plot are equivalent. For 3d use the stated 30 designs for each plotted group, compute per-position amino-acid frequencies and Shannon entropy, and keep identical position numbering across models. For 3e map those frequencies onto the reported CreiLOV structure for visualization only. Label a newly generated structure as a replacement if the authors’ exact model is unavailable. For Fig. 4d compare the published per-position probabilities under the pretrained and aligned models using the same reference and masked context. These panels have different denominators from Table 11 and the experimental variant panel.

## 8. Replay the experimental validation

Start here while model training is unavailable. Read archive `experiment_data.xlsb` sheet `in_vivo_data`, or publisher sheet `in_vivo_data_fig4_SIfig31`. Join by variant identity, model and mutation count, retaining biological replicates and plate-specific controls. Inspect plate legends and plate-specific column layouts before joining. Recompute fluorescence per optical density, blank correction and WT-relative normalization per Methods Eq. 28 and the supplied plate formulas. Check normalized replicate columns and final variant averages against the workbook. For group comparisons the unit is a **variant**, with its three biological replicates nested within it. Follow the paper’s two-tailed test and display sample sizes and individual replicates. Rebuild the published bins of below 0.69× WT, 0.69–1.00× WT and above 1.00× WT. T7S is a distinct comparator.

| Experimental ESM-2 arm | Five-mutant designs above WT | Ten-mutant designs above WT |
|---|---:|---:|
| Pretrained | 0/10 | 0/10 |
| Aligned | 6/10 | 3/10 |

There is **no SFT-only wet-lab arm**. Full Fig. 4a,b also includes 10 pretrained and 10 aligned VAE five-mutants, for 60 tested designs overall. Replaying those published rows does not require retraining the VAE. Reproduce the independent quantum-yield comparison from `in_vitro_for_plotting` and its raw sheet (publisher sheet `in_vitro_data_SIfig34`). Distinguish fluorescence in cells from purified-protein quantum yield. For a fresh physical replication, use the same variant panel, controls, biological-replicate structure, measurement definitions and the paper’s in vivo/in vitro Methods; that is a separate laboratory deliverable. A replay of published readings cannot verify newly generated variants.

## 9. Parity tests and delivery order

1. **CPU first:** verify manifests, split counts, alphabet mapping, masked-token offset, both reward reducers, workbook control rows and the four fractions above. Confirm figure-specific dataset sizes. Do not turn experimental data into training labels for model selection.
2. **Replay the original SFT panel:** use the archived 86 sequences. Unit-test loss on a hand-checked mask and no parameter changes outside the trainable set. Before comparing generation distributions, match fixed-mask log probabilities and the sampled Hamming distances against the archived sampler.
3. **Fit the scorer, then train the policy:** record versions, seeds, hardware and wall time. Keep the best-validation member checkpoints, SFT-only checkpoint and EMA checkpoints distinct. Log every change introduced for compatibility. The full ensemble and annealing can be costly; provide a resource estimate from observed throughput before launching a paid full rerun.
4. **End-to-end repeat:** replace the archived SFT panel with the regenerated panel. Report both lineages. Do not replace a mismatch by silently substituting released final weights.
5. **Deliver:** locked environment, exact config snapshots, data/hash manifest, source-to-figure map, metrics tables for all three model stages, Fig. 3/4 ESM-2 panels, results for controls, and a discrepancies file. Compare with the public final checkpoint using the same scorer and sampler. A CPU replay, a public-checkpoint replay and a fresh retraining are three distinct accomplishments.

## Boundaries of the reproduction

This implements the 650M fluorescence case. The whole paper additionally includes other ESM-2 sizes and five other protein systems, a family-specific VAE, low-data reward learning using evolutionary features and ridge regression, DPO, prior-calibration analyses, mutation extrapolation, additional characterization, and figure-specific structural and diversity analyses. To claim every panel was reproduced, maintain a checklist for each main and supplementary panel and implement those branches separately. In particular, the VAE branch requires the authors’ homolog alignment, VAE pretraining and VAE-specific PPO settings (supplementary tables 8–9); the 650M ESM-2 YAML does not apply. The full paper’s unrelated protein families are outside this fluorescence-only demo. Iterative reward-weighted SFT would be a useful separate study; it is not an arm of the published CreiLOV experiment.

The authors released the final aligned checkpoint. I did not locate the original 100 individual scorer checkpoints or the intermediate SFT checkpoint in the CreiLOV archive listing. A pinned software release, published metrics and final weights make a scientific reproduction feasible; they do not guarantee a bit-for-bit reconstruction of every intermediate run.
