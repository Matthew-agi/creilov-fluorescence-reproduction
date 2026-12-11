# Did reinforcement learning improve predicted fluorescence in CreiLOV?

I reproduced and extended the CreiLOV experiment in [*Functional alignment of protein language models via reinforcement learning*](https://www.nature.com/articles/s41467-026-77557-2) by Blalock et al. (*Nature Communications*, 2026).

What caught my attention was how little reinforcement learning the authors did. The 1,000 sequences I’d been reading about were for evaluation. **For the first training update, the model generated two sequences. For the second, it generated three. That was it.**

There was quite a bit of work leading up to those five sequences. I wanted to know how much of the improvement came from that earlier training. I also wanted to see what would happen if I gave the model considerably more examples to learn from.

I reproduced the accuracy of the authors’ fluorescence predictors. I could also reproduce the improvement they reported for reinforcement learning, but only in one of three runs. When I extended the experiment, the result depended on how I asked the model to generate sequences.

[Reproduction](#what-did-i-reproduce) · [GPU performance](#why-was-training-so-slow) · [PPO results](#did-five-sequences-make-a-difference) · [Extension](#what-happened-when-i-trained-longer) · [Verify the results](#verify-the-results)

## What did I reproduce?

CreiLOV is a fluorescent protein. It absorbs light and gives some of it back at a different wavelength. You can write the version used here as a string of 119 letters. Each letter represents an amino acid. Change five letters and you have a five-edit variant. How bright will it be?

[Chen et al.](https://doi.org/10.1021/acssynbio.2c00662) measured fluorescence for many variants of CreiLOV. Blalock and colleagues used those measurements to train models that could estimate the brightness of a sequence they had never measured. They called the broader approach Reinforcement Learning from eXperimental Feedback (RLXF).

I used the [authors’ code and data](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703) to reproduce the computational part of their experiment. There are two different jobs for the models.

- **Predict the brightness.** I trained 100 small neural networks. Each saw a protein sequence and tried to predict its measured brightness on a logarithmic scale. I call that score log fluorescence and refer to the 100 predictors together as the judge.
- **Propose a sequence.** I started with [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D), a language model with 650 million parameters. Hide a letter in a protein and ESM-2 assigns probabilities to the letters that could fill the blank.

The authors had used their judge to search for promising variants. They released 86 distinct sequences from that search. I used those examples to teach ESM-2 which letters to predict. This was **supervised fine-tuning (SFT)**.

I then let ESM-2 propose its own sequences. The judge scored them and a reinforcement learning algorithm called **proximal policy optimization (PPO)** updated ESM-2. The question was whether PPO added anything to what ESM-2 had already learned from those 86 examples.

### How well could I predict fluorescence?

I used the same three groups of measurements that Blalock et al. released. Each row paired a sequence with its measured fluorescence. I trained on 6,925 rows, used 7,202 for validation to decide which version of each predictor to keep and saved 2,401 for the final test.

Each dot below is a test measurement. The horizontal axis shows what the researchers measured. The vertical axis shows the middle prediction, or median, of my 100 models. A perfect prediction lands on the dashed line.

![Measured and predicted log fluorescence for 2,401 test examples, followed by a histogram of the prediction errors](results/figures/holdout.png)

Pearson correlation measures how closely the predictions follow the measurements along a straight line. Spearman correlation measures how well the predictions rank the variants. Both matched the paper to three decimal places.

<!-- correlations:start -->

| Correlation with measured fluorescence | Published | My predictors |
| --- | ---: | ---: |
| Pearson | 0.940 | 0.93992 |
| Spearman | 0.933 | 0.93269 |

<!-- correlations:end -->

### How well did ESM-2 do?

I asked each version of ESM-2 for 1,000 variants with five edits. To match the sample size in [Supplementary Table 11](https://pmc-oa-opendata.s3.amazonaws.com/PMC13662182.1/41467_2026_77557_MOESM1_ESM.pdf), I used the first 100 draws for this comparison. I counted repeats, took the judge’s median prediction for each draw and averaged the 100 scores. Higher scores mean higher predicted fluorescence.

<!-- reproduction:start -->

| Mean predicted log fluorescence | Published | My evaluation |
| --- | ---: | ---: |
| Pretrained ESM-2 | 4.030 | 4.02837 |
| SFT | 4.184 | 4.19484 |
| PPO | 4.199 | 4.19525 |
| Authors’ released PPO model scored by my judge | — | 4.19571 |

<!-- reproduction:end -->

The PPO row compares the authors’ reported score with the average of my three runs using their archived PPO code. For the last row I downloaded the [model the authors released](https://huggingface.co/RomeroLab-Duke/creilov-rlxf-esm2-650m) and evaluated it with my judge. That let me check how close I could get to their result when I skipped retraining ESM-2.

The final scores look quite close. However, my SFT model already scored **4.19484** before PPO. That changes how I interpret the result.

## Why was training so slow?

After 21 minutes I had trained two of the 100 predictors. All 100 were learning from the same small dataset. Why was I training them one at a time?

The 6,925 training examples and 7,202 validation examples all fit on the GPU. I converted the protein sequences to numbers and stored them on the NVIDIA RTX A6000 along with their measured fluorescence values. That took about 135 MiB of the card’s 48 GiB. I could shuffle the examples and select each new batch without copying the data from the CPU again.

I then grouped the calculations for all 100 predictors into a single set of GPU operations. Each model still started with different weights, saw the examples in a different order and kept its own best result. I used CUDA graphs to record the repeated operations so Python didn’t have to issue each one again for every batch.

**All 100 predictors finished in 24 minutes and 26 seconds.** I compared how many individual model updates each version completed per second. I stopped the original run during its third predictor.

<!-- throughput:start -->

| Workload on one A6000 | One at a time | Batched | Throughput gain |
| --- | ---: | ---: | ---: |
| Predictor updates per second | 175 | 7,506 | **42.8×** |
| ESM-2 inputs per second | 30.34 | 279.54 | **9.21×** |

<!-- throughput:end -->

I measured ESM-2 separately. I gave it the same 1,024 fill-in-the-blank questions each time and varied how many it answered at once. They took 33.75 seconds individually and 3.66 seconds in two groups of 512. Most of the speedup was already there at 32.

![ESM-2 processed 30 inputs per second individually and about 280 per second in batches of 512](results/figures/throughput.png)

[What I timed and how I calculated both speedups](docs/performance.md)

## Why did my optimized PPO run diverge?

I expected to be able to group some of the calculations during PPO as well. I saved what ESM-2 saw at each decision and recalculated the probabilities together before updating the model.

I started both versions from the same SFT model and used the same random seed, the number that determines the sequence of random draws. After training, I asked each for 1,000 five-edit variants. The authors’ code gave me 538 distinct variants. My version gave me **the same sequence 1,000 times. It had eight edits.**

I went back to the first update. My version had moved the weights **22.7 times as far**. In the archived version, only 11 of the 27 groups of weights selected for training had changed.

To update a weight, PyTorch needs to calculate how changing that weight affects the error. This is its gradient. I found that PyTorch’s automatic mixed precision feature, called autocast, had saved lower-precision copies of the weights during an earlier calculation with gradient tracking off.

When the archived code reused those copies, PyTorch couldn’t trace part of the calculation back to the original weights. I disabled the cache in the archived code and all 27 groups changed. The two updates now pointed in almost exactly the same direction.

![The first update changed in size and direction when I turned off the weight cache in the archived code](results/figures/autocast.png)

I verified this on my A6000 with PyTorch 2.6.0. I don’t know whether it happened during the authors’ original run. The control with caching disabled stopped after one update. [How I predicted the size of the discrepancy and tested the explanation](docs/ppo-investigation.md#why-the-optimized-run-diverged)

## Did five sequences make a difference?

I went back to the archived PPO code and trained three times. I kept the SFT model and judge fixed and changed the random seed. A **rollout** here means generating one complete training sequence. The first update used two rollouts and the second used three. Each rollout targeted 15 edits. The paper evaluated the resulting model on a separate task with five edits.

I saved a copy of the model after each update. I then asked each of those six models and the starting SFT model for 1,000 variants apiece. The chart shows how much each model’s mean score changed relative to SFT.

![After the first update all three scores were close to SFT. After the second, one rose, one barely changed and one fell.](results/figures/seeds.png)

The only run that beat SFT returned the same five-edit sequence on every draw. Its gain was about as large as the loss in another run.

<!-- gains:start -->

| Comparison | SFT | PPO | Change |
| --- | ---: | ---: | ---: |
| Paper, 100 draws | 4.184 | 4.199 | +0.015 |
| My three runs, 100 draws per model | 4.19484 | 4.19525 | +0.00042 |
| My three runs, 1,000 draws per model | 4.19470 | 4.19448 | −0.00023 |

<!-- gains:end -->

I calculated the changes before rounding. The sign flips when I include the other 900 draws, but either way the average change is close to zero. The standard deviation across training runs was **0.01602**. That’s about the size of the entire improvement reported in the paper.

Three runs leave a lot of uncertainty. I couldn’t establish a consistent gain from PPO or isolate how much of the variation came from using so few rollouts. [How I separated training variation from sampling variation](docs/ppo-investigation.md)

## What happened when I trained longer?

One detail in the code surprised me. Suppose one rollout scored well and the other scored poorly. The authors used the better score to reward the edits in **both** sequences. How much could the model learn about which sequence was better?

I gave each sequence its own score and trained for 100 rounds of 1,024 rollouts. I also changed how ESM-2 proposed edits. It made five changes in sequence, so it could take each previous change into account. I changed several things together and ran this experiment once.

![Average reward across 100 training rounds, with the starting SFT reward for comparison](results/figures/training.png)

On 1,024 new rollouts per model, the mean reward rose from **0.963303 for SFT to 0.968200 for extended PPO**. The authors’ released model scored **0.963277**. Why are these numbers close to 1 when the earlier scores were close to 4? For training I took a prediction near the low end of the 100 estimates, the fifth percentile, and divided it by the reference score for the original protein.

### Why did I get 73 edits when I asked for five?

The study’s sampling code first asks ESM-2 about each position in the original protein. It makes every change the model assigns more than 90% probability, then checks how many letters changed. If it still needs more edits, it predicts each new letter using the updated sequence.

My SFT model had four changes above the threshold. The extended PPO model had **73**. The sampler applied all 73 together and returned one sequence scoring **2.75224**. I tried drawing just five of those proposals at a time. Across 1,000 draws the average was **4.07475**, below SFT’s **4.19470**.

What if I gave each model the same number of proposals to choose from? I took each model’s top proposal at 73 different positions and scored all 15,020,334 ways to choose five. I also drew 1,000 combinations at random from each model’s list.

<!-- search:start -->

| Model | Mean of all combinations | Mean of 1,000 random draws | Best of 1,000 | Best overall |
| --- | ---: | ---: | ---: | ---: |
| SFT | 4.03388 | 4.03436 | 4.17867 | 4.21298 |
| Released PPO | 4.04979 | 4.05149 | 4.18092 | 4.21221 |
| Extended PPO | 4.07511 | 4.07603 | 4.19339 | 4.21298 |

<!-- search:end -->

In this comparison, extended PPO had the higher average and produced the highest score among the random draws. What I found more interesting was how little the two lists overlapped. SFT and extended PPO shared only **1.34% of their five-edit combinations**. Yet when I scored them all, they had **the same ten highest-scoring sequences in the same order**.

[How the three sampling methods changed the result](docs/extension.md)

## What did the authors measure in the lab?

Blalock et al. measured variants from the pretrained and fully trained models. I checked their [published measurements](results/implementation/verification/assay-bins.csv). Of the ten five-edit variants they tested from each model, six from the fully trained model were brighter than the parent, compared with zero from the pretrained model.

They didn’t include an SFT-only group. The lab results therefore can’t tell us how much PPO added after SFT. All the results from my extension are predictions.

## Verify the results

From a fresh checkout with [uv](https://docs.astral.sh/uv/), this command checks the saved results and compares them with the generated tables. It runs on CPU without downloading model weights.

```sh
uv run --locked --python 3.11 python -m evaluation
```

On a CUDA GPU, this separate test uses a small network and synthetic inputs to show which weights received gradients.

```sh
uv run --locked --python 3.11 python -m experiments.autocast.check
```

[Reproduction guide](docs/reproduction.md) · [Training settings and sources](docs/hyperparameters.md) · [PPO investigation](docs/ppo-investigation.md) · [Extension](docs/extension.md) · [GPU timings](docs/performance.md)
