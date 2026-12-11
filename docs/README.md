# A guide to the CreiLOV experiments

The [main README](../README.md) presents the research and conclusions. Each guide below addresses one question a reader might ask when evaluating the work.

## 1. [What did the reproduction establish?](reproduction.md)

- Trace the laboratory measurements and teaching examples to their original sources.
- Identify which models the authors released, which I retrained and which parts I reconstructed.
- Check the published comparisons against the saved predictions and the complete score archive.

## 2. [Which training decisions came from the paper?](hyperparameters.md)

- Translate the authors’ configuration files into examples, training batches and weight updates.
- Distinguish settings the authors tested from values they saved for a particular run.
- Identify the changes I made for the longer experiment and which choices remain untested.

## 3. [How much faster was the implementation?](performance.md)

- Compare the rate of completed predictor updates on one GPU.
- Examine the individual language model step times and the precision of those measurements.
- Account for the time spent collecting sequences, updating the model and saving progress.

## 4. [How consistently did reinforcement learning improve the score?](ppo-investigation.md)

- Compare the effects of sampling a trained model again and repeating training from the same starting weights.
- Follow the mean score and the number of repeated outputs through both training updates.
- Assess how much confidence three independent runs warrant.

## 5. [Why did the model rankings change?](extension.md)

- Compare the original procedure with the longer training experiment.
- Separate the reward earned during training from the fluorescence scores used for evaluation.
- Compare the effect of fixing the edit count with the effect of giving every model the same number of proposals.
- Explain how two lists with 1.34% overlap produced identical top ten rankings.
