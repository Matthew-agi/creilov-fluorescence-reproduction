# CreiLOV throughput plan for one RTX A6000

The active serial job delivered approximately 180 optimizer updates/s including
validation time. At 55 updates/epoch, that is about 0.306 s/epoch and 17 hours for
100 members reaching 2,000 epochs. Early stopping changes the total. GPU samples
ranged from 2% to 9%, with 376 MiB allocated according to nvidia-smi. Those
samples alone do not identify a throughput-optimal number of processes.

## Reward ensemble

For 119 sites and 21 symbols the first-layer width is 2,499. Its 400 outputs
give 999,600 weights. Including biases and the final layer gives 1,000,401
trainable FP32 parameters/member. Weights, gradient, two Adam moments and best
weights cost 20,008,020 bytes/member. Two splits of one-hot features cost
(6,925 + 7,202) × 2,499 × 4 = 141,213,492 bytes before labels.
The implementation pads one column to width 2,500. The padded parameter count is
1,000,801/member. The five FP32 state copies total 2,001,602,000 bytes for 100
members (1.86 GiB). The train and validation features occupy 141,270,000 bytes
together. These are tensor sizes, not a peak-memory guarantee. On this dedicated
48 GiB machine, start all 100 lanes. No hypothetical per-member budget or global
reserve controls the width. Smaller GPUs are outside this launch configuration.

Ignoring bias and the small output layer, one member-epoch requires about
(4 × 6,925 + 2 × 7,202) × 2,499 × 400 = 42.09 GFLOP. The factor four covers
forward plus weight-gradient GEMM, since frozen input features require no
gradient. Padding the final batches adds some actual kernel work. At peak 38.7
TFLOP/s scalar FP32, the arithmetic alone takes at least 0.109 seconds for a
100-member epoch. Even an ideal fused Adam reads weights, gradients and both
moments and writes weights plus both moments: at least 28 bytes/parameter/update.
Across 55 updates and 100 members this is about 154 GB/epoch, or 0.201 seconds
at 768 GB/s, before GEMM traffic. These are separate ceilings for different
operations. TF32 can improve the GEMM ceiling but cannot eliminate Adam traffic.
Neither ceiling is a wall-clock prediction. The bandwidth budget is a reason
to fuse the optimizer rather than simply adding Python workers.

## Sources for training and execution settings

The [training settings inventory](TRAINING-SETTINGS.md) identifies historical and
recreation settings separately. [SFT v6](reference/sft-650m-v6.yaml) and
[PPO v12](reference/ppo-650m-v12.yaml) give the archived policy values.
The [pinned release](https://github.com/RomeroLab/RLXF/tree/ccf68ae56917f5794deadd5d91b1074924d43703)
contains the reward trainer and saved splits.

| Our setting | Reason for that value |
|---|---|
| Train 100 together; one GPU process; zero reward loader workers | The study supplies 100 independent members. One process owns the stacked tensors. The entire dataset is already on the GPU, so no loader subprocess has data to deliver. Zero SFT workers also avoids starting 32 processes for 86 in-memory rows. |
| Pad 2,499 to 2,500 | TF32 uses FP32 storage. A multiple of four elements gives 16-byte row alignment. One zero is the minimum padding. [NVIDIA GEMM alignment guidance](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#tensor-core-requirements). |
| Three real batches on a side stream before capture | Follows the [PyTorch whole-network capture example](https://docs.pytorch.org/docs/2.15/notes/cuda.html#whole-network-capture). The batches count normally. This is a documented example, not a claim that three is the minimum. |
| Compact at half or fewer remaining | At each rebuild at least half the lanes can be eliminated. Widths at least halve, giving at most six rebuilds from 100 and fewer than 100 surviving member states copied cumulatively. |
| One held-out scoring batch | The 2,401 rows by 100 models by 400 hidden units use 384,160,000 bytes for one FP32 activation. This fits comfortably within the 48 GiB device even allowing several such tensors. No reason to inherit the training batch size of 128. |
| One PPO replay batch per trajectory | A trajectory contains at most 15 accepted normal action slots for the configured 15-edit target, fewer if high-confidence edits fill slots. This keeps each backward recomputation within one trajectory, independent of how many rollouts the update has. The SFT batch width is irrelevant. |
| One masked prediction per currently active design | The next edit depends on previous edits, while designs at the same step are independent. The evaluation loop takes all active designs and bisects only on a real allocator failure. A survey of the parent independently has 119 contexts because the protein has 119 sites. |
| First 100 draws, then remaining 900 | Both published budgets can be reported from one 1,000-draw pass. Processing the 100-draw group first keeps its RNG consumption independent of the larger group. The two summaries share draws. |
| Fixed reward seed 0 | The original seeds are unknown. A fixed seed makes a run reproducible under the same environment. Zero has no claimed quality advantage. |
| Two epochs per displayed row, 10-second refresh, six rows | Two epochs are 110 updates, the closest whole-epoch interval to the requested 100. Ten seconds limits terminal churn; six short rows fit in a small terminal with headers. These settings affect only display. |

SFT eliminates 12 plot-only surveys, or 1,428 singleton forwards. PPO uses the
archived objective and rollout counts. The survey, scorer and evaluation changes
alter batching and floating-point ordering. No claim of exact seeded parity or
measured maximum throughput is implied.
