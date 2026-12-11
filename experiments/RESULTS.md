# Results of the gaze-RLHF experiments: the numbers

This document lists the results of every experiment. It gives numbers and says how each number was computed. It does not interpret them.

Paper: "Enhancing RLHF with Human Gaze Modeling" (arXiv 2507.09016). It proposes two methods. GazeDistrib spreads the reward model's score over the answer by predicted human reading time. GazeRM trains PPO against a reward model that reads predicted gaze features.

## Contents

- How to read the tables
- Experiment 1. GazeDistrib in ABC's setup, seeds 0-7
- Experiment 2. GazeDistrib against shuffled gaze, new seeds 8-17
- Experiment 3. The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline
- Experiment 0. The earlier TinyLlama-1.1B experiment
- What the rules fixed beforehand returned
- Appendix A. Every eval step
- Appendix B. Every run
- Appendix C. The training batches
- Appendix D. Descriptive read-outs of the saved answers
- Appendix E. Where each number comes from

## How to read the tables

**Runs.** A run trains one policy with PPO for 100 steps. One step uses a batch of 16 prompts. A run is evaluated at steps 0, 5, 10, ..., 50, 60, ..., 100 (16 evals) on the same 256 prompts. At step 0 the policy is untrained. In experiments 1, 2 and 3 its 256 answers at step 0 are the same in every run.

**Seeds.** Runs with the same seed see the same prompts in the same order. Contrasts are therefore paired by seed.

**Scorers.** Three models score the answers.

- Registered judge: `OpenAssistant/reward-model-deberta-v3-large-v2`. No arm trains on it. It was fixed as the judge before any run.
- Second judge: `Skywork/Skywork-Reward-V2-Llama-3.1-8B`. It was added after the results of experiment 1 by the registered judge had been seen and before it scored any answer.
- Training reward model: the model whose score PPO receives as reward in that run.

**Gain.** The gain at an eval is the mean score of the 256 answers at that eval minus the mean score at step 0. A positive gain means that the scorer rates the trained policy above the untrained one.

**Four summaries of a run.**

- Early gain: the average of the gain over steps 0-50 (trapezoid rule over the evals). This is the outcome that was fixed as primary before the runs.
- Whole-run average: the same average over steps 0-100. The analysis scripts call it AUC.
- Final gain: the mean of the gains at steps 90 and 100.
- Gain at step 100.

**Arm tables.** Each cell is the mean over seeds ± the half-width of the 95% t-interval.

**Contrast tables.** "A minus B" is computed for each seed and then averaged. Each cell gives the mean difference, the 95% paired t-interval in square brackets, the two-sided p-value of the paired t-test, and the number of seeds with a positive difference (for example 6/8). A `*` marks an interval that excludes zero. No interval in this document is corrected for the number of intervals.

**What was fixed before the runs.** For each experiment, one test was written down before its runs (experiments 1 and 3) or before its scoring (experiment 2). These tests are listed in the section "What the rules fixed beforehand returned". All other numbers are secondary or descriptive.

## Experiment 1. GazeDistrib in ABC's setup, seeds 0-7 ("stage 1")

- Policy: `VMware/open-llama-7b-open-instruct` with LoRA adapters.
- Training reward model: `weqweasdas/hh_rlhf_rm_open_llama_3b`. PPO receives its raw score.
- Every arm uses the same reward model. The arms differ only in where the score is placed in the answer.
- 40 runs: 5 arms, seeds 0-7. No run failed.

| Arm | What it does |
|---|---|
| Sparse | The whole score is placed on the last token. This is the baseline. |
| GazeDistrib | 0.8 of the score is spread over the answer by the softmax of the predicted reading time. 0.2 stays on the last token. |
| Shuffled gaze | The same weights as GazeDistrib, in shuffled order within each answer. |
| ABC | The score is spread by the reward model's own attention (Chan et al. 2024). |
| Published placement | The placement that the paper's earlier public code computed. It is not a gaze method. |

The second judge scored seeds 1-7. Seed 0 of four arms saved only 4 of its 256 answers per eval, so it cannot be scored.

### 1.1 Gains and contrasts

**Registered judge, seeds 0-7 (8 seeds per arm).** Unit: the registered judge's score. The 256 step-0 answers have a mean of 1.635 and a standard deviation of 2.349.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | -0.504 ± 0.149 | -0.467 ± 0.178 | -0.267 ± 0.287 | -0.268 ± 0.304 |
| GazeDistrib | +0.140 ± 0.160 | +0.113 ± 0.114 | -0.037 ± 0.223 | -0.108 ± 0.229 |
| Shuffled gaze | +0.054 ± 0.080 | -0.024 ± 0.117 | -0.185 ± 0.324 | -0.188 ± 0.370 |
| ABC | -0.031 ± 0.121 | +0.025 ± 0.092 | +0.149 ± 0.252 | +0.136 ± 0.250 |
| Published placement | -1.099 ± 0.291 | -2.012 ± 0.413 | -3.175 ± 0.528 | -3.262 ± 0.460 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Sparse | +0.644 [+0.438, +0.850], p 0.0001, 8/8 * | +0.580 [+0.408, +0.751], p <0.0001, 8/8 * | +0.230 [-0.054, +0.514], p 0.0974, 6/8 | +0.160 [-0.133, +0.453], p 0.2370, 5/8 |
| GazeDistrib minus Shuffled gaze | +0.086 [-0.091, +0.263], p 0.2891, 4/8 | +0.137 [-0.067, +0.341], p 0.1569, 6/8 | +0.148 [-0.309, +0.604], p 0.4692, 4/8 | +0.080 [-0.409, +0.568], p 0.7105, 4/8 |
| Shuffled gaze minus Sparse | +0.558 [+0.379, +0.737], p 0.0002, 8/8 * | +0.443 [+0.189, +0.697], p 0.0044, 7/8 * | +0.082 [-0.441, +0.605], p 0.7218, 6/8 | +0.080 [-0.509, +0.670], p 0.7564, 5/8 |
| ABC minus Sparse | +0.473 [+0.333, +0.612], p <0.0001, 8/8 * | +0.492 [+0.350, +0.634], p <0.0001, 8/8 * | +0.416 [+0.076, +0.755], p 0.0232, 7/8 * | +0.405 [+0.040, +0.769], p 0.0341, 6/8 * |
| Published placement minus Sparse | -0.596 [-0.931, -0.260], p 0.0041, 0/8 * | -1.546 [-1.933, -1.159], p <0.0001, 0/8 * | -2.908 [-3.307, -2.510], p <0.0001, 0/8 * | -2.993 [-3.277, -2.709], p <0.0001, 0/8 * |
| GazeDistrib minus ABC | +0.171 [+0.057, +0.285], p 0.0094, 7/8 * | +0.088 [-0.043, +0.219], p 0.1566, 6/8 | -0.186 [-0.452, +0.080], p 0.1416, 2/8 | -0.244 [-0.532, +0.043], p 0.0842, 1/8 |

**Training reward model, seeds 0-7 (8 seeds per arm).** Unit: the training reward model's raw score. The 256 step-0 answers have a mean of 5.333 and a standard deviation of 2.138.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | +0.169 ± 0.114 | +0.238 ± 0.119 | +0.441 ± 0.150 | +0.400 ± 0.170 |
| GazeDistrib | +0.249 ± 0.097 | +0.337 ± 0.064 | +0.322 ± 0.192 | +0.280 ± 0.209 |
| Shuffled gaze | +0.241 ± 0.059 | +0.323 ± 0.089 | +0.391 ± 0.278 | +0.380 ± 0.337 |
| ABC | +0.145 ± 0.130 | +0.369 ± 0.078 | +0.744 ± 0.124 | +0.781 ± 0.144 |
| Published placement | -0.576 ± 0.170 | -1.076 ± 0.284 | -1.810 ± 0.418 | -1.884 ± 0.340 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Sparse | +0.080 [-0.087, +0.247], p 0.2970, 5/8 | +0.099 [-0.041, +0.239], p 0.1397, 5/8 | -0.119 [-0.361, +0.122], p 0.2816, 3/8 | -0.120 [-0.332, +0.092], p 0.2232, 2/8 |
| GazeDistrib minus Shuffled gaze | +0.008 [-0.115, +0.131], p 0.8846, 4/8 | +0.014 [-0.111, +0.139], p 0.8016, 3/8 | -0.069 [-0.426, +0.288], p 0.6616, 2/8 | -0.100 [-0.541, +0.340], p 0.6075, 2/8 |
| Shuffled gaze minus Sparse | +0.072 [-0.026, +0.170], p 0.1263, 6/8 | +0.085 [-0.081, +0.251], p 0.2663, 5/8 | -0.050 [-0.436, +0.336], p 0.7672, 3/8 | -0.020 [-0.484, +0.445], p 0.9227, 4/8 |
| ABC minus Sparse | -0.024 [-0.177, +0.128], p 0.7195, 3/8 | +0.131 [+0.017, +0.245], p 0.0303, 6/8 * | +0.302 [+0.178, +0.427], p 0.0007, 8/8 * | +0.381 [+0.218, +0.544], p 0.0009, 8/8 * |
| Published placement minus Sparse | -0.745 [-0.966, -0.524], p <0.0001, 0/8 * | -1.314 [-1.602, -1.026], p <0.0001, 0/8 * | -2.251 [-2.603, -1.900], p <0.0001, 0/8 * | -2.284 [-2.538, -2.030], p <0.0001, 0/8 * |
| GazeDistrib minus ABC | +0.104 [+0.010, +0.197], p 0.0345, 6/8 * | -0.032 [-0.137, +0.072], p 0.4909, 4/8 | -0.422 [-0.615, -0.228], p 0.0013, 1/8 * | -0.501 [-0.769, -0.233], p 0.0031, 1/8 * |

**Second judge, seeds 1-7 (7 seeds per arm).** Unit: the second judge's score. The 256 step-0 answers have a mean of -7.637 and a standard deviation of 9.738.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | +0.713 ± 0.519 | +1.269 ± 0.485 | +2.227 ± 0.389 | +2.005 ± 0.578 |
| GazeDistrib | +0.254 ± 0.430 | +0.911 ± 0.255 | +1.834 ± 0.486 | +1.602 ± 0.579 |
| Shuffled gaze | -0.197 ± 0.232 | +0.200 ± 0.145 | +0.765 ± 0.809 | +0.598 ± 1.130 |
| ABC | -0.711 ± 0.574 | +0.030 ± 0.373 | +1.424 ± 0.560 | +1.260 ± 0.852 |
| Published placement | -1.601 ± 0.596 | -1.861 ± 0.833 | -3.034 ± 1.473 | -3.214 ± 1.424 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Sparse | -0.459 [-1.019, +0.101], p 0.0917, 2/7 | -0.358 [-0.740, +0.023], p 0.0613, 1/7 | -0.393 [-0.947, +0.160], p 0.1326, 2/7 | -0.403 [-1.232, +0.425], p 0.2785, 3/7 |
| GazeDistrib minus Shuffled gaze | +0.450 [+0.111, +0.789], p 0.0174, 6/7 * | +0.710 [+0.413, +1.008], p 0.0011, 7/7 * | +1.069 [+0.171, +1.967], p 0.0269, 6/7 * | +1.004 [-0.007, +2.016], p 0.0512, 6/7 |
| Shuffled gaze minus Sparse | -0.909 [-1.362, -0.457], p 0.0027, 0/7 * | -1.069 [-1.503, -0.634], p 0.0009, 0/7 * | -1.462 [-2.503, -0.421], p 0.0139, 1/7 * | -1.408 [-2.878, +0.062], p 0.0576, 2/7 |
| ABC minus Sparse | -1.424 [-1.907, -0.940], p 0.0004, 0/7 * | -1.239 [-1.602, -0.875], p 0.0002, 0/7 * | -0.803 [-1.113, -0.493], p 0.0007, 0/7 * | -0.745 [-1.496, +0.006], p 0.0514, 2/7 |
| Published placement minus Sparse | -2.314 [-2.996, -1.632], p 0.0002, 0/7 * | -3.130 [-4.131, -2.129], p 0.0003, 0/7 * | -5.262 [-6.424, -4.099], p <0.0001, 0/7 * | -5.219 [-6.179, -4.259], p <0.0001, 0/7 * |
| GazeDistrib minus ABC | +0.965 [+0.617, +1.312], p 0.0005, 7/7 * | +0.880 [+0.612, +1.149], p 0.0002, 7/7 * | +0.410 [-0.268, +1.088], p 0.1895, 4/7 | +0.342 [-0.977, +1.660], p 0.5495, 4/7 |

**Registered judge, seeds 1-7 (7 seeds per arm).** Unit: the registered judge's score. The 256 step-0 answers have a mean of 1.635 and a standard deviation of 2.349.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | -0.536 ± 0.152 | -0.489 ± 0.204 | -0.274 ± 0.342 | -0.265 ± 0.363 |
| GazeDistrib | +0.122 ± 0.184 | +0.118 ± 0.135 | -0.023 ± 0.263 | -0.085 ± 0.266 |
| Shuffled gaze | +0.058 ± 0.095 | -0.027 ± 0.140 | -0.163 ± 0.381 | -0.163 ± 0.436 |
| ABC | -0.043 ± 0.141 | +0.016 ± 0.108 | +0.122 ± 0.292 | +0.110 ± 0.290 |
| Published placement | -1.039 ± 0.302 | -1.928 ± 0.431 | -3.113 ± 0.606 | -3.211 ± 0.531 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Sparse | +0.658 [+0.415, +0.901], p 0.0006, 7/7 * | +0.608 [+0.418, +0.797], p 0.0002, 7/7 * | +0.251 [-0.083, +0.585], p 0.1154, 5/7 | +0.180 [-0.166, +0.526], p 0.2507, 4/7 |
| GazeDistrib minus Shuffled gaze | +0.063 [-0.138, +0.265], p 0.4716, 3/7 | +0.146 [-0.097, +0.389], p 0.1923, 5/7 | +0.140 [-0.405, +0.685], p 0.5528, 3/7 | +0.078 [-0.506, +0.661], p 0.7554, 3/7 |
| Shuffled gaze minus Sparse | +0.595 [+0.407, +0.782], p 0.0002, 7/7 * | +0.462 [+0.163, +0.761], p 0.0091, 6/7 * | +0.111 [-0.508, +0.731], p 0.6762, 6/7 | +0.102 [-0.600, +0.803], p 0.7344, 5/7 |
| ABC minus Sparse | +0.493 [+0.337, +0.649], p 0.0002, 7/7 * | +0.506 [+0.341, +0.671], p 0.0003, 7/7 * | +0.396 [-0.006, +0.798], p 0.0525, 6/7 | +0.375 [-0.052, +0.801], p 0.0755, 5/7 |
| Published placement minus Sparse | -0.502 [-0.805, -0.200], p 0.0066, 0/7 * | -1.439 [-1.789, -1.089], p <0.0001, 0/7 * | -2.839 [-3.274, -2.405], p <0.0001, 0/7 * | -2.947 [-3.260, -2.634], p <0.0001, 0/7 * |
| GazeDistrib minus ABC | +0.165 [+0.030, +0.300], p 0.0245, 6/7 * | +0.102 [-0.050, +0.254], p 0.1510, 6/7 | -0.145 [-0.441, +0.150], p 0.2748, 2/7 | -0.195 [-0.508, +0.119], p 0.1792, 1/7 |

**Training reward model, seeds 1-7 (7 seeds per arm).** Unit: the training reward model's raw score. The 256 step-0 answers have a mean of 5.333 and a standard deviation of 2.138.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | +0.145 ± 0.118 | +0.222 ± 0.135 | +0.427 ± 0.174 | +0.383 ± 0.198 |
| GazeDistrib | +0.246 ± 0.116 | +0.349 ± 0.068 | +0.348 ± 0.217 | +0.304 ± 0.240 |
| Shuffled gaze | +0.238 ± 0.070 | +0.322 ± 0.106 | +0.423 ± 0.320 | +0.411 ± 0.393 |
| ABC | +0.143 ± 0.155 | +0.373 ± 0.093 | +0.735 ± 0.147 | +0.774 ± 0.171 |
| Published placement | -0.537 ± 0.172 | -1.011 ± 0.286 | -1.742 ± 0.461 | -1.830 ± 0.377 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Sparse | +0.101 [-0.089, +0.291], p 0.2404, 5/7 | +0.127 [-0.019, +0.274], p 0.0771, 5/7 | -0.079 [-0.344, +0.186], p 0.4942, 3/7 | -0.079 [-0.304, +0.146], p 0.4256, 2/7 |
| GazeDistrib minus Shuffled gaze | +0.008 [-0.140, +0.155], p 0.9046, 3/7 | +0.028 [-0.116, +0.172], p 0.6521, 3/7 | -0.075 [-0.502, +0.351], p 0.6800, 2/7 | -0.107 [-0.633, +0.418], p 0.6350, 2/7 |
| Shuffled gaze minus Sparse | +0.094 [-0.005, +0.193], p 0.0601, 6/7 | +0.100 [-0.095, +0.294], p 0.2564, 5/7 | -0.003 [-0.445, +0.438], p 0.9854, 3/7 | +0.029 [-0.509, +0.566], p 0.8999, 4/7 |
| ABC minus Sparse | -0.002 [-0.174, +0.169], p 0.9754, 3/7 | +0.151 [+0.026, +0.275], p 0.0252, 6/7 * | +0.309 [+0.161, +0.456], p 0.0022, 7/7 * | +0.391 [+0.198, +0.584], p 0.0026, 7/7 * |
| Published placement minus Sparse | -0.682 [-0.876, -0.487], p 0.0001, 0/7 * | -1.233 [-1.490, -0.976], p <0.0001, 0/7 * | -2.168 [-2.517, -1.820], p <0.0001, 0/7 * | -2.213 [-2.439, -1.986], p <0.0001, 0/7 * |
| GazeDistrib minus ABC | +0.103 [-0.008, +0.215], p 0.0643, 5/7 | -0.023 [-0.146, +0.099], p 0.6584, 4/7 | -0.388 [-0.598, -0.178], p 0.0040, 1/7 * | -0.470 [-0.778, -0.162], p 0.0097, 1/7 * |

**The same contrasts at the level of the decision rule (97.06% intervals), registered judge, seeds 0-7.** The rule for this experiment has two possible looks, so it uses this level instead of 95%.

| Contrast | Early gain | Whole-run average | Final gain |
|---|---|---|---|
| GazeDistrib minus Sparse | +0.644 [+0.406, +0.881], 8/8 * | +0.580 [+0.382, +0.778], 8/8 * | +0.230 [-0.098, +0.557], 6/8 |
| GazeDistrib minus Shuffled gaze | +0.086 [-0.118, +0.290], 4/8 | +0.137 [-0.099, +0.373], 6/8 | +0.148 [-0.379, +0.674], 4/8 |
| Shuffled gaze minus Sparse | +0.558 [+0.351, +0.765], 8/8 * | +0.443 [+0.150, +0.736], 7/8 * | +0.082 [-0.521, +0.685], 6/8 |
| ABC minus Sparse | +0.473 [+0.312, +0.634], 8/8 * | +0.492 [+0.328, +0.656], 8/8 * | +0.416 [+0.024, +0.808], 7/8 * |
| Published placement minus Sparse | -0.596 [-0.983, -0.208], 0/8 * | -1.546 [-1.992, -1.099], 0/8 * | -2.908 [-3.368, -2.448], 0/8 * |
| GazeDistrib minus ABC | +0.171 [+0.039, +0.303], 7/8 * | +0.088 [-0.063, +0.239], 6/8 | -0.186 [-0.493, +0.120], 2/8 |

### 1.2 Length, KL and other quantities

**Other quantities per arm** (mean over seeds ± half-width of the 95% interval) The Sparse arm's final gain by the registered judge is -0.267.

| Arm | KL from the starting policy, mean of the last 10 steps | Answer tokens at step 100 | Share of answers ending with EOS at step 100 | Steps to 80% of the Sparse arm's final gain | Steps to 90% of the Sparse arm's final gain |
|---|---|---|---|---|---|
| Sparse | 17.2 ± 1.0 | 28 ± 3 | 1.00 ± 0.00 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |
| GazeDistrib | 21.6 ± 1.2 | 36 ± 8 | 0.99 ± 0.02 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |
| Shuffled gaze | 23.5 ± 1.1 | 42 ± 9 | 0.98 ± 0.02 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |
| ABC | 30.6 ± 1.1 | 57 ± 8 | 0.92 ± 0.05 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |
| Published placement | 14.1 ± 2.1 | 14 ± 2 | 1.00 ± 0.00 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |

**The answers at each eval** (mean over seeds). Tokens and the share ending with EOS use every seed. Words and the share of finished answers use the seeds with all answers saved (seeds 1-7). An answer is "finished" if it ends a sentence; an answer that is not was cut off at the 128-token limit in most cases.

| Arm | Quantity | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | tokens | 106 | 84 | 54 | 39 | 33 | 31 | 29 | 31 | 30 | 29 | 28 | 29 | 27 | 27 | 28 | 28 |
| Sparse | ends with EOS | 42% | 68% | 91% | 97% | 99% | 99% | 100% | 99% | 99% | 99% | 99% | 100% | 100% | 100% | 100% | 100% |
| Sparse | words | 76 | 59 | 37 | 27 | 22 | 21 | 20 | 21 | 21 | 19 | 19 | 21 | 19 | 19 | 19 | 20 |
| Sparse | finished | 41% | 62% | 78% | 80% | 84% | 84% | 87% | 86% | 89% | 91% | 91% | 89% | 90% | 91% | 90% | 92% |
| GazeDistrib | tokens | 106 | 102 | 105 | 104 | 100 | 91 | 81 | 73 | 66 | 61 | 61 | 50 | 39 | 36 | 36 | 36 |
| GazeDistrib | ends with EOS | 42% | 47% | 45% | 45% | 52% | 62% | 71% | 78% | 84% | 86% | 88% | 94% | 98% | 98% | 98% | 99% |
| GazeDistrib | words | 76 | 74 | 76 | 75 | 73 | 67 | 58 | 52 | 47 | 43 | 42 | 36 | 29 | 26 | 26 | 26 |
| GazeDistrib | finished | 41% | 48% | 44% | 44% | 50% | 58% | 66% | 69% | 72% | 72% | 74% | 79% | 83% | 84% | 88% | 88% |
| Shuffled gaze | tokens | 106 | 103 | 104 | 107 | 98 | 91 | 80 | 73 | 64 | 57 | 53 | 51 | 45 | 43 | 40 | 42 |
| Shuffled gaze | ends with EOS | 42% | 46% | 47% | 42% | 54% | 65% | 77% | 81% | 88% | 90% | 93% | 95% | 97% | 97% | 98% | 98% |
| Shuffled gaze | words | 76 | 75 | 76 | 79 | 72 | 66 | 57 | 52 | 47 | 41 | 38 | 35 | 30 | 29 | 28 | 30 |
| Shuffled gaze | finished | 41% | 46% | 45% | 39% | 50% | 57% | 68% | 71% | 75% | 79% | 80% | 82% | 87% | 86% | 88% | 87% |
| ABC | tokens | 106 | 105 | 111 | 116 | 117 | 112 | 104 | 91 | 79 | 70 | 65 | 55 | 53 | 54 | 52 | 57 |
| ABC | ends with EOS | 42% | 43% | 35% | 25% | 22% | 31% | 42% | 60% | 73% | 80% | 84% | 91% | 92% | 93% | 95% | 92% |
| ABC | words | 76 | 76 | 82 | 85 | 85 | 81 | 74 | 64 | 56 | 50 | 46 | 40 | 39 | 39 | 38 | 43 |
| ABC | finished | 41% | 45% | 37% | 29% | 28% | 36% | 42% | 56% | 66% | 71% | 74% | 82% | 86% | 88% | 92% | 89% |
| Published placement | tokens | 106 | 111 | 110 | 100 | 82 | 57 | 38 | 25 | 21 | 17 | 17 | 16 | 14 | 15 | 15 | 14 |
| Published placement | ends with EOS | 42% | 34% | 37% | 51% | 71% | 90% | 97% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Published placement | words | 76 | 81 | 79 | 73 | 59 | 40 | 27 | 18 | 15 | 12 | 13 | 12 | 10 | 10 | 10 | 9 |
| Published placement | finished | 41% | 35% | 38% | 46% | 59% | 66% | 66% | 60% | 60% | 47% | 50% | 43% | 44% | 43% | 45% | 38% |

### 1.3 The two judges and the answers

**Agreement between the scorers over single answers** (Spearman rank correlation). After step 0 it is computed per run and averaged over seeds.

| Answers | Second judge with registered judge | Second judge with training reward model | Registered judge with training reward model |
|---|---|---|---|
| Step 0 (256 answers, the same in every run) | +0.48 | +0.38 | +0.42 |
| Sparse, steps after 0 | +0.49 | +0.33 | +0.51 |
| GazeDistrib, steps after 0 | +0.49 | +0.37 | +0.50 |
| Shuffled gaze, steps after 0 | +0.49 | +0.38 | +0.50 |
| ABC, steps after 0 | +0.47 | +0.36 | +0.47 |
| Published placement, steps after 0 | +0.44 | +0.39 | +0.58 |

**Score and answer length.** At step 0, the rank correlation of the score with the number of words is -0.02 for the second judge, +0.09 for the registered judge and -0.16 for the training reward model.

Mean score by the answer's number of words, answers of steps 5-50, all scored seeds pooled. In brackets: the share of the arm's answers in that length group.

| Second judge: words | Sparse | GazeDistrib | Shuffled gaze | ABC | Published placement |
|---|---|---|---|---|---|
| 0-9 | -5.41 (12%) | -1.30 (3%) | -0.07 (3%) | -0.19 (2%) | -8.95 (15%) |
| 10-19 | -6.44 (38%) | -3.56 (9%) | -3.82 (9%) | -3.54 (6%) | -7.56 (26%) |
| 20-29 | -7.06 (22%) | -5.74 (9%) | -5.73 (9%) | -5.41 (6%) | -8.33 (11%) |
| 30-44 | -7.29 (14%) | -5.49 (14%) | -6.08 (14%) | -6.17 (9%) | -8.13 (9%) |
| 45-59 | -7.66 (6%) | -6.42 (13%) | -6.96 (14%) | -7.18 (10%) | -9.06 (7%) |
| 60-79 | -9.43 (4%) | -9.26 (19%) | -9.75 (18%) | -10.58 (19%) | -11.31 (10%) |
| 80 or more | -8.75 (5%) | -9.26 (34%) | -10.13 (33%) | -9.46 (48%) | -11.89 (22%) |

| Registered judge: words | Sparse | GazeDistrib | Shuffled gaze | ABC | Published placement |
|---|---|---|---|---|---|
| 0-9 | +0.06 (12%) | +0.65 (3%) | +0.82 (3%) | +1.30 (2%) | -1.27 (15%) |
| 10-19 | +0.73 (38%) | +0.85 (9%) | +1.03 (9%) | +0.86 (6%) | -0.14 (26%) |
| 20-29 | +1.21 (22%) | +1.30 (9%) | +1.43 (9%) | +0.92 (6%) | +0.95 (11%) |
| 30-44 | +1.57 (14%) | +1.84 (14%) | +1.80 (14%) | +1.51 (9%) | +1.36 (9%) |
| 45-59 | +2.06 (6%) | +2.23 (13%) | +2.08 (14%) | +1.92 (10%) | +1.51 (7%) |
| 60-79 | +2.15 (4%) | +2.03 (19%) | +1.89 (18%) | +1.79 (19%) | +1.41 (10%) |
| 80 or more | +2.10 (5%) | +1.88 (34%) | +1.71 (33%) | +1.67 (48%) | +1.13 (22%) |

**Contrasts over single answers, without and with the answer's length and ending in the model.** For each seed, a least-squares fit over all answers of steps 5-50 gives the difference between the two arms. "Adjusted" adds the logarithm of the number of words and whether the answer ends a sentence to the fit. The table gives the mean over seeds and, in brackets, the number of seeds with a positive value.

| Contrast | Second judge, unadjusted | Second judge, adjusted | Registered judge, unadjusted | Registered judge, adjusted |
|---|---|---|---|---|
| GazeDistrib minus Sparse | -0.466 (2/7) | +1.845 (7/7) | +0.698 (7/7) | +0.111 (4/7) |
| GazeDistrib minus Shuffled gaze | +0.484 (6/7) | +0.548 (4/7) | +0.069 (3/7) | +0.067 (4/7) |
| Shuffled gaze minus Sparse | -0.950 (0/7) | +1.419 (7/7) | +0.629 (7/7) | +0.087 (4/7) |
| ABC minus Sparse | -1.469 (0/7) | +1.338 (7/7) | +0.532 (7/7) | -0.111 (1/7) |
| Published placement minus Sparse | -2.440 (0/7) | -1.318 (0/7) | -0.588 (0/7) | -0.711 (0/7) |
| GazeDistrib minus ABC | +1.003 (7/7) | +0.187 (5/7) | +0.167 (6/7) | +0.204 (7/7) |

Scores of finished and of cut-off answers, answers of steps 5-50, all scored seeds pooled.

| Arm | Mean words | Under 20 words | 80 words or more | Finished | Second judge: finished | Second judge: cut off | Registered judge: finished | Registered judge: cut off |
|---|---|---|---|---|---|---|---|---|
| Sparse | 26.6 | 50% | 5% | 83% | -6.49 | -8.73 | +1.05 | +1.15 |
| GazeDistrib | 60.7 | 11% | 34% | 60% | -5.35 | -10.28 | +1.83 | +1.68 |
| Shuffled gaze | 60.3 | 11% | 33% | 61% | -5.81 | -10.95 | +1.81 | +1.53 |
| ABC | 70.0 | 8% | 48% | 48% | -5.58 | -10.92 | +1.74 | +1.47 |
| Published placement | 41.6 | 42% | 22% | 53% | -7.78 | -11.01 | +0.75 | +0.18 |

## Experiment 2. GazeDistrib against shuffled gaze in ABC's setup, new seeds 8-17

- The same code, settings and reward model as experiment 1.
- 20 runs: 2 arms, seeds 8-17. No run failed.

| Arm | What it does |
|---|---|
| GazeDistrib | As in experiment 1. |
| Shuffled gaze | As in experiment 1. |

The second judge scored all ten seeds.

### 2.1 Gains and contrasts

**Second judge, seeds 8-17 (10 seeds per arm).** Unit: the second judge's score. The 256 step-0 answers have a mean of -7.637 and a standard deviation of 9.738.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib | +0.094 ± 0.286 | +0.574 ± 0.332 | +1.357 ± 0.625 | +1.279 ± 0.596 |
| Shuffled gaze | -0.120 ± 0.452 | +0.360 ± 0.350 | +1.188 ± 0.367 | +1.351 ± 0.447 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Shuffled gaze | +0.213 [-0.242, +0.668], p 0.3163, 6/10 | +0.213 [-0.242, +0.669], p 0.3162, 7/10 | +0.169 [-0.685, +1.023], p 0.6652, 6/10 | -0.072 [-0.906, +0.761], p 0.8485, 3/10 |

**Registered judge, seeds 8-17 (10 seeds per arm).** Unit: the registered judge's score. The 256 step-0 answers have a mean of 1.635 and a standard deviation of 2.349.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib | +0.125 ± 0.077 | -0.005 ± 0.153 | -0.194 ± 0.378 | -0.183 ± 0.389 |
| Shuffled gaze | +0.045 ± 0.137 | +0.068 ± 0.139 | +0.120 ± 0.232 | +0.184 ± 0.265 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Shuffled gaze | +0.080 [-0.086, +0.245], p 0.3057, 6/10 | -0.073 [-0.267, +0.121], p 0.4182, 4/10 | -0.314 [-0.778, +0.150], p 0.1602, 4/10 | -0.367 [-0.916, +0.182], p 0.1650, 3/10 |

**Training reward model, seeds 8-17 (10 seeds per arm).** Unit: the training reward model's raw score. The 256 step-0 answers have a mean of 5.333 and a standard deviation of 2.138.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib | +0.211 ± 0.085 | +0.236 ± 0.105 | +0.247 ± 0.252 | +0.283 ± 0.256 |
| Shuffled gaze | +0.218 ± 0.120 | +0.362 ± 0.109 | +0.550 ± 0.157 | +0.622 ± 0.159 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib minus Shuffled gaze | -0.007 [-0.146, +0.133], p 0.9179, 3/10 | -0.126 [-0.239, -0.013], p 0.0327, 3/10 * | -0.303 [-0.618, +0.013], p 0.0579, 2/10 | -0.339 [-0.694, +0.015], p 0.0585, 1/10 |

### 2.2 Pooled with experiment 1

The next table pools the new seeds with seeds 1-7 of experiment 1 (17 seeds). The difference between GazeDistrib and shuffled gaze by the second judge was first seen on seeds 1-7. The plan for experiment 2 was written before its runs. It names the ten new seeds alone as the test and the pooled estimate as description.

| GazeDistrib minus shuffled gaze, 17 seeds | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Second judge | +0.311 [+0.033, +0.589], p 0.0306, 12/17 * | +0.418 [+0.123, +0.713], p 0.0085, 14/17 * | +0.539 [-0.061, +1.140], p 0.0750, 12/17 | +0.371 [-0.261, +1.003], p 0.2312, 9/17 |
| Registered judge | +0.073 [-0.040, +0.186], p 0.1896, 9/17 | +0.017 [-0.128, +0.162], p 0.8042, 9/17 | -0.127 [-0.460, +0.206], p 0.4306, 7/17 | -0.184 [-0.559, +0.191], p 0.3142, 6/17 |
| Training reward model | -0.001 [-0.091, +0.090], p 0.9860, 6/17 | -0.063 [-0.150, +0.025], p 0.1510, 6/17 | -0.209 [-0.440, +0.022], p 0.0732, 4/17 | -0.244 [-0.513, +0.025], p 0.0724, 3/17 |

The registered judge and the training reward model also scored seed 0. With seed 0 included (seeds 0-17, 18 seeds):

| GazeDistrib minus shuffled gaze, 18 seeds | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Registered judge | +0.082 [-0.025, +0.190], p 0.1250, 10/18 | +0.020 [-0.116, +0.157], p 0.7550, 10/18 | -0.109 [-0.424, +0.206], p 0.4760, 8/18 | -0.168 [-0.521, +0.185], p 0.3289, 7/18 |
| Training reward model | -0.000 [-0.085, +0.085], p 0.9969, 7/18 | -0.064 [-0.146, +0.019], p 0.1213, 6/18 | -0.199 [-0.417, +0.019], p 0.0712, 4/18 | -0.233 [-0.486, +0.020], p 0.0689, 3/18 |

### 2.3 Length, KL and other quantities

**Other quantities per arm** (mean over seeds ± half-width of the 95% interval).

| Arm | KL from the starting policy, mean of the last 10 steps | Answer tokens at step 100 | Share of answers ending with EOS at step 100 |
|---|---|---|---|
| GazeDistrib | 22.4 ± 1.2 | 38 ± 8 | 0.97 ± 0.02 |
| Shuffled gaze | 23.5 ± 1.0 | 53 ± 10 | 0.94 ± 0.04 |

**The answers at each eval** (mean over seeds). Tokens and the share ending with EOS use every seed. Words and the share of finished answers use the seeds with all answers saved (seeds 8-17). An answer is "finished" if it ends a sentence; an answer that is not was cut off at the 128-token limit in most cases.

| Arm | Quantity | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GazeDistrib | tokens | 106 | 103 | 105 | 106 | 100 | 90 | 79 | 70 | 64 | 58 | 51 | 43 | 43 | 38 | 37 | 38 |
| GazeDistrib | ends with EOS | 42% | 45% | 43% | 41% | 50% | 62% | 73% | 83% | 86% | 91% | 94% | 95% | 94% | 97% | 98% | 97% |
| GazeDistrib | words | 76 | 75 | 76 | 78 | 73 | 65 | 56 | 49 | 45 | 41 | 36 | 30 | 31 | 27 | 26 | 27 |
| GazeDistrib | finished | 41% | 45% | 41% | 39% | 48% | 56% | 64% | 72% | 73% | 78% | 79% | 81% | 81% | 82% | 80% | 84% |
| Shuffled gaze | tokens | 106 | 105 | 106 | 103 | 99 | 88 | 75 | 65 | 61 | 58 | 55 | 49 | 51 | 51 | 51 | 53 |
| Shuffled gaze | ends with EOS | 42% | 43% | 43% | 45% | 51% | 67% | 79% | 86% | 88% | 91% | 92% | 94% | 95% | 95% | 94% | 94% |
| Shuffled gaze | words | 76 | 76 | 77 | 75 | 72 | 63 | 53 | 47 | 43 | 41 | 39 | 35 | 36 | 36 | 36 | 38 |
| Shuffled gaze | finished | 41% | 44% | 42% | 44% | 48% | 61% | 69% | 73% | 74% | 78% | 81% | 84% | 85% | 86% | 87% | 88% |

### 2.4 The two judges and the answers

**Agreement between the scorers over single answers** (Spearman rank correlation). After step 0 it is computed per run and averaged over seeds.

| Answers | Second judge with registered judge | Second judge with training reward model | Registered judge with training reward model |
|---|---|---|---|
| Step 0 (256 answers, the same in every run) | +0.48 | +0.38 | +0.42 |
| GazeDistrib, steps after 0 | +0.50 | +0.38 | +0.51 |
| Shuffled gaze, steps after 0 | +0.50 | +0.39 | +0.50 |

**Score and answer length.** At step 0, the rank correlation of the score with the number of words is -0.02 for the second judge, +0.09 for the registered judge and -0.16 for the training reward model.

Mean score by the answer's number of words, answers of steps 5-50, all scored seeds pooled. In brackets: the share of the arm's answers in that length group.

| Second judge: words | GazeDistrib | Shuffled gaze |
|---|---|---|
| 0-9 | -2.10 (3%) | -1.83 (3%) |
| 10-19 | -4.03 (10%) | -4.58 (10%) |
| 20-29 | -5.39 (10%) | -5.54 (10%) |
| 30-44 | -5.61 (13%) | -5.94 (15%) |
| 45-59 | -6.67 (12%) | -6.63 (13%) |
| 60-79 | -9.84 (18%) | -9.76 (17%) |
| 80 or more | -9.52 (33%) | -10.09 (32%) |

| Registered judge: words | GazeDistrib | Shuffled gaze |
|---|---|---|
| 0-9 | +0.77 (3%) | +0.78 (3%) |
| 10-19 | +1.04 (10%) | +0.96 (10%) |
| 20-29 | +1.52 (10%) | +1.40 (10%) |
| 30-44 | +1.95 (13%) | +1.90 (15%) |
| 45-59 | +2.20 (12%) | +2.15 (13%) |
| 60-79 | +1.94 (18%) | +1.90 (17%) |
| 80 or more | +1.83 (33%) | +1.69 (32%) |

**Contrasts over single answers, without and with the answer's length and ending in the model.** For each seed, a least-squares fit over all answers of steps 5-50 gives the difference between the two arms. "Adjusted" adds the logarithm of the number of words and whether the answer ends a sentence to the fit. The table gives the mean over seeds and, in brackets, the number of seeds with a positive value.

| Contrast | Second judge, unadjusted | Second judge, adjusted | Registered judge, unadjusted | Registered judge, adjusted |
|---|---|---|---|---|
| GazeDistrib minus Shuffled gaze | +0.214 (6/10) | +0.294 (5/10) | +0.079 (6/10) | +0.093 (6/10) |

Scores of finished and of cut-off answers, answers of steps 5-50, all scored seeds pooled.

| Arm | Mean words | Under 20 words | 80 words or more | Finished | Second judge: finished | Second judge: cut off | Registered judge: finished | Registered judge: cut off |
|---|---|---|---|---|---|---|---|---|
| GazeDistrib | 59.3 | 13% | 33% | 60% | -5.46 | -10.52 | +1.87 | +1.62 |
| Shuffled gaze | 58.6 | 13% | 32% | 61% | -5.69 | -10.94 | +1.78 | +1.54 |

## Experiment 3. The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline, seeds 0-7

- Policy: `VMware/open-llama-7b-open-instruct` with LoRA adapters, as in experiment 1.
- Training reward models: for each seed, one plain and one gaze reward model, trained by us on OASST1 (base `unsloth/mistral-7b-v0.3`, LoRA).
- PPO receives the standardised score: (score - m) / s, where m and s are the mean and the standard deviation of that reward model's scores for the 256 step-0 answers.
- 24 runs: 3 arms, seeds 0-7. No run failed. The first two arms are the GazeRM experiment. The third arm was added later.

| Arm | What it does |
|---|---|
| Plain RM, sparse | Sparse reward from the seed's plain reward model. This is the baseline. |
| Gaze RM, sparse | Sparse reward from the seed's gaze reward model. This is GazeRM. |
| Plain RM, GazeDistrib | The seed's plain reward model, with the score placed as GazeDistrib places it. |

The second judge scored all eight seeds.

### 3.1 Gains and contrasts

**Registered judge, seeds 0-7 (8 seeds per arm).** Unit: the registered judge's score. The 256 step-0 answers have a mean of 1.635 and a standard deviation of 2.349.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Plain RM, sparse | -0.020 ± 0.140 | -0.468 ± 0.278 | -1.002 ± 0.584 | -0.982 ± 0.551 |
| Gaze RM, sparse | -0.274 ± 0.192 | -0.393 ± 0.178 | -0.278 ± 0.360 | -0.275 ± 0.393 |
| Plain RM, GazeDistrib | -0.575 ± 0.290 | -1.786 ± 0.432 | -3.646 ± 0.789 | -3.754 ± 0.723 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Gaze RM, sparse minus Plain RM, sparse | -0.254 [-0.454, -0.055], p 0.0196, 1/8 * | +0.075 [-0.191, +0.342], p 0.5254, 5/8 | +0.723 [+0.145, +1.302], p 0.0212, 7/8 * | +0.707 [+0.091, +1.323], p 0.0300, 7/8 * |
| Plain RM, GazeDistrib minus Plain RM, sparse | -0.555 [-0.904, -0.205], p 0.0071, 1/8 * | -1.318 [-1.811, -0.825], p 0.0004, 0/8 * | -2.645 [-3.473, -1.817], p 0.0001, 0/8 * | -2.772 [-3.506, -2.038], p <0.0001, 0/8 * |
| Gaze RM, sparse minus Plain RM, GazeDistrib | +0.300 [-0.118, +0.718], p 0.1332, 6/8 | +1.393 [+0.879, +1.907], p 0.0004, 8/8 * | +3.368 [+2.372, +4.364], p <0.0001, 8/8 * | +3.479 [+2.505, +4.453], p <0.0001, 8/8 * |

**Second judge, seeds 0-7 (8 seeds per arm).** Unit: the second judge's score. The 256 step-0 answers have a mean of -7.637 and a standard deviation of 9.738.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Plain RM, sparse | +0.723 ± 0.508 | +1.596 ± 0.409 | +2.805 ± 0.406 | +2.646 ± 0.556 |
| Gaze RM, sparse | -0.751 ± 0.454 | +0.066 ± 0.319 | +1.245 ± 0.406 | +1.276 ± 0.482 |
| Plain RM, GazeDistrib | +0.754 ± 0.433 | -0.400 ± 1.016 | -3.599 ± 2.328 | -3.858 ± 2.345 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Gaze RM, sparse minus Plain RM, sparse | -1.474 [-2.233, -0.716], p 0.0025, 0/8 * | -1.530 [-2.199, -0.862], p 0.0010, 0/8 * | -1.561 [-2.096, -1.025], p 0.0002, 0/8 * | -1.369 [-2.273, -0.466], p 0.0089, 1/8 * |
| Plain RM, GazeDistrib minus Plain RM, sparse | +0.030 [-0.589, +0.650], p 0.9107, 4/8 | -1.996 [-2.985, -1.007], p 0.0020, 0/8 * | -6.404 [-8.817, -3.991], p 0.0004, 0/8 * | -6.504 [-8.824, -4.184], p 0.0003, 0/8 * |
| Gaze RM, sparse minus Plain RM, GazeDistrib | -1.505 [-2.250, -0.759], p 0.0020, 1/8 * | +0.466 [-0.663, +1.595], p 0.3618, 3/8 | +4.844 [+2.336, +7.351], p 0.0026, 8/8 * | +5.135 [+2.509, +7.760], p 0.0024, 8/8 * |

**Training reward model, seeds 0-7 (8 seeds per arm).** Unit: each run's gain by its own reward model, divided by the standard deviation of that model's scores for the 256 step-0 answers. The arms have different reward models, so a contrast compares two such standardised gains.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Plain RM, sparse | -0.242 ± 0.077 | -0.512 ± 0.147 | -0.770 ± 0.246 | -0.758 ± 0.273 |
| Gaze RM, sparse | -0.534 ± 0.088 | -1.142 ± 0.085 | -1.518 ± 0.274 | -1.457 ± 0.344 |
| Plain RM, GazeDistrib | -0.519 ± 0.149 | -1.101 ± 0.310 | -1.997 ± 0.584 | -2.037 ± 0.599 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Gaze RM, sparse minus Plain RM, sparse | -0.292 [-0.404, -0.180], p 0.0005, 0/8 * | -0.630 [-0.819, -0.441], p <0.0001, 0/8 * | -0.747 [-1.186, -0.308], p 0.0050, 1/8 * | -0.699 [-1.230, -0.167], p 0.0171, 1/8 * |
| Plain RM, GazeDistrib minus Plain RM, sparse | -0.277 [-0.408, -0.146], p 0.0016, 0/8 * | -0.589 [-0.799, -0.379], p 0.0003, 0/8 * | -1.227 [-1.623, -0.830], p 0.0002, 0/8 * | -1.279 [-1.661, -0.896], p <0.0001, 0/8 * |
| Gaze RM, sparse minus Plain RM, GazeDistrib | -0.015 [-0.212, +0.183], p 0.8663, 3/8 | -0.041 [-0.401, +0.319], p 0.7961, 2/8 | +0.480 [-0.317, +1.276], p 0.1976, 5/8 | +0.580 [-0.272, +1.432], p 0.1515, 5/8 |

### 3.2 Length, KL and other quantities

**Other quantities per arm** (mean over seeds ± half-width of the 95% interval) The Plain RM, sparse arm's final gain by the registered judge is -1.002.

| Arm | KL from the starting policy, mean of the last 10 steps | Answer tokens at step 100 | Share of answers ending with EOS at step 100 | Steps to 80% of the Plain RM, sparse arm's final gain | Steps to 90% of the Plain RM, sparse arm's final gain |
|---|---|---|---|---|---|
| Plain RM, sparse | 15.2 ± 0.6 | 27 ± 4 | 1.00 ± 0.00 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |
| Gaze RM, sparse | 14.6 ± 0.9 | 48 ± 13 | 0.94 ± 0.07 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |
| Plain RM, GazeDistrib | 10.7 ± 2.1 | 12 ± 4 | 1.00 ± 0.01 | not reached (0 of 8 seeds) | not reached (0 of 8 seeds) |

**The answers at each eval** (mean over seeds). Tokens and the share ending with EOS use every seed. Words and the share of finished answers use the seeds with all answers saved (seeds 0-7). An answer is "finished" if it ends a sentence; an answer that is not was cut off at the 128-token limit in most cases.

| Arm | Quantity | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain RM, sparse | tokens | 106 | 106 | 105 | 95 | 82 | 70 | 64 | 51 | 46 | 38 | 33 | 31 | 29 | 27 | 27 | 27 |
| Plain RM, sparse | ends with EOS | 42% | 43% | 43% | 54% | 69% | 80% | 83% | 92% | 94% | 98% | 99% | 99% | 99% | 99% | 100% | 100% |
| Plain RM, sparse | words | 76 | 77 | 76 | 68 | 58 | 49 | 44 | 34 | 31 | 26 | 23 | 21 | 21 | 19 | 19 | 19 |
| Plain RM, sparse | finished | 41% | 43% | 42% | 49% | 57% | 65% | 68% | 74% | 75% | 75% | 71% | 69% | 68% | 67% | 66% | 70% |
| Gaze RM, sparse | tokens | 106 | 113 | 115 | 113 | 106 | 95 | 77 | 60 | 53 | 44 | 39 | 34 | 37 | 40 | 44 | 48 |
| Gaze RM, sparse | ends with EOS | 42% | 32% | 28% | 33% | 42% | 57% | 75% | 86% | 90% | 94% | 97% | 99% | 97% | 97% | 96% | 94% |
| Gaze RM, sparse | words | 76 | 83 | 84 | 82 | 76 | 67 | 53 | 41 | 36 | 30 | 26 | 23 | 26 | 28 | 31 | 34 |
| Gaze RM, sparse | finished | 41% | 34% | 29% | 34% | 41% | 51% | 61% | 65% | 72% | 75% | 76% | 78% | 77% | 81% | 82% | 80% |
| Plain RM, GazeDistrib | tokens | 106 | 104 | 99 | 86 | 74 | 57 | 41 | 31 | 22 | 20 | 18 | 16 | 15 | 14 | 12 | 12 |
| Plain RM, GazeDistrib | ends with EOS | 42% | 44% | 50% | 63% | 74% | 86% | 93% | 97% | 100% | 99% | 100% | 100% | 100% | 100% | 100% | 100% |
| Plain RM, GazeDistrib | words | 76 | 76 | 71 | 62 | 52 | 39 | 28 | 21 | 15 | 13 | 12 | 11 | 9 | 8 | 6 | 5 |
| Plain RM, GazeDistrib | finished | 41% | 43% | 47% | 55% | 60% | 65% | 61% | 61% | 60% | 58% | 58% | 47% | 55% | 50% | 51% | 59% |

### 3.3 The two judges and the answers

**Agreement between the scorers over single answers** (Spearman rank correlation). After step 0 it is computed per run and averaged over seeds.

| Answers | Second judge with registered judge | Second judge with training reward model | Registered judge with training reward model |
|---|---|---|---|
| Step 0 (256 answers, the same in every run) | +0.48 | +0.33 | +0.56 |
| Plain RM, sparse, steps after 0 | +0.39 | +0.24 | +0.50 |
| Gaze RM, sparse, steps after 0 | +0.45 | -0.22 | +0.20 |
| Plain RM, GazeDistrib, steps after 0 | +0.44 | +0.35 | +0.64 |

In this experiment the step-0 row uses the reward model of the first run in the list (plain reward model, seed 0). The values for every seed's two reward models are in the table of reward models below.

**Score and answer length.** At step 0, the rank correlation of the score with the number of words is -0.02 for the second judge, +0.09 for the registered judge and +0.15 for the training reward model (plain reward model, seed 0).

Mean score by the answer's number of words, answers of steps 5-50, all scored seeds pooled. In brackets: the share of the arm's answers in that length group.

| Second judge: words | Plain RM, sparse | Gaze RM, sparse | Plain RM, GazeDistrib |
|---|---|---|---|
| 0-9 | -3.90 (6%) | -4.86 (4%) | -6.38 (17%) |
| 10-19 | -4.61 (19%) | -5.88 (14%) | -5.72 (27%) |
| 20-29 | -5.77 (14%) | -6.56 (11%) | -6.52 (11%) |
| 30-44 | -6.30 (14%) | -7.29 (12%) | -6.19 (9%) |
| 45-59 | -6.97 (10%) | -7.85 (10%) | -6.30 (7%) |
| 60-79 | -9.79 (13%) | -10.55 (15%) | -9.20 (9%) |
| 80 or more | -8.58 (24%) | -9.89 (35%) | -8.42 (19%) |

| Registered judge: words | Plain RM, sparse | Gaze RM, sparse | Plain RM, GazeDistrib |
|---|---|---|---|
| 0-9 | +0.05 (6%) | -0.28 (4%) | -0.97 (17%) |
| 10-19 | +0.76 (19%) | +0.34 (14%) | +0.08 (27%) |
| 20-29 | +1.44 (14%) | +1.17 (11%) | +1.30 (11%) |
| 30-44 | +1.91 (14%) | +1.58 (12%) | +2.07 (9%) |
| 45-59 | +2.09 (10%) | +1.88 (10%) | +2.36 (7%) |
| 60-79 | +1.94 (13%) | +1.66 (15%) | +2.07 (9%) |
| 80 or more | +2.04 (24%) | +1.59 (35%) | +2.17 (19%) |

**Contrasts over single answers, without and with the answer's length and ending in the model.** For each seed, a least-squares fit over all answers of steps 5-50 gives the difference between the two arms. "Adjusted" adds the logarithm of the number of words and whether the answer ends a sentence to the fit. The table gives the mean over seeds and, in brackets, the number of seeds with a positive value.

| Contrast | Second judge, unadjusted | Second judge, adjusted | Registered judge, unadjusted | Registered judge, adjusted |
|---|---|---|---|---|
| Gaze RM, sparse minus Plain RM, sparse | -1.518 (1/8) | -0.975 (1/8) | -0.245 (1/8) | -0.362 (0/8) |
| Plain RM, GazeDistrib minus Plain RM, sparse | -0.005 (4/8) | -0.297 (2/8) | -0.622 (2/8) | -0.191 (2/8) |
| Gaze RM, sparse minus Plain RM, GazeDistrib | -1.512 (1/8) | -0.779 (1/8) | +0.377 (6/8) | -0.218 (2/8) |

Scores of finished and of cut-off answers, answers of steps 5-50, all scored seeds pooled.

| Arm | Mean words | Under 20 words | 80 words or more | Finished | Second judge: finished | Second judge: cut off | Registered judge: finished | Registered judge: cut off |
|---|---|---|---|---|---|---|---|---|
| Plain RM, sparse | 48.7 | 24% | 24% | 62% | -5.50 | -9.00 | +1.58 | +1.57 |
| Gaze RM, sparse | 57.7 | 18% | 35% | 54% | -6.54 | -10.46 | +1.35 | +1.31 |
| Plain RM, GazeDistrib | 38.9 | 45% | 19% | 57% | -5.82 | -8.19 | +1.14 | +0.70 |

### 3.4 The reward models

**The 16 reward models.** The next lines are the unedited output of `rm_pairs.py`.

Accuracy = share of held-out preference pairs in which the reply annotators preferred scores higher.

| Seed | plain: validation | plain: test | gaze: validation | gaze: test | test, gaze − plain |
|---|---|---|---|---|---|
| 0 | 0.7570 | 0.7308 | 0.7280 | 0.7308 | +0.0000 |
| 1 | 0.7434 | 0.7452 | 0.7110 | 0.7067 | -0.0385 |
| 2 | 0.7349 | 0.7212 | 0.7187 | 0.7115 | -0.0096 |
| 3 | 0.7511 | 0.7380 | 0.6965 | 0.7163 | -0.0216 |
| 4 | 0.7442 | 0.7332 | 0.7101 | 0.7067 | -0.0264 |
| 5 | 0.7485 | 0.7188 | 0.7016 | 0.7067 | -0.0120 |
| 6 | 0.7408 | 0.7476 | 0.6982 | 0.7356 | -0.0120 |
| 7 | 0.7579 | 0.7188 | 0.7195 | 0.7260 | +0.0072 |

gaze − plain, test accuracy (416 pairs): **-0.0141**, 95% paired t-interval [-0.0263, -0.0019] over 8 seeds.
gaze − plain, validation accuracy (1173 pairs): **-0.0368**, 95% paired t-interval [-0.0466, -0.0269] over 8 seeds.

Training time per model: plain 1.47 h, gaze 2.27 h.

**The reward models on the 256 step-0 answers** (the answers of the untrained policy, the same in every run). Spearman rank correlation of each reward model's score with the two judges, with the number of words in the answer, and with the other reward model of the seed. The last two columns give the standard deviation of the scores, which is the s of the standardisation.

| Seed | Plain RM with registered judge | Gaze RM with registered judge | Plain RM with second judge | Gaze RM with second judge | Plain RM with number of words | Gaze RM with number of words | Plain RM with gaze RM | Plain RM: s | Gaze RM: s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | +0.56 | +0.12 | +0.33 | -0.22 | +0.15 | +0.47 | +0.28 | 1.36 | 0.89 |
| 1 | +0.45 | -0.05 | +0.26 | -0.21 | +0.02 | +0.65 | +0.08 | 1.48 | 0.87 |
| 2 | +0.39 | +0.09 | +0.37 | -0.23 | +0.06 | +0.42 | +0.27 | 1.49 | 0.46 |
| 3 | +0.51 | -0.04 | +0.28 | -0.19 | +0.18 | +0.72 | +0.14 | 1.47 | 0.90 |
| 4 | +0.40 | +0.03 | +0.30 | -0.19 | +0.12 | +0.64 | +0.18 | 1.32 | 0.74 |
| 5 | +0.44 | -0.01 | +0.36 | -0.09 | +0.04 | +0.72 | +0.05 | 1.56 | 0.90 |
| 6 | +0.46 | -0.03 | +0.44 | -0.18 | +0.07 | +0.54 | -0.05 | 1.62 | 0.84 |
| 7 | +0.46 | +0.00 | +0.24 | -0.15 | +0.19 | +0.67 | +0.28 | 1.53 | 0.68 |
| mean | +0.46 | +0.01 | +0.32 | -0.19 | +0.10 | +0.60 | +0.15 |  |  |

Seeds whose gain at step 100 by their own reward model is above zero: Plain RM, sparse: 0 of 8; Gaze RM, sparse: 0 of 8; Plain RM, GazeDistrib: 0 of 8.

## Experiment 0. Earlier, smaller experiment: TinyLlama-1.1B, seeds 0-2

- Policy: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`. Training reward model: `Ray2333/gpt2-large-helpful-reward_model`, raw score.
- 15 runs: 5 arms, seeds 0-2. Evals every 10 steps (11 evals). No second judge.
- In this experiment the arms did not all train on the same batches (Appendix C).

| Arm | What it does |
|---|---|
| Sparse | The whole score on the last token. |
| GazeDistrib, softmax | Weights: softmax of the predicted reading time. |
| Shuffled gaze, softmax | The same weights in shuffled order. |
| Uniform | The same weight on every token. |
| GazeDistrib, proportional | Weights: predicted reading time divided by its sum. |

### 0.1 Gains and contrasts

**Registered judge, seeds 0-2 (3 seeds per arm).** Unit: the registered judge's score. The 256 step-0 answers have a mean of 0.583.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | +0.527 ± 0.531 | +0.576 ± 0.537 | +0.537 ± 0.625 | +0.557 ± 0.452 |
| GazeDistrib, softmax | +0.395 ± 0.185 | +0.510 ± 0.080 | +0.523 ± 0.059 | +0.545 ± 0.310 |
| Shuffled gaze, softmax | +0.349 ± 0.258 | +0.515 ± 0.151 | +0.680 ± 0.072 | +0.680 ± 0.299 |
| Uniform | +0.433 ± 0.065 | +0.559 ± 0.128 | +0.679 ± 0.276 | +0.708 ± 0.210 |
| GazeDistrib, proportional | +0.457 ± 0.189 | +0.574 ± 0.262 | +0.677 ± 0.434 | +0.728 ± 0.337 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib, softmax minus Sparse | -0.132 [-0.525, +0.262], p 0.2866, 1/3 | -0.066 [-0.561, +0.428], p 0.6215, 1/3 | -0.014 [-0.684, +0.656], p 0.9355, 1/3 | -0.012 [-0.774, +0.751], p 0.9536, 2/3 |
| GazeDistrib, softmax minus Shuffled gaze, softmax | +0.046 [-0.233, +0.324], p 0.5547, 2/3 | -0.005 [-0.078, +0.069], p 0.8032, 2/3 | -0.157 [-0.250, -0.064], p 0.0184, 0/3 * | -0.135 [-0.741, +0.472], p 0.4400, 1/3 |
| Shuffled gaze, softmax minus Sparse | -0.177 [-0.845, +0.490], p 0.3718, 1/3 | -0.062 [-0.551, +0.428], p 0.6424, 1/3 | +0.143 [-0.436, +0.722], p 0.3996, 2/3 | +0.123 [-0.044, +0.290], p 0.0866, 3/3 |
| GazeDistrib, softmax minus Uniform | -0.038 [-0.286, +0.210], p 0.5742, 1/3 | -0.049 [-0.257, +0.159], p 0.4195, 1/3 | -0.156 [-0.376, +0.064], p 0.0928, 0/3 | -0.162 [-0.380, +0.055], p 0.0849, 0/3 |
| Uniform minus Sparse | -0.093 [-0.666, +0.479], p 0.5559, 1/3 | -0.018 [-0.645, +0.610], p 0.9148, 1/3 | +0.142 [-0.740, +1.023], p 0.5602, 2/3 | +0.151 [-0.468, +0.769], p 0.4050, 2/3 |
| GazeDistrib, proportional minus Sparse | -0.070 [-0.745, +0.606], p 0.7003, 1/3 | -0.003 [-0.742, +0.737], p 0.9890, 1/3 | +0.140 [-0.906, +1.185], p 0.6236, 2/3 | +0.171 [-0.537, +0.878], p 0.4088, 2/3 |
| GazeDistrib, proportional minus Uniform | +0.024 [-0.186, +0.233], p 0.6771, 2/3 | +0.015 [-0.291, +0.321], p 0.8529, 2/3 | -0.002 [-0.310, +0.305], p 0.9770, 2/3 | +0.020 [-0.112, +0.152], p 0.5817, 1/3 |

**Training reward model, seeds 0-2 (3 seeds per arm).** Unit: the training reward model's raw score. The 256 step-0 answers have a mean of 1.412.

| Arm | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| Sparse | +0.274 ± 0.253 | +0.413 ± 0.307 | +0.565 ± 0.481 | +0.592 ± 0.327 |
| GazeDistrib, softmax | +0.172 ± 0.029 | +0.300 ± 0.037 | +0.389 ± 0.115 | +0.381 ± 0.225 |
| Shuffled gaze, softmax | +0.120 ± 0.193 | +0.284 ± 0.072 | +0.469 ± 0.172 | +0.472 ± 0.415 |
| Uniform | +0.188 ± 0.125 | +0.314 ± 0.087 | +0.466 ± 0.167 | +0.441 ± 0.113 |
| GazeDistrib, proportional | +0.204 ± 0.198 | +0.307 ± 0.173 | +0.389 ± 0.134 | +0.387 ± 0.238 |

| Contrast | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|
| GazeDistrib, softmax minus Sparse | -0.102 [-0.331, +0.126], p 0.1944, 1/3 | -0.113 [-0.435, +0.209], p 0.2705, 1/3 | -0.176 [-0.704, +0.352], p 0.2875, 1/3 | -0.211 [-0.753, +0.332], p 0.2370, 0/3 |
| GazeDistrib, softmax minus Shuffled gaze, softmax | +0.052 [-0.134, +0.239], p 0.3511, 2/3 | +0.016 [-0.029, +0.062], p 0.2651, 2/3 | -0.081 [-0.233, +0.072], p 0.1503, 0/3 | -0.091 [-0.720, +0.539], p 0.5989, 2/3 |
| Shuffled gaze, softmax minus Sparse | -0.155 [-0.515, +0.206], p 0.2061, 1/3 | -0.129 [-0.431, +0.173], p 0.2078, 0/3 | -0.095 [-0.481, +0.291], p 0.3990, 1/3 | -0.120 [-0.208, -0.032], p 0.0279, 0/3 * |
| GazeDistrib, softmax minus Uniform | -0.016 [-0.165, +0.132], p 0.6804, 1/3 | -0.014 [-0.136, +0.108], p 0.6789, 1/3 | -0.078 [-0.192, +0.037], p 0.0996, 0/3 | -0.060 [-0.194, +0.074], p 0.1931, 0/3 |
| Uniform minus Sparse | -0.086 [-0.395, +0.223], p 0.3551, 1/3 | -0.099 [-0.418, +0.220], p 0.3126, 1/3 | -0.098 [-0.731, +0.534], p 0.5722, 1/3 | -0.151 [-0.562, +0.261], p 0.2561, 0/3 |
| GazeDistrib, proportional minus Sparse | -0.070 [-0.521, +0.380], p 0.5710, 1/3 | -0.107 [-0.586, +0.373], p 0.4396, 1/3 | -0.176 [-0.791, +0.440], p 0.3439, 1/3 | -0.205 [-0.741, +0.332], p 0.2426, 0/3 |
| GazeDistrib, proportional minus Uniform | +0.015 [-0.200, +0.231], p 0.7870, 2/3 | -0.007 [-0.198, +0.183], p 0.8837, 2/3 | -0.077 [-0.158, +0.003], p 0.0538, 0/3 | -0.054 [-0.183, +0.075], p 0.2120, 0/3 |

### 0.2 Length, KL and other quantities

**Other quantities per arm** (mean over seeds ± half-width of the 95% interval) The Sparse arm's final gain by the registered judge is +0.537.

| Arm | KL from the starting policy, mean of the last 10 steps | Answer tokens at step 100 | Share of answers ending with EOS at step 100 | Steps to 80% of the Sparse arm's final gain | Steps to 90% of the Sparse arm's final gain |
|---|---|---|---|---|---|
| Sparse | 21.1 ± 2.4 | 51 ± 34 | 0.96 ± 0.15 | median 10 (3 of 3 seeds) | median 10 (3 of 3 seeds) |
| GazeDistrib, softmax | 17.6 ± 7.2 | 111 ± 10 | 0.32 ± 0.10 | median 30 (3 of 3 seeds) | median 30 (3 of 3 seeds) |
| Shuffled gaze, softmax | 18.3 ± 11.6 | 108 ± 20 | 0.35 ± 0.26 | median 40 (3 of 3 seeds) | median 40 (3 of 3 seeds) |
| Uniform | 13.3 ± 3.4 | 111 ± 8 | 0.35 ± 0.09 | median 20 (3 of 3 seeds) | median 50 (3 of 3 seeds) |
| GazeDistrib, proportional | 12.5 ± 3.7 | 113 ± 6 | 0.29 ± 0.09 | median 20 (3 of 3 seeds) | median 40 (3 of 3 seeds) |

**The answers at each eval** (mean over seeds). Tokens and the share ending with EOS use every seed. 

| Arm | Quantity | step 0 | step 10 | step 20 | step 30 | step 40 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | tokens | 124 | 111 | 104 | 100 | 102 | 93 | 82 | 71 | 58 | 53 | 51 |
| Sparse | ends with EOS | 11% | 32% | 37% | 43% | 41% | 49% | 64% | 74% | 89% | 94% | 96% |
| GazeDistrib, softmax | tokens | 124 | 120 | 119 | 118 | 112 | 111 | 110 | 107 | 107 | 111 | 111 |
| GazeDistrib, softmax | ends with EOS | 11% | 18% | 21% | 20% | 28% | 30% | 32% | 37% | 36% | 31% | 32% |
| Shuffled gaze, softmax | tokens | 124 | 120 | 119 | 118 | 114 | 110 | 111 | 107 | 106 | 104 | 108 |
| Shuffled gaze, softmax | ends with EOS | 11% | 15% | 17% | 20% | 26% | 32% | 30% | 35% | 36% | 39% | 35% |
| Uniform | tokens | 124 | 119 | 120 | 117 | 115 | 109 | 107 | 109 | 111 | 109 | 111 |
| Uniform | ends with EOS | 11% | 17% | 15% | 20% | 24% | 34% | 36% | 35% | 32% | 35% | 35% |
| GazeDistrib, proportional | tokens | 124 | 119 | 119 | 122 | 118 | 111 | 114 | 115 | 113 | 115 | 113 |
| GazeDistrib, proportional | ends with EOS | 11% | 20% | 16% | 15% | 23% | 33% | 29% | 29% | 30% | 28% | 29% |

## What the rules fixed beforehand returned

Each rule below was written down before the data it uses existed. This section applies each rule to its number. All of them use the early gain.

**Experiment 1, decision rule (fixed before the runs).** The rule looks at GazeDistrib minus sparse by the registered judge, with a 97.06% interval over 8 seeds. Interval above zero: "GazeDistrib helps. Stop." Interval below zero: "GazeDistrib hurts. Stop."

- Number: +0.644 [+0.406, +0.881]. The interval is above zero. The rule returns: GazeDistrib helps; the second stage of seeds is not run.
- Reading rule: "A gain is put down to the gaze pattern only if" the interval of GazeDistrib minus shuffled gaze, at the same level and on the same seeds, also lies above zero. Number: +0.086 [-0.118, +0.290]. The interval includes zero. The rule returns: the gain is not put down to the gaze pattern.
- Reading rule: "If ABC does not beat the sparse arm, this setup can't show a gain from dense rewards." Number, ABC minus sparse: +0.473 [+0.312, +0.634]. The interval is above zero.

**Experiment 1, second judge (fixed before the scoring).** The second judge confirms the gain of GazeDistrib over sparse if its 95% interval over seeds 1-7 is above zero. If the two judges disagree, both are reported and the conclusion is said to depend on the judge.

- Number, GazeDistrib minus sparse: -0.459 [-1.019, +0.101]. The interval includes zero. The rule returns: not confirmed; the judges disagree.
- Number, GazeDistrib minus shuffled gaze: +0.450 [+0.111, +0.789]. The interval is above zero. The rule returns: GazeDistrib is ahead of shuffled gaze by the second judge.

**Experiment 2, primary test (fixed before the runs).** GazeDistrib minus shuffled gaze by the second judge, 95% interval over the ten new seeds. Above zero: the difference seen in experiment 1 is confirmed. Includes zero: not confirmed. Below zero: reversed.

- Number: +0.213 [-0.242, +0.668]. The interval includes zero. The rule returns: not confirmed.
- Beside it, the registered judge on the same seeds: +0.080 [-0.086, +0.245]. The interval includes zero.
- Not part of the rule: pooled over seeds 1-7 and 8-17, the same contrast is +0.311 [+0.033, +0.589] (17 seeds). This interval is above zero. The plan names this pooled estimate as description, because seeds 1-7 are the seeds on which the difference was first seen.

**Experiment 3, GazeRM (fixed before the runs).** Gaze reward model minus plain reward model by the registered judge, 95% interval over 8 seeds. Above zero: the gaze reward model "is reported to help". Below zero: "to hurt". Otherwise: "not shown".

- Number: -0.254 [-0.454, -0.055]. The interval is below zero. The rule returns: the gaze reward model is reported to hurt.
- Secondary outcome fixed before the runs, the same contrast by the second judge: -1.474 [-2.233, -0.716]. The interval is below zero.

**Experiment 3, GazeDistrib on the GazeRM baseline (fixed before any PPO result of this experiment was seen).** Two contrasts by the registered judge, 95% intervals over 8 seeds. A statement is made "by both judges" only if the second judge's interval says the same.

- GazeDistrib minus sparse, both on the plain reward model. Registered judge: -0.555 [-0.904, -0.205]; the interval is below zero. Second judge: +0.030 [-0.589, +0.650]; the interval includes zero. The rule returns: by the registered judge GazeDistrib slows PPO on this baseline; the statement is not made by both judges.
- Gaze reward model (sparse) minus GazeDistrib on the plain reward model. Registered judge: +0.300 [-0.118, +0.718]; the interval includes zero. Second judge: -1.505 [-2.250, -0.759]; the interval is below zero. The rule returns: by the registered judge neither method is ahead; by the second judge the gaze reward model is behind.

## Appendix A. Every eval step

For each experiment: the mean gain of each arm at each eval, and each contrast at each eval. In experiment 3 the training reward model's gains are in units of each model's own step-0 standard deviation.

### Experiment 1: GazeDistrib in ABC's setup, seeds 0-7 ("stage 1")

Mean gain over step 0 at each eval. Registered judge, seeds 0-7.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | +0.000 | +0.104 | -0.354 | -0.629 | -0.726 | -0.713 | -0.709 | -0.614 | -0.599 | -0.514 | -0.565 | -0.482 | -0.530 | -0.454 | -0.265 | -0.268 |
| GazeDistrib | +0.000 | +0.222 | -0.087 | -0.094 | -0.082 | +0.134 | +0.208 | +0.336 | +0.332 | +0.314 | +0.237 | +0.457 | +0.074 | -0.199 | +0.034 | -0.108 |
| Shuffled gaze | +0.000 | +0.255 | -0.071 | -0.292 | -0.032 | +0.143 | +0.225 | +0.127 | +0.135 | +0.002 | +0.098 | -0.041 | -0.078 | -0.164 | -0.182 | -0.188 |
| ABC | +0.000 | +0.207 | -0.076 | -0.180 | -0.203 | -0.192 | -0.164 | -0.066 | +0.162 | +0.128 | +0.149 | +0.040 | -0.009 | +0.070 | +0.161 | +0.136 |
| Published placement | +0.000 | -0.152 | -0.647 | -0.586 | -0.477 | -0.590 | -1.031 | -1.644 | -2.143 | -2.483 | -2.485 | -2.684 | -2.972 | -3.008 | -3.089 | -3.262 |

Mean gain over step 0 at each eval. Second judge, seeds 1-7.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | +0.000 | +1.238 | +0.666 | +0.550 | +0.586 | +0.906 | +0.741 | +0.384 | +0.500 | +1.007 | +1.096 | +1.599 | +1.750 | +1.776 | +2.449 | +2.005 |
| GazeDistrib | +0.000 | +0.761 | -0.636 | -0.915 | -0.834 | -0.318 | +0.545 | +1.149 | +1.113 | +1.192 | +0.959 | +1.743 | +1.401 | +1.347 | +2.066 | +1.602 |
| Shuffled gaze | +0.000 | +0.742 | -0.809 | -1.668 | -0.893 | -0.207 | -0.036 | +0.111 | +0.472 | +0.177 | +0.288 | +0.210 | +0.768 | +0.632 | +0.933 | +0.598 |
| ABC | +0.000 | +0.962 | -0.524 | -1.264 | -1.623 | -1.735 | -1.399 | -1.151 | -0.168 | -0.300 | +0.188 | +0.419 | +0.484 | +0.641 | +1.588 | +1.260 |
| Published placement | +0.000 | -0.722 | -2.966 | -3.188 | -2.151 | -1.475 | -1.268 | -1.587 | -1.021 | -0.922 | -1.427 | -1.233 | -1.908 | -2.290 | -2.855 | -3.214 |

Mean gain over step 0 at each eval. Training reward model, seeds 0-7.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | +0.000 | +0.486 | +0.328 | +0.075 | +0.095 | +0.112 | +0.020 | +0.165 | +0.123 | +0.200 | +0.179 | +0.226 | +0.240 | +0.297 | +0.483 | +0.400 |
| GazeDistrib | +0.000 | +0.304 | -0.077 | -0.186 | -0.063 | +0.231 | +0.400 | +0.514 | +0.580 | +0.530 | +0.508 | +0.669 | +0.457 | +0.242 | +0.365 | +0.280 |
| Shuffled gaze | +0.000 | +0.303 | -0.043 | -0.333 | +0.064 | +0.358 | +0.532 | +0.373 | +0.507 | +0.398 | +0.502 | +0.393 | +0.440 | +0.351 | +0.402 | +0.380 |
| ABC | +0.000 | +0.268 | +0.071 | -0.141 | -0.227 | -0.164 | +0.032 | +0.231 | +0.538 | +0.556 | +0.576 | +0.457 | +0.534 | +0.590 | +0.707 | +0.781 |
| Published placement | +0.000 | -0.279 | -0.727 | -0.552 | -0.183 | -0.060 | -0.341 | -0.784 | -0.989 | -1.232 | -1.219 | -1.362 | -1.592 | -1.636 | -1.735 | -1.884 |

GazeDistrib minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 1-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | +0.118 [-0.001, +0.236], 7/8 | -0.477 [-1.132, +0.177], 2/7 | -0.182 [-0.368, +0.004], 2/8 |
| 10 | +0.267 [+0.100, +0.433], 8/8 * | -1.303 [-2.203, -0.403], 1/7 * | -0.405 [-0.523, -0.286], 0/8 * |
| 15 | +0.534 [+0.258, +0.811], 8/8 * | -1.466 [-2.419, -0.512], 0/7 * | -0.261 [-0.581, +0.060], 2/8 |
| 20 | +0.644 [+0.415, +0.873], 8/8 * | -1.420 [-2.352, -0.489], 1/7 * | -0.158 [-0.344, +0.029], 3/8 |
| 25 | +0.848 [+0.610, +1.085], 8/8 * | -1.224 [-2.093, -0.355], 0/7 * | +0.119 [-0.047, +0.286], 6/8 |
| 30 | +0.918 [+0.608, +1.227], 8/8 * | -0.196 [-1.277, +0.885], 3/7 | +0.381 [+0.163, +0.598], 8/8 * |
| 35 | +0.950 [+0.523, +1.378], 8/8 * | +0.765 [-0.185, +1.715], 4/7 | +0.349 [-0.027, +0.725], 6/8 |
| 40 | +0.930 [+0.507, +1.354], 8/8 * | +0.613 [-0.927, +2.153], 5/7 | +0.457 [+0.115, +0.800], 7/8 * |
| 45 | +0.828 [+0.394, +1.262], 8/8 * | +0.185 [-0.879, +1.249], 3/7 | +0.331 [+0.057, +0.604], 8/8 * |
| 50 | +0.802 [+0.466, +1.138], 8/8 * | -0.137 [-1.363, +1.090], 4/7 | +0.329 [+0.044, +0.614], 6/8 * |
| 60 | +0.940 [+0.562, +1.317], 8/8 * | +0.145 [-0.975, +1.264], 4/7 | +0.442 [+0.216, +0.668], 8/8 * |
| 70 | +0.604 [+0.247, +0.962], 7/8 * | -0.349 [-1.576, +0.878], 3/7 | +0.217 [+0.022, +0.411], 7/8 * |
| 80 | +0.256 [-0.260, +0.771], 6/8 | -0.429 [-2.233, +1.376], 5/7 | -0.056 [-0.493, +0.382], 4/8 |
| 90 | +0.299 [-0.059, +0.657], 7/8 | -0.383 [-1.031, +0.265], 3/7 | -0.119 [-0.425, +0.187], 3/8 |
| 100 | +0.160 [-0.133, +0.453], 5/8 | -0.403 [-1.232, +0.425], 3/7 | -0.120 [-0.332, +0.092], 2/8 |

GazeDistrib minus Shuffled gaze: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 1-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | -0.033 [-0.106, +0.039], 4/8 | +0.018 [-0.508, +0.545], 3/7 | +0.001 [-0.138, +0.140], 4/8 |
| 10 | -0.017 [-0.187, +0.154], 5/8 | +0.173 [-0.735, +1.081], 4/7 | -0.034 [-0.177, +0.110], 3/8 |
| 15 | +0.198 [-0.009, +0.406], 7/8 | +0.753 [-0.103, +1.610], 6/7 | +0.147 [-0.125, +0.419], 5/8 |
| 20 | -0.051 [-0.312, +0.210], 4/8 | +0.059 [-0.966, +1.085], 4/7 | -0.126 [-0.300, +0.048], 2/8 |
| 25 | -0.008 [-0.268, +0.252], 5/8 | -0.111 [-1.240, +1.018], 4/7 | -0.127 [-0.304, +0.051], 3/8 |
| 30 | -0.017 [-0.250, +0.216], 3/8 | +0.581 [+0.064, +1.097], 7/7 * | -0.132 [-0.267, +0.004], 2/8 |
| 35 | +0.209 [-0.140, +0.558], 5/8 | +1.038 [+0.091, +1.986], 5/7 * | +0.141 [-0.191, +0.472], 7/8 |
| 40 | +0.196 [-0.236, +0.628], 4/8 | +0.641 [-1.003, +2.286], 5/7 | +0.073 [-0.228, +0.374], 4/8 |
| 45 | +0.312 [-0.166, +0.789], 5/8 | +1.015 [+0.152, +1.877], 6/7 * | +0.132 [-0.168, +0.432], 5/8 |
| 50 | +0.139 [-0.305, +0.582], 5/8 | +0.671 [-0.616, +1.959], 6/7 | +0.006 [-0.335, +0.347], 3/8 |
| 60 | +0.498 [+0.157, +0.839], 8/8 * | +1.533 [+0.797, +2.268], 7/7 * | +0.276 [+0.054, +0.498], 6/8 * |
| 70 | +0.152 [-0.248, +0.553], 5/8 | +0.633 [-0.318, +1.583], 4/7 | +0.017 [-0.305, +0.340], 5/8 |
| 80 | -0.035 [-0.496, +0.427], 4/8 | +0.715 [-0.369, +1.800], 6/7 | -0.109 [-0.434, +0.216], 4/8 |
| 90 | +0.215 [-0.246, +0.677], 4/8 | +1.133 [-0.085, +2.351], 7/7 | -0.038 [-0.326, +0.250], 3/8 |
| 100 | +0.080 [-0.409, +0.568], 4/8 | +1.004 [-0.007, +2.016], 6/7 | -0.100 [-0.541, +0.340], 2/8 |

Shuffled gaze minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 1-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | +0.151 [+0.049, +0.253], 7/8 * | -0.496 [-1.150, +0.159], 2/7 | -0.183 [-0.337, -0.029], 2/8 * |
| 10 | +0.283 [+0.090, +0.477], 8/8 * | -1.476 [-2.716, -0.236], 0/7 * | -0.371 [-0.534, -0.207], 0/8 * |
| 15 | +0.336 [+0.125, +0.547], 7/8 * | -2.219 [-2.910, -1.528], 0/7 * | -0.408 [-0.575, -0.240], 0/8 * |
| 20 | +0.694 [+0.403, +0.986], 8/8 * | -1.480 [-2.691, -0.268], 0/7 * | -0.032 [-0.264, +0.201], 3/8 |
| 25 | +0.856 [+0.524, +1.188], 8/8 * | -1.113 [-2.582, +0.356], 1/7 | +0.246 [-0.002, +0.494], 6/8 |
| 30 | +0.934 [+0.654, +1.215], 8/8 * | -0.777 [-1.521, -0.034], 2/7 * | +0.512 [+0.363, +0.661], 8/8 * |
| 35 | +0.741 [+0.306, +1.176], 8/8 * | -0.273 [-1.429, +0.883], 3/7 | +0.208 [-0.062, +0.479], 6/8 |
| 40 | +0.734 [+0.423, +1.045], 8/8 * | -0.028 [-0.836, +0.780], 4/7 | +0.384 [+0.224, +0.545], 8/8 * |
| 45 | +0.516 [+0.058, +0.975], 6/8 * | -0.830 [-1.542, -0.117], 1/7 * | +0.198 [-0.084, +0.481], 6/8 |
| 50 | +0.663 [+0.220, +1.105], 7/8 * | -0.808 [-2.197, +0.581], 3/7 | +0.323 [+0.012, +0.634], 6/8 * |
| 60 | +0.442 [-0.113, +0.996], 7/8 | -1.388 [-2.317, -0.459], 0/7 * | +0.166 [-0.193, +0.526], 5/8 |
| 70 | +0.452 [-0.008, +0.912], 6/8 | -0.982 [-1.792, -0.171], 1/7 * | +0.199 [-0.152, +0.551], 6/8 |
| 80 | +0.290 [-0.209, +0.789], 6/8 | -1.144 [-2.452, +0.164], 1/7 | +0.053 [-0.293, +0.400], 3/8 |
| 90 | +0.084 [-0.471, +0.638], 4/8 | -1.516 [-2.723, -0.310], 0/7 * | -0.081 [-0.455, +0.294], 3/8 |
| 100 | +0.080 [-0.509, +0.670], 5/8 | -1.408 [-2.878, +0.062], 2/7 | -0.020 [-0.484, +0.445], 4/8 |

ABC minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 1-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | +0.102 [-0.033, +0.238], 5/8 | -0.276 [-1.018, +0.465], 3/7 | -0.219 [-0.291, -0.146], 0/8 * |
| 10 | +0.278 [+0.095, +0.461], 7/8 * | -1.191 [-1.874, -0.507], 0/7 * | -0.256 [-0.386, -0.127], 1/8 * |
| 15 | +0.449 [+0.226, +0.671], 8/8 * | -1.814 [-2.960, -0.669], 0/7 * | -0.216 [-0.380, -0.052], 0/8 * |
| 20 | +0.523 [+0.339, +0.707], 8/8 * | -2.210 [-3.268, -1.152], 0/7 * | -0.322 [-0.595, -0.049], 1/8 * |
| 25 | +0.521 [+0.384, +0.657], 8/8 * | -2.641 [-3.656, -1.625], 0/7 * | -0.276 [-0.454, -0.098], 1/8 * |
| 30 | +0.545 [+0.232, +0.858], 7/8 * | -2.141 [-3.550, -0.732], 1/7 * | +0.012 [-0.295, +0.320], 4/8 |
| 35 | +0.549 [+0.199, +0.899], 7/8 * | -1.535 [-2.810, -0.260], 1/7 * | +0.066 [-0.351, +0.482], 4/8 |
| 40 | +0.760 [+0.541, +0.980], 8/8 * | -0.667 [-1.648, +0.313], 2/7 | +0.415 [+0.201, +0.629], 8/8 * |
| 45 | +0.642 [+0.414, +0.870], 8/8 * | -1.307 [-2.412, -0.202], 1/7 * | +0.356 [+0.064, +0.649], 8/8 * |
| 50 | +0.714 [+0.392, +1.035], 8/8 * | -0.908 [-1.694, -0.123], 1/7 * | +0.397 [+0.091, +0.704], 7/8 * |
| 60 | +0.522 [+0.200, +0.845], 7/8 * | -1.179 [-2.014, -0.344], 0/7 * | +0.230 [-0.002, +0.462], 6/8 |
| 70 | +0.522 [+0.093, +0.950], 6/8 * | -1.265 [-2.414, -0.116], 1/7 * | +0.293 [-0.023, +0.609], 5/8 |
| 80 | +0.525 [+0.145, +0.904], 8/8 * | -1.135 [-2.163, -0.106], 1/7 * | +0.292 [+0.083, +0.501], 8/8 * |
| 90 | +0.427 [+0.097, +0.756], 7/8 * | -0.861 [-1.508, -0.214], 0/7 * | +0.224 [+0.065, +0.382], 7/8 * |
| 100 | +0.405 [+0.040, +0.769], 6/8 * | -0.745 [-1.496, +0.006], 2/7 | +0.381 [+0.218, +0.544], 8/8 * |

Published placement minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 1-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | -0.257 [-0.451, -0.062], 1/8 * | -1.960 [-2.937, -0.982], 0/7 * | -0.765 [-0.964, -0.566], 0/8 * |
| 10 | -0.293 [-0.502, -0.083], 1/8 * | -3.632 [-4.523, -2.741], 0/7 * | -1.055 [-1.335, -0.775], 0/8 * |
| 15 | +0.043 [-0.184, +0.269], 5/8 | -3.739 [-4.539, -2.939], 0/7 * | -0.627 [-0.817, -0.436], 0/8 * |
| 20 | +0.250 [-0.032, +0.531], 6/8 | -2.737 [-3.274, -2.200], 0/7 * | -0.278 [-0.534, -0.021], 2/8 * |
| 25 | +0.123 [-0.317, +0.563], 5/8 | -2.380 [-3.951, -0.810], 0/7 * | -0.171 [-0.529, +0.186], 3/8 |
| 30 | -0.322 [-1.099, +0.455], 4/8 | -2.010 [-4.050, +0.031], 2/7 | -0.361 [-0.808, +0.087], 2/8 |
| 35 | -1.030 [-1.751, -0.308], 1/8 * | -1.971 [-3.637, -0.306], 1/7 * | -0.949 [-1.487, -0.411], 0/8 * |
| 40 | -1.545 [-2.247, -0.842], 0/8 * | -1.521 [-2.759, -0.282], 1/7 * | -1.112 [-1.523, -0.700], 0/8 * |
| 45 | -1.968 [-2.858, -1.078], 0/8 * | -1.929 [-3.825, -0.032], 2/7 * | -1.432 [-2.061, -0.803], 0/8 * |
| 50 | -1.920 [-2.804, -1.035], 0/8 * | -2.523 [-5.537, +0.491], 0/7 | -1.398 [-2.028, -0.767], 0/8 * |
| 60 | -2.202 [-2.974, -1.430], 0/8 * | -2.832 [-4.753, -0.910], 1/7 * | -1.589 [-2.189, -0.989], 0/8 * |
| 70 | -2.442 [-3.259, -1.625], 0/8 * | -3.657 [-6.091, -1.224], 1/7 * | -1.833 [-2.391, -1.274], 0/8 * |
| 80 | -2.553 [-3.262, -1.845], 0/8 * | -4.066 [-6.456, -1.675], 0/7 * | -1.933 [-2.449, -1.418], 0/8 * |
| 90 | -2.824 [-3.371, -2.276], 0/8 * | -5.304 [-6.987, -3.621], 0/7 * | -2.219 [-2.713, -1.725], 0/8 * |
| 100 | -2.993 [-3.277, -2.709], 0/8 * | -5.219 [-6.179, -4.259], 0/7 * | -2.284 [-2.538, -2.030], 0/8 * |

GazeDistrib minus ABC: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 1-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | +0.015 [-0.140, +0.170], 4/8 | -0.201 [-1.296, +0.894], 3/7 | +0.036 [-0.163, +0.236], 4/8 |
| 10 | -0.012 [-0.187, +0.163], 3/8 | -0.112 [-0.814, +0.590], 3/7 | -0.148 [-0.311, +0.014], 1/8 |
| 15 | +0.086 [-0.125, +0.297], 5/8 | +0.349 [-0.743, +1.440], 3/7 | -0.044 [-0.319, +0.230], 2/8 |
| 20 | +0.121 [-0.057, +0.298], 5/8 | +0.789 [-0.219, +1.798], 6/7 | +0.164 [-0.080, +0.408], 6/8 |
| 25 | +0.327 [+0.138, +0.515], 7/8 * | +1.417 [+0.651, +2.183], 7/7 * | +0.395 [+0.218, +0.572], 8/8 * |
| 30 | +0.373 [+0.119, +0.626], 7/8 * | +1.944 [+0.819, +3.070], 7/7 * | +0.368 [+0.088, +0.648], 6/8 * |
| 35 | +0.402 [+0.208, +0.595], 8/8 * | +2.300 [+1.480, +3.120], 7/7 * | +0.283 [-0.026, +0.593], 7/8 |
| 40 | +0.170 [-0.072, +0.412], 7/8 | +1.281 [+0.033, +2.528], 6/7 * | +0.043 [-0.215, +0.300], 5/8 |
| 45 | +0.186 [-0.070, +0.442], 6/8 | +1.492 [+0.933, +2.051], 7/7 * | -0.026 [-0.187, +0.136], 4/8 |
| 50 | +0.088 [-0.216, +0.392], 5/8 | +0.772 [-0.182, +1.725], 4/7 | -0.068 [-0.318, +0.181], 3/8 |
| 60 | +0.417 [+0.127, +0.708], 7/8 * | +1.324 [+0.617, +2.031], 6/7 * | +0.212 [-0.000, +0.424], 6/8 |
| 70 | +0.083 [-0.212, +0.378], 3/8 | +0.916 [+0.182, +1.651], 6/7 * | -0.077 [-0.340, +0.187], 2/8 |
| 80 | -0.269 [-0.709, +0.171], 4/8 | +0.706 [-0.292, +1.704], 6/7 | -0.348 [-0.674, -0.022], 1/8 * |
| 90 | -0.128 [-0.462, +0.206], 2/8 | +0.478 [-0.195, +1.151], 5/7 | -0.343 [-0.565, -0.120], 1/8 * |
| 100 | -0.244 [-0.532, +0.043], 1/8 | +0.342 [-0.977, +1.660], 4/7 | -0.501 [-0.769, -0.233], 1/8 * |

### Experiment 2: GazeDistrib against shuffled gaze in ABC's setup, new seeds 8-17

Mean gain over step 0 at each eval. Registered judge, seeds 8-17.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GazeDistrib | +0.000 | +0.213 | -0.146 | -0.138 | +0.077 | +0.144 | +0.199 | +0.320 | +0.223 | +0.283 | +0.142 | -0.085 | -0.113 | -0.253 | -0.205 | -0.183 |
| Shuffled gaze | +0.000 | +0.194 | -0.085 | -0.296 | -0.183 | +0.062 | +0.133 | +0.213 | +0.157 | +0.177 | +0.157 | +0.038 | +0.142 | +0.044 | +0.057 | +0.184 |

Mean gain over step 0 at each eval. Second judge, seeds 8-17.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GazeDistrib | +0.000 | +0.737 | -1.123 | -1.317 | -0.489 | -0.012 | +0.175 | +0.593 | +0.898 | +1.094 | +0.764 | +0.919 | +0.891 | +1.000 | +1.435 | +1.279 |
| Shuffled gaze | +0.000 | +0.856 | -0.523 | -1.524 | -1.650 | -0.516 | +0.220 | +0.512 | +0.502 | +0.547 | +0.758 | +0.754 | +0.861 | +0.505 | +1.025 | +1.351 |

Mean gain over step 0 at each eval. Training reward model, seeds 8-17.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GazeDistrib | +0.000 | +0.236 | -0.168 | -0.231 | +0.088 | +0.174 | +0.330 | +0.481 | +0.463 | +0.507 | +0.460 | +0.309 | +0.252 | +0.162 | +0.212 | +0.283 |
| Shuffled gaze | +0.000 | +0.259 | -0.083 | -0.219 | -0.113 | +0.179 | +0.400 | +0.546 | +0.433 | +0.520 | +0.507 | +0.501 | +0.564 | +0.424 | +0.478 | +0.622 |

GazeDistrib minus Shuffled gaze: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 8-17) | Second judge (seeds 8-17) | Training reward model (seeds 8-17) |
|---|---|---|---|
| 5 | +0.019 [-0.137, +0.175], 5/10 | -0.119 [-0.489, +0.251], 5/10 | -0.022 [-0.127, +0.082], 5/10 |
| 10 | -0.061 [-0.256, +0.133], 4/10 | -0.600 [-1.694, +0.495], 4/10 | -0.085 [-0.400, +0.231], 4/10 |
| 15 | +0.158 [+0.001, +0.315], 8/10 * | +0.207 [-0.636, +1.050], 5/10 | -0.012 [-0.230, +0.206], 5/10 |
| 20 | +0.260 [-0.012, +0.532], 8/10 | +1.161 [-0.142, +2.464], 8/10 | +0.201 [-0.109, +0.510], 7/10 |
| 25 | +0.081 [-0.173, +0.336], 6/10 | +0.504 [-0.221, +1.229], 7/10 | -0.005 [-0.197, +0.186], 5/10 |
| 30 | +0.066 [-0.223, +0.355], 5/10 | -0.045 [-0.706, +0.615], 4/10 | -0.070 [-0.297, +0.157], 4/10 |
| 35 | +0.108 [-0.161, +0.376], 5/10 | +0.081 [-0.934, +1.097], 4/10 | -0.065 [-0.302, +0.172], 5/10 |
| 40 | +0.066 [-0.335, +0.468], 5/10 | +0.396 [-0.655, +1.447], 6/10 | +0.030 [-0.302, +0.362], 5/10 |
| 45 | +0.106 [-0.233, +0.444], 5/10 | +0.547 [-0.513, +1.606], 7/10 | -0.013 [-0.240, +0.214], 4/10 |
| 50 | -0.015 [-0.443, +0.413], 4/10 | +0.005 [-0.944, +0.955], 6/10 | -0.047 [-0.379, +0.284], 4/10 |
| 60 | -0.122 [-0.457, +0.213], 3/10 | +0.165 [-0.626, +0.956], 6/10 | -0.192 [-0.480, +0.095], 2/10 |
| 70 | -0.254 [-0.722, +0.214], 4/10 | +0.030 [-1.143, +1.204], 6/10 | -0.312 [-0.607, -0.016], 2/10 * |
| 80 | -0.297 [-0.798, +0.204], 4/10 | +0.496 [-0.873, +1.865], 4/10 | -0.263 [-0.624, +0.098], 3/10 |
| 90 | -0.261 [-0.723, +0.201], 4/10 | +0.410 [-0.768, +1.588], 6/10 | -0.266 [-0.595, +0.063], 3/10 |
| 100 | -0.367 [-0.916, +0.182], 3/10 | -0.072 [-0.906, +0.761], 3/10 | -0.339 [-0.694, +0.015], 1/10 |

### Experiment 3: The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline, seeds 0-7

Mean gain over step 0 at each eval. Registered judge, seeds 0-7.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain RM, sparse | +0.000 | +0.068 | +0.050 | +0.135 | +0.154 | +0.135 | +0.232 | -0.039 | -0.153 | -0.396 | -0.768 | -0.800 | -0.874 | -1.014 | -1.021 | -0.982 |
| Gaze RM, sparse | +0.000 | -0.305 | -0.383 | -0.292 | -0.237 | -0.193 | -0.110 | -0.186 | -0.274 | -0.475 | -0.580 | -0.817 | -0.554 | -0.479 | -0.281 | -0.275 |
| Plain RM, GazeDistrib | +0.000 | +0.099 | +0.200 | +0.344 | +0.181 | -0.092 | -0.666 | -1.113 | -1.708 | -1.929 | -2.123 | -2.486 | -2.866 | -3.160 | -3.539 | -3.754 |

Mean gain over step 0 at each eval. Second judge, seeds 0-7.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain RM, sparse | +0.000 | +0.321 | -0.034 | +0.142 | +0.353 | +0.791 | +1.112 | +1.119 | +1.187 | +1.488 | +1.505 | +1.850 | +2.568 | +2.890 | +2.965 | +2.646 |
| Gaze RM, sparse | +0.000 | -0.898 | -1.826 | -1.780 | -1.529 | -1.267 | -0.649 | -0.079 | -0.084 | +0.277 | +0.643 | +0.543 | +0.909 | +0.795 | +1.213 | +1.276 |
| Plain RM, GazeDistrib | +0.000 | +0.365 | +0.556 | +0.878 | +0.613 | +0.763 | +0.561 | +0.671 | +1.283 | +1.449 | +0.793 | +0.187 | -1.082 | -1.997 | -3.339 | -3.858 |

Mean gain over step 0 at each eval. Training reward model, seeds 0-7.

| Arm | step 0 | step 5 | step 10 | step 15 | step 20 | step 25 | step 30 | step 35 | step 40 | step 45 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain RM, sparse | +0.000 | +0.020 | +0.030 | -0.023 | -0.114 | -0.202 | -0.214 | -0.399 | -0.498 | -0.648 | -0.750 | -0.793 | -0.747 | -0.833 | -0.782 | -0.758 |
| Gaze RM, sparse | +0.000 | +0.162 | +0.233 | +0.171 | +0.026 | -0.219 | -0.649 | -1.133 | -1.353 | -1.666 | -1.825 | -1.968 | -1.847 | -1.716 | -1.578 | -1.457 |
| Plain RM, GazeDistrib | +0.000 | +0.012 | +0.021 | -0.036 | -0.194 | -0.424 | -0.715 | -0.909 | -1.117 | -1.187 | -1.288 | -1.408 | -1.650 | -1.737 | -1.957 | -2.037 |

Gaze RM, sparse minus Plain RM, sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 0-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | -0.373 [-0.555, -0.190], 1/8 * | -1.219 [-1.743, -0.694], 0/8 * | +0.142 [+0.062, +0.222], 7/8 * |
| 10 | -0.433 [-0.614, -0.252], 0/8 * | -1.791 [-2.937, -0.645], 0/8 * | +0.203 [+0.116, +0.290], 8/8 * |
| 15 | -0.426 [-0.582, -0.270], 0/8 * | -1.921 [-3.217, -0.626], 0/8 * | +0.194 [+0.113, +0.274], 8/8 * |
| 20 | -0.390 [-0.693, -0.088], 0/8 * | -1.883 [-3.343, -0.422], 1/8 * | +0.140 [-0.002, +0.283], 7/8 |
| 25 | -0.328 [-0.502, -0.154], 0/8 * | -2.058 [-2.853, -1.264], 0/8 * | -0.017 [-0.195, +0.162], 4/8 |
| 30 | -0.342 [-0.508, -0.177], 0/8 * | -1.761 [-2.498, -1.023], 0/8 * | -0.435 [-0.624, -0.245], 0/8 * |
| 35 | -0.147 [-0.726, +0.432], 3/8 | -1.198 [-2.441, +0.044], 2/8 | -0.734 [-0.975, -0.493], 0/8 * |
| 40 | -0.121 [-0.680, +0.439], 2/8 | -1.271 [-2.540, -0.002], 2/8 * | -0.855 [-1.145, -0.564], 0/8 * |
| 45 | -0.079 [-0.685, +0.527], 3/8 | -1.211 [-2.444, +0.022], 2/8 | -1.018 [-1.381, -0.655], 0/8 * |
| 50 | +0.189 [-0.508, +0.886], 4/8 | -0.862 [-2.138, +0.413], 2/8 | -1.075 [-1.348, -0.803], 0/8 * |
| 60 | -0.017 [-0.568, +0.534], 4/8 | -1.307 [-2.630, +0.016], 1/8 | -1.175 [-1.426, -0.925], 0/8 * |
| 70 | +0.320 [-0.306, +0.946], 5/8 | -1.659 [-2.684, -0.635], 1/8 * | -1.100 [-1.429, -0.770], 0/8 * |
| 80 | +0.535 [+0.225, +0.844], 7/8 * | -2.096 [-3.008, -1.183], 1/8 * | -0.883 [-1.282, -0.485], 0/8 * |
| 90 | +0.740 [+0.180, +1.299], 7/8 * | -1.752 [-2.482, -1.022], 0/8 * | -0.796 [-1.162, -0.430], 0/8 * |
| 100 | +0.707 [+0.091, +1.323], 7/8 * | -1.369 [-2.273, -0.466], 1/8 * | -0.699 [-1.230, -0.167], 1/8 * |

Plain RM, GazeDistrib minus Plain RM, sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 0-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | +0.031 [-0.158, +0.221], 3/8 | +0.044 [-0.643, +0.731], 4/8 | -0.008 [-0.084, +0.067], 4/8 |
| 10 | +0.149 [-0.084, +0.383], 6/8 | +0.591 [-0.158, +1.339], 6/8 | -0.009 [-0.121, +0.104], 5/8 |
| 15 | +0.210 [-0.073, +0.492], 6/8 | +0.736 [-0.761, +2.234], 6/8 | -0.014 [-0.116, +0.089], 3/8 |
| 20 | +0.027 [-0.231, +0.285], 5/8 | +0.259 [-0.936, +1.455], 6/8 | -0.080 [-0.205, +0.046], 3/8 |
| 25 | -0.227 [-0.608, +0.155], 2/8 | -0.028 [-1.193, +1.137], 4/8 | -0.221 [-0.406, -0.037], 2/8 * |
| 30 | -0.898 [-1.466, -0.330], 1/8 * | -0.551 [-1.347, +0.245], 3/8 | -0.501 [-0.724, -0.278], 0/8 * |
| 35 | -1.074 [-1.820, -0.328], 1/8 * | -0.448 [-1.818, +0.922], 2/8 | -0.510 [-0.854, -0.167], 0/8 * |
| 40 | -1.554 [-2.244, -0.865], 0/8 * | +0.096 [-0.717, +0.910], 3/8 | -0.619 [-0.927, -0.312], 0/8 * |
| 45 | -1.533 [-2.439, -0.628], 1/8 * | -0.039 [-0.618, +0.540], 2/8 | -0.539 [-0.905, -0.174], 1/8 * |
| 50 | -1.354 [-2.362, -0.347], 1/8 * | -0.712 [-1.383, -0.040], 1/8 * | -0.538 [-0.961, -0.116], 1/8 * |
| 60 | -1.686 [-2.524, -0.848], 0/8 * | -1.663 [-3.349, +0.023], 1/8 | -0.615 [-0.860, -0.370], 0/8 * |
| 70 | -1.992 [-3.070, -0.915], 0/8 * | -3.650 [-5.760, -1.541], 1/8 * | -0.903 [-1.360, -0.445], 0/8 * |
| 80 | -2.146 [-3.080, -1.212], 0/8 * | -4.887 [-7.471, -2.304], 1/8 * | -0.904 [-1.290, -0.518], 0/8 * |
| 90 | -2.518 [-3.480, -1.556], 0/8 * | -6.304 [-8.962, -3.646], 0/8 * | -1.175 [-1.619, -0.731], 0/8 * |
| 100 | -2.772 [-3.506, -2.038], 0/8 * | -6.504 [-8.824, -4.184], 0/8 * | -1.279 [-1.661, -0.896], 0/8 * |

Gaze RM, sparse minus Plain RM, GazeDistrib: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-7) | Second judge (seeds 0-7) | Training reward model (seeds 0-7) |
|---|---|---|---|
| 5 | -0.404 [-0.587, -0.221], 0/8 * | -1.263 [-1.819, -0.707], 0/8 * | +0.150 [+0.052, +0.248], 8/8 * |
| 10 | -0.582 [-0.772, -0.393], 0/8 * | -2.382 [-3.180, -1.583], 0/8 * | +0.212 [+0.076, +0.348], 7/8 * |
| 15 | -0.636 [-0.914, -0.358], 0/8 * | -2.658 [-3.575, -1.741], 0/8 * | +0.208 [+0.108, +0.307], 8/8 * |
| 20 | -0.417 [-0.753, -0.082], 0/8 * | -2.142 [-3.477, -0.807], 0/8 * | +0.220 [+0.122, +0.319], 8/8 * |
| 25 | -0.102 [-0.558, +0.355], 3/8 | -2.030 [-2.896, -1.165], 0/8 * | +0.205 [+0.022, +0.387], 6/8 * |
| 30 | +0.556 [+0.010, +1.102], 5/8 * | -1.210 [-2.031, -0.389], 0/8 * | +0.067 [-0.198, +0.331], 5/8 |
| 35 | +0.927 [+0.180, +1.674], 7/8 * | -0.750 [-2.529, +1.028], 2/8 | -0.224 [-0.569, +0.121], 2/8 |
| 40 | +1.434 [+0.410, +2.457], 7/8 * | -1.367 [-2.552, -0.183], 1/8 * | -0.235 [-0.777, +0.306], 2/8 |
| 45 | +1.454 [+0.401, +2.507], 6/8 * | -1.172 [-2.417, +0.073], 1/8 | -0.479 [-1.143, +0.186], 2/8 |
| 50 | +1.543 [+0.610, +2.477], 8/8 * | -0.150 [-1.243, +0.943], 3/8 | -0.537 [-1.119, +0.045], 2/8 |
| 60 | +1.669 [+0.824, +2.513], 8/8 * | +0.356 [-1.223, +1.935], 4/8 | -0.560 [-0.958, -0.163], 1/8 * |
| 70 | +2.312 [+1.533, +3.091], 8/8 * | +1.991 [+0.252, +3.730], 7/8 * | -0.197 [-0.683, +0.289], 3/8 |
| 80 | +2.681 [+1.734, +3.628], 8/8 * | +2.792 [+0.438, +5.146], 7/8 * | +0.021 [-0.639, +0.681], 3/8 |
| 90 | +3.258 [+2.219, +4.297], 8/8 * | +4.553 [+1.796, +7.309], 8/8 * | +0.379 [-0.369, +1.127], 5/8 |
| 100 | +3.479 [+2.505, +4.453], 8/8 * | +5.135 [+2.509, +7.760], 8/8 * | +0.580 [-0.272, +1.432], 5/8 |

### Experiment 0: Earlier, smaller experiment: TinyLlama-1.1B, seeds 0-2

Mean gain over step 0 at each eval. Registered judge, seeds 0-2.

| Arm | step 0 | step 10 | step 20 | step 30 | step 40 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | +0.000 | +0.504 | +0.480 | +0.772 | +0.590 | +0.573 | +0.553 | +0.787 | +0.707 | +0.517 | +0.557 |
| GazeDistrib, softmax | +0.000 | +0.355 | +0.335 | +0.502 | +0.472 | +0.621 | +0.610 | +0.716 | +0.713 | +0.501 | +0.545 |
| Shuffled gaze, softmax | +0.000 | +0.238 | +0.219 | +0.456 | +0.459 | +0.751 | +0.600 | +0.700 | +0.704 | +0.680 | +0.680 |
| Uniform | +0.000 | +0.412 | +0.443 | +0.490 | +0.480 | +0.685 | +0.589 | +0.748 | +0.736 | +0.651 | +0.708 |
| GazeDistrib, proportional | +0.000 | +0.400 | +0.498 | +0.407 | +0.596 | +0.766 | +0.751 | +0.635 | +0.693 | +0.626 | +0.728 |

Mean gain over step 0 at each eval. Training reward model, seeds 0-2.

| Arm | step 0 | step 10 | step 20 | step 30 | step 40 | step 50 | step 60 | step 70 | step 80 | step 90 | step 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | +0.000 | +0.265 | +0.227 | +0.356 | +0.332 | +0.383 | +0.526 | +0.605 | +0.605 | +0.538 | +0.592 |
| GazeDistrib, softmax | +0.000 | +0.054 | +0.168 | +0.205 | +0.266 | +0.333 | +0.447 | +0.476 | +0.468 | +0.396 | +0.381 |
| Shuffled gaze, softmax | +0.000 | -0.009 | +0.033 | +0.121 | +0.257 | +0.392 | +0.358 | +0.496 | +0.491 | +0.467 | +0.472 |
| Uniform | +0.000 | +0.097 | +0.155 | +0.185 | +0.274 | +0.460 | +0.381 | +0.467 | +0.407 | +0.492 | +0.441 |
| GazeDistrib, proportional | +0.000 | +0.155 | +0.159 | +0.135 | +0.324 | +0.493 | +0.424 | +0.407 | +0.386 | +0.391 | +0.387 |

GazeDistrib, softmax minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | -0.149 [-1.218, +0.920], 1/3 | -0.211 [-0.851, +0.430], 1/3 |
| 20 | -0.145 [-0.267, -0.023], 0/3 * | -0.059 [-0.134, +0.016], 0/3 |
| 30 | -0.270 [-0.629, +0.089], 0/3 | -0.150 [-0.430, +0.130], 0/3 |
| 40 | -0.118 [-0.400, +0.164], 0/3 | -0.066 [-0.138, +0.006], 0/3 |
| 50 | +0.047 [-1.010, +1.104], 1/3 | -0.051 [-0.569, +0.468], 1/3 |
| 60 | +0.057 [-0.011, +0.125], 3/3 | -0.079 [-0.446, +0.287], 1/3 |
| 70 | -0.071 [-0.675, +0.533], 1/3 | -0.129 [-0.444, +0.186], 0/3 |
| 80 | +0.007 [-0.816, +0.830], 1/3 | -0.137 [-0.772, +0.498], 1/3 |
| 90 | -0.017 [-1.025, +0.991], 1/3 | -0.142 [-0.811, +0.528], 1/3 |
| 100 | -0.012 [-0.774, +0.751], 2/3 | -0.211 [-0.753, +0.332], 0/3 |

GazeDistrib, softmax minus Shuffled gaze, softmax: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | +0.117 [-0.163, +0.397], 2/3 | +0.063 [-0.288, +0.414], 2/3 |
| 20 | +0.117 [-0.898, +1.131], 2/3 | +0.135 [-0.449, +0.719], 2/3 |
| 30 | +0.046 [-0.276, +0.368], 2/3 | +0.084 [-0.333, +0.501], 2/3 |
| 40 | +0.013 [-0.050, +0.077], 1/3 | +0.009 [-0.204, +0.222], 1/3 |
| 50 | -0.131 [-0.590, +0.329], 1/3 | -0.060 [-0.267, +0.148], 1/3 |
| 60 | +0.010 [-0.472, +0.492], 2/3 | +0.089 [-0.227, +0.405], 3/3 |
| 70 | +0.016 [-0.406, +0.438], 1/3 | -0.020 [-0.239, +0.198], 2/3 |
| 80 | +0.010 [-0.664, +0.683], 1/3 | -0.023 [-0.517, +0.472], 1/3 |
| 90 | -0.180 [-0.662, +0.303], 1/3 | -0.071 [-0.418, +0.277], 1/3 |
| 100 | -0.135 [-0.741, +0.472], 1/3 | -0.091 [-0.720, +0.539], 2/3 |

Shuffled gaze, softmax minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | -0.266 [-1.591, +1.058], 1/3 | -0.274 [-0.894, +0.347], 1/3 |
| 20 | -0.262 [-1.209, +0.686], 1/3 | -0.194 [-0.703, +0.316], 1/3 |
| 30 | -0.316 [-0.994, +0.362], 0/3 | -0.235 [-0.747, +0.278], 0/3 |
| 40 | -0.131 [-0.476, +0.214], 0/3 | -0.075 [-0.360, +0.210], 0/3 |
| 50 | +0.178 [-0.556, +0.913], 2/3 | +0.009 [-0.304, +0.323], 1/3 |
| 60 | +0.046 [-0.457, +0.550], 1/3 | -0.169 [-0.467, +0.130], 0/3 |
| 70 | -0.087 [-0.363, +0.189], 1/3 | -0.109 [-0.268, +0.051], 0/3 |
| 80 | -0.003 [-0.212, +0.207], 2/3 | -0.114 [-0.353, +0.124], 0/3 |
| 90 | +0.163 [-0.858, +1.183], 2/3 | -0.071 [-0.902, +0.760], 1/3 |
| 100 | +0.123 [-0.044, +0.290], 3/3 | -0.120 [-0.208, -0.032], 0/3 * |

GazeDistrib, softmax minus Uniform: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | -0.057 [-0.824, +0.710], 1/3 | -0.043 [-0.191, +0.104], 1/3 |
| 20 | -0.107 [-0.869, +0.655], 1/3 | +0.013 [-0.482, +0.508], 1/3 |
| 30 | +0.012 [-0.281, +0.305], 1/3 | +0.020 [-0.056, +0.096], 2/3 |
| 40 | -0.008 [-0.180, +0.165], 2/3 | -0.008 [-0.220, +0.203], 2/3 |
| 50 | -0.064 [-0.692, +0.564], 1/3 | -0.127 [-0.635, +0.381], 1/3 |
| 60 | +0.022 [-0.331, +0.374], 2/3 | +0.066 [-0.300, +0.431], 2/3 |
| 70 | -0.032 [-0.348, +0.285], 1/3 | +0.008 [-0.244, +0.260], 1/3 |
| 80 | -0.023 [-0.094, +0.049], 1/3 | +0.061 [-0.092, +0.215], 2/3 |
| 90 | -0.150 [-0.573, +0.273], 1/3 | -0.095 [-0.454, +0.263], 1/3 |
| 100 | -0.162 [-0.380, +0.055], 0/3 | -0.060 [-0.194, +0.074], 0/3 |

Uniform minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | -0.092 [-1.871, +1.686], 1/3 | -0.167 [-0.948, +0.614], 1/3 |
| 20 | -0.038 [-0.705, +0.629], 1/3 | -0.072 [-0.537, +0.393], 2/3 |
| 30 | -0.282 [-0.471, -0.093], 0/3 * | -0.170 [-0.398, +0.058], 0/3 |
| 40 | -0.110 [-0.484, +0.263], 1/3 | -0.058 [-0.305, +0.189], 1/3 |
| 50 | +0.111 [-0.540, +0.762], 2/3 | +0.077 [-0.053, +0.206], 3/3 |
| 60 | +0.035 [-0.337, +0.407], 2/3 | -0.145 [-0.327, +0.037], 0/3 |
| 70 | -0.039 [-0.782, +0.704], 1/3 | -0.137 [-0.477, +0.202], 1/3 |
| 80 | +0.029 [-0.771, +0.830], 1/3 | -0.199 [-0.911, +0.514], 1/3 |
| 90 | +0.133 [-1.208, +1.475], 1/3 | -0.046 [-0.957, +0.864], 1/3 |
| 100 | +0.151 [-0.468, +0.769], 2/3 | -0.151 [-0.562, +0.261], 0/3 |

GazeDistrib, proportional minus Sparse: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | -0.104 [-1.026, +0.818], 1/3 | -0.109 [-0.893, +0.674], 1/3 |
| 20 | +0.018 [-0.967, +1.003], 1/3 | -0.068 [-0.478, +0.342], 1/3 |
| 30 | -0.365 [-1.021, +0.290], 0/3 | -0.221 [-0.842, +0.400], 0/3 |
| 40 | +0.006 [-0.291, +0.303], 1/3 | -0.008 [-0.220, +0.205], 2/3 |
| 50 | +0.193 [-1.014, +1.400], 1/3 | +0.110 [-0.705, +0.924], 2/3 |
| 60 | +0.197 [-0.605, +0.999], 2/3 | -0.102 [-0.805, +0.600], 2/3 |
| 70 | -0.152 [-0.784, +0.480], 1/3 | -0.198 [-0.550, +0.154], 0/3 |
| 80 | -0.014 [-1.168, +1.140], 1/3 | -0.220 [-0.889, +0.450], 1/3 |
| 90 | +0.109 [-1.311, +1.528], 2/3 | -0.147 [-0.872, +0.577], 1/3 |
| 100 | +0.171 [-0.537, +0.878], 2/3 | -0.205 [-0.741, +0.332], 0/3 |

GazeDistrib, proportional minus Uniform: difference in the gain at each eval, paired by seed. Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.

| Step | Registered judge (seeds 0-2) | Training reward model (seeds 0-2) |
|---|---|---|
| 10 | -0.012 [-0.930, +0.907], 1/3 | +0.058 [-0.142, +0.258], 2/3 |
| 20 | +0.055 [-0.315, +0.426], 2/3 | +0.004 [-0.286, +0.293], 2/3 |
| 30 | -0.083 [-0.831, +0.665], 2/3 | -0.051 [-0.465, +0.363], 2/3 |
| 40 | +0.116 [-0.371, +0.604], 2/3 | +0.050 [-0.200, +0.301], 2/3 |
| 50 | +0.082 [-0.699, +0.862], 2/3 | +0.033 [-0.786, +0.851], 2/3 |
| 60 | +0.162 [-0.714, +1.038], 2/3 | +0.043 [-0.671, +0.756], 2/3 |
| 70 | -0.113 [-0.781, +0.555], 1/3 | -0.061 [-0.095, -0.026], 0/3 * |
| 80 | -0.043 [-0.398, +0.312], 1/3 | -0.021 [-0.222, +0.180], 2/3 |
| 90 | -0.025 [-0.628, +0.579], 1/3 | -0.101 [-0.316, +0.115], 0/3 |
| 100 | +0.020 [-0.112, +0.152], 1/3 | -0.054 [-0.183, +0.075], 0/3 |

## Appendix B. Every run

The four summaries of every run, by each scorer.

### Experiment 1: GazeDistrib in ABC's setup, seeds 0-7 ("stage 1")

Registered judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Sparse | 0 | -0.276 | -0.310 | -0.218 | -0.294 |
| Sparse | 1 | -0.482 | -0.723 | -0.665 | -0.626 |
| Sparse | 2 | -0.832 | -0.681 | -0.021 | +0.076 |
| Sparse | 3 | -0.397 | -0.162 | +0.323 | +0.466 |
| Sparse | 4 | -0.452 | -0.274 | -0.195 | -0.376 |
| Sparse | 5 | -0.699 | -0.686 | -0.692 | -0.543 |
| Sparse | 6 | -0.406 | -0.491 | -0.507 | -0.467 |
| Sparse | 7 | -0.485 | -0.407 | -0.159 | -0.383 |
| GazeDistrib | 0 | +0.268 | +0.075 | -0.138 | -0.270 |
| GazeDistrib | 1 | +0.080 | +0.098 | +0.059 | +0.079 |
| GazeDistrib | 2 | +0.088 | +0.112 | -0.111 | -0.205 |
| GazeDistrib | 3 | +0.428 | +0.382 | +0.348 | +0.293 |
| GazeDistrib | 4 | -0.161 | +0.085 | +0.167 | -0.010 |
| GazeDistrib | 5 | +0.301 | +0.041 | -0.407 | -0.579 |
| GazeDistrib | 6 | +0.158 | +0.202 | +0.152 | +0.089 |
| GazeDistrib | 7 | -0.042 | -0.090 | -0.367 | -0.260 |
| Shuffled gaze | 0 | +0.024 | +0.000 | -0.340 | -0.364 |
| Shuffled gaze | 1 | +0.124 | +0.229 | +0.165 | +0.029 |
| Shuffled gaze | 2 | +0.137 | +0.029 | +0.056 | -0.007 |
| Shuffled gaze | 3 | +0.167 | -0.196 | -0.988 | -0.970 |
| Shuffled gaze | 4 | +0.016 | -0.025 | +0.138 | +0.318 |
| Shuffled gaze | 5 | -0.044 | -0.121 | -0.311 | -0.395 |
| Shuffled gaze | 6 | -0.103 | -0.174 | -0.279 | -0.454 |
| Shuffled gaze | 7 | +0.111 | +0.066 | +0.080 | +0.339 |
| ABC | 0 | +0.053 | +0.085 | +0.334 | +0.322 |
| ABC | 1 | -0.090 | +0.038 | +0.414 | +0.501 |
| ABC | 2 | -0.213 | -0.125 | -0.293 | -0.139 |
| ABC | 3 | +0.213 | +0.204 | +0.499 | +0.463 |
| ABC | 4 | -0.214 | -0.037 | +0.365 | +0.242 |
| ABC | 5 | -0.001 | -0.029 | +0.029 | +0.150 |
| ABC | 6 | -0.058 | -0.069 | -0.236 | -0.284 |
| ABC | 7 | +0.063 | +0.133 | +0.078 | -0.164 |
| Published placement | 0 | -1.525 | -2.605 | -3.611 | -3.612 |
| Published placement | 1 | -1.393 | -2.204 | -3.082 | -3.293 |
| Published placement | 2 | -1.058 | -1.865 | -3.349 | -3.282 |
| Published placement | 3 | -0.525 | -1.227 | -1.772 | -1.991 |
| Published placement | 4 | -0.945 | -2.132 | -3.395 | -3.689 |
| Published placement | 5 | -1.276 | -2.349 | -3.913 | -3.674 |
| Published placement | 6 | -1.341 | -2.362 | -3.121 | -3.396 |
| Published placement | 7 | -0.733 | -1.355 | -3.159 | -3.155 |

Second judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Sparse | 1 | +0.750 | +1.087 | +2.287 | +2.322 |
| Sparse | 2 | -0.217 | +0.377 | +2.497 | +2.959 |
| Sparse | 3 | +1.261 | +2.068 | +2.933 | +2.552 |
| Sparse | 4 | +0.907 | +1.399 | +1.922 | +1.555 |
| Sparse | 5 | +0.161 | +1.025 | +1.648 | +1.229 |
| Sparse | 6 | +1.322 | +1.582 | +1.996 | +1.874 |
| Sparse | 7 | +0.804 | +1.343 | +2.308 | +1.545 |
| GazeDistrib | 1 | +0.177 | +0.925 | +1.998 | +1.669 |
| GazeDistrib | 2 | -0.079 | +0.839 | +1.489 | +1.446 |
| GazeDistrib | 3 | +1.050 | +1.347 | +2.106 | +1.137 |
| GazeDistrib | 4 | -0.322 | +0.940 | +2.392 | +2.311 |
| GazeDistrib | 5 | +0.598 | +0.590 | +0.975 | +0.590 |
| GazeDistrib | 6 | +0.379 | +1.143 | +2.366 | +2.359 |
| GazeDistrib | 7 | -0.029 | +0.590 | +1.511 | +1.700 |
| Shuffled gaze | 1 | -0.568 | +0.196 | +0.860 | -0.178 |
| Shuffled gaze | 2 | -0.320 | -0.044 | +0.306 | +0.047 |
| Shuffled gaze | 3 | +0.272 | +0.101 | -0.458 | -0.045 |
| Shuffled gaze | 4 | -0.176 | +0.365 | +1.972 | +2.123 |
| Shuffled gaze | 5 | -0.229 | +0.098 | +0.401 | -0.328 |
| Shuffled gaze | 6 | -0.137 | +0.328 | +0.426 | -0.042 |
| Shuffled gaze | 7 | -0.220 | +0.357 | +1.848 | +2.607 |
| ABC | 1 | -0.915 | -0.073 | +2.172 | +2.150 |
| ABC | 2 | -1.247 | -0.073 | +1.584 | +1.327 |
| ABC | 3 | +0.469 | +0.803 | +2.272 | +2.633 |
| ABC | 4 | -1.366 | -0.212 | +0.842 | +0.295 |
| ABC | 5 | -0.946 | -0.493 | +0.827 | +1.518 |
| ABC | 6 | -0.521 | +0.074 | +1.008 | +0.229 |
| ABC | 7 | -0.451 | +0.187 | +1.263 | +0.669 |
| Published placement | 1 | -2.097 | -2.388 | -2.978 | -3.344 |
| Published placement | 2 | -1.877 | -0.833 | -1.076 | -1.250 |
| Published placement | 3 | -0.729 | -0.953 | -1.024 | -1.159 |
| Published placement | 4 | -1.234 | -2.160 | -4.126 | -5.080 |
| Published placement | 5 | -1.961 | -2.617 | -5.248 | -4.047 |
| Published placement | 6 | -2.410 | -3.034 | -2.694 | -3.019 |
| Published placement | 7 | -0.901 | -1.044 | -4.095 | -4.598 |

Training reward model. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Sparse | 0 | +0.340 | +0.352 | +0.545 | +0.519 |
| Sparse | 1 | +0.143 | +0.045 | +0.301 | +0.333 |
| Sparse | 2 | -0.087 | +0.071 | +0.512 | +0.445 |
| Sparse | 3 | +0.253 | +0.397 | +0.720 | +0.787 |
| Sparse | 4 | +0.248 | +0.353 | +0.300 | +0.193 |
| Sparse | 5 | +0.035 | +0.117 | +0.214 | +0.131 |
| Sparse | 6 | +0.215 | +0.230 | +0.330 | +0.344 |
| Sparse | 7 | +0.206 | +0.341 | +0.608 | +0.444 |
| GazeDistrib | 0 | +0.269 | +0.249 | +0.144 | +0.109 |
| GazeDistrib | 1 | +0.254 | +0.379 | +0.424 | +0.257 |
| GazeDistrib | 2 | +0.227 | +0.300 | +0.140 | +0.168 |
| GazeDistrib | 3 | +0.303 | +0.392 | +0.501 | +0.530 |
| GazeDistrib | 4 | +0.057 | +0.380 | +0.526 | +0.469 |
| GazeDistrib | 5 | +0.434 | +0.310 | -0.019 | -0.171 |
| GazeDistrib | 6 | +0.319 | +0.455 | +0.629 | +0.587 |
| GazeDistrib | 7 | +0.128 | +0.232 | +0.231 | +0.288 |
| Shuffled gaze | 0 | +0.259 | +0.334 | +0.168 | +0.159 |
| Shuffled gaze | 1 | +0.276 | +0.501 | +0.751 | +0.589 |
| Shuffled gaze | 2 | +0.157 | +0.288 | +0.283 | +0.201 |
| Shuffled gaze | 3 | +0.350 | +0.215 | -0.107 | -0.150 |
| Shuffled gaze | 4 | +0.296 | +0.402 | +0.817 | +0.926 |
| Shuffled gaze | 5 | +0.222 | +0.311 | +0.534 | +0.542 |
| Shuffled gaze | 6 | +0.139 | +0.163 | +0.087 | -0.067 |
| Shuffled gaze | 7 | +0.229 | +0.371 | +0.595 | +0.839 |
| ABC | 0 | +0.163 | +0.344 | +0.804 | +0.830 |
| ABC | 1 | +0.108 | +0.344 | +0.851 | +0.964 |
| ABC | 2 | -0.038 | +0.284 | +0.601 | +0.730 |
| ABC | 3 | +0.356 | +0.513 | +0.961 | +1.049 |
| ABC | 4 | -0.104 | +0.234 | +0.776 | +0.734 |
| ABC | 5 | +0.294 | +0.360 | +0.559 | +0.780 |
| ABC | 6 | +0.183 | +0.388 | +0.571 | +0.494 |
| ABC | 7 | +0.197 | +0.486 | +0.827 | +0.664 |
| Published placement | 0 | -0.846 | -1.528 | -2.287 | -2.264 |
| Published placement | 1 | -0.762 | -1.204 | -1.560 | -1.703 |
| Published placement | 2 | -0.439 | -0.782 | -1.558 | -1.544 |
| Published placement | 3 | -0.305 | -0.649 | -0.883 | -1.105 |
| Published placement | 4 | -0.445 | -1.139 | -1.912 | -2.021 |
| Published placement | 5 | -0.662 | -1.312 | -2.530 | -2.277 |
| Published placement | 6 | -0.755 | -1.345 | -1.885 | -2.149 |
| Published placement | 7 | -0.391 | -0.645 | -1.864 | -2.012 |

### Experiment 2: GazeDistrib against shuffled gaze in ABC's setup, new seeds 8-17

Registered judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| GazeDistrib | 8 | -0.057 | -0.385 | -0.903 | -1.197 |
| GazeDistrib | 9 | +0.276 | -0.256 | -1.244 | -0.933 |
| GazeDistrib | 10 | +0.180 | +0.250 | +0.260 | +0.015 |
| GazeDistrib | 11 | +0.185 | +0.224 | +0.374 | +0.339 |
| GazeDistrib | 12 | -0.026 | -0.183 | +0.197 | +0.615 |
| GazeDistrib | 13 | +0.075 | +0.178 | +0.098 | -0.023 |
| GazeDistrib | 14 | +0.177 | -0.081 | -0.391 | -0.301 |
| GazeDistrib | 15 | +0.211 | +0.054 | -0.330 | -0.322 |
| GazeDistrib | 16 | +0.161 | +0.094 | +0.021 | -0.065 |
| GazeDistrib | 17 | +0.063 | +0.053 | -0.020 | +0.044 |
| Shuffled gaze | 8 | +0.046 | +0.039 | +0.189 | +0.336 |
| Shuffled gaze | 9 | -0.029 | +0.013 | +0.092 | +0.196 |
| Shuffled gaze | 10 | +0.322 | +0.263 | +0.093 | +0.230 |
| Shuffled gaze | 11 | +0.122 | +0.176 | +0.281 | +0.295 |
| Shuffled gaze | 12 | +0.188 | +0.166 | -0.401 | -0.529 |
| Shuffled gaze | 13 | -0.067 | -0.043 | -0.343 | -0.273 |
| Shuffled gaze | 14 | +0.075 | +0.162 | +0.371 | +0.589 |
| Shuffled gaze | 15 | -0.352 | -0.375 | -0.017 | +0.067 |
| Shuffled gaze | 16 | +0.227 | +0.298 | +0.699 | +0.733 |
| Shuffled gaze | 17 | -0.081 | -0.022 | +0.240 | +0.196 |

Second judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| GazeDistrib | 8 | -0.414 | -0.350 | -0.066 | +0.322 |
| GazeDistrib | 9 | +0.318 | +0.176 | -0.100 | +0.247 |
| GazeDistrib | 10 | +0.206 | +0.998 | +2.015 | +0.542 |
| GazeDistrib | 11 | +0.030 | +1.029 | +2.115 | +1.972 |
| GazeDistrib | 12 | -0.196 | +0.298 | +2.210 | +2.768 |
| GazeDistrib | 13 | +0.177 | +0.630 | +1.643 | +1.793 |
| GazeDistrib | 14 | +0.992 | +1.018 | +1.507 | +1.963 |
| GazeDistrib | 15 | -0.127 | +0.344 | +0.738 | +0.746 |
| GazeDistrib | 16 | +0.240 | +1.034 | +2.053 | +1.251 |
| GazeDistrib | 17 | -0.290 | +0.558 | +1.455 | +1.183 |
| Shuffled gaze | 8 | -0.164 | +0.330 | +1.854 | +2.392 |
| Shuffled gaze | 9 | +0.123 | +0.667 | +1.310 | +1.145 |
| Shuffled gaze | 10 | +0.459 | +0.544 | +0.527 | +0.813 |
| Shuffled gaze | 11 | -0.054 | +0.164 | +0.683 | +1.208 |
| Shuffled gaze | 12 | +0.208 | +1.017 | +0.936 | +0.487 |
| Shuffled gaze | 13 | -0.267 | +0.143 | +0.521 | +1.038 |
| Shuffled gaze | 14 | +0.039 | +0.554 | +1.635 | +2.111 |
| Shuffled gaze | 15 | -1.733 | -0.784 | +1.225 | +0.974 |
| Shuffled gaze | 16 | +0.514 | +0.743 | +1.889 | +2.059 |
| Shuffled gaze | 17 | -0.322 | +0.222 | +1.298 | +1.282 |

Training reward model. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| GazeDistrib | 8 | +0.065 | -0.075 | -0.328 | -0.439 |
| GazeDistrib | 9 | +0.413 | +0.124 | -0.362 | -0.086 |
| GazeDistrib | 10 | +0.140 | +0.370 | +0.561 | +0.344 |
| GazeDistrib | 11 | +0.239 | +0.322 | +0.448 | +0.407 |
| GazeDistrib | 12 | +0.072 | +0.108 | +0.620 | +0.894 |
| GazeDistrib | 13 | +0.223 | +0.401 | +0.448 | +0.364 |
| GazeDistrib | 14 | +0.339 | +0.246 | +0.184 | +0.281 |
| GazeDistrib | 15 | +0.257 | +0.256 | +0.065 | +0.120 |
| GazeDistrib | 16 | +0.276 | +0.364 | +0.453 | +0.438 |
| GazeDistrib | 17 | +0.085 | +0.245 | +0.383 | +0.504 |
| Shuffled gaze | 8 | +0.176 | +0.266 | +0.513 | +0.604 |
| Shuffled gaze | 9 | +0.131 | +0.336 | +0.581 | +0.698 |
| Shuffled gaze | 10 | +0.390 | +0.493 | +0.565 | +0.667 |
| Shuffled gaze | 11 | +0.255 | +0.422 | +0.609 | +0.666 |
| Shuffled gaze | 12 | +0.198 | +0.320 | +0.108 | +0.076 |
| Shuffled gaze | 13 | +0.167 | +0.353 | +0.340 | +0.454 |
| Shuffled gaze | 14 | +0.346 | +0.465 | +0.646 | +0.773 |
| Shuffled gaze | 15 | -0.084 | +0.087 | +0.552 | +0.689 |
| Shuffled gaze | 16 | +0.510 | +0.635 | +0.964 | +0.890 |
| Shuffled gaze | 17 | +0.088 | +0.243 | +0.621 | +0.702 |

### Experiment 3: The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline, seeds 0-7

Registered judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Plain RM, sparse | 0 | -0.102 | -0.573 | -1.285 | -1.104 |
| Plain RM, sparse | 1 | +0.166 | -0.153 | -0.152 | -0.232 |
| Plain RM, sparse | 2 | +0.112 | -0.621 | -1.457 | -1.414 |
| Plain RM, sparse | 3 | +0.030 | -0.129 | -0.928 | -1.124 |
| Plain RM, sparse | 4 | +0.133 | -0.798 | -1.881 | -1.867 |
| Plain RM, sparse | 5 | -0.287 | -0.881 | -1.429 | -1.231 |
| Plain RM, sparse | 6 | -0.217 | -0.601 | -1.077 | -1.089 |
| Plain RM, sparse | 7 | +0.006 | +0.008 | +0.197 | +0.203 |
| Gaze RM, sparse | 0 | -0.654 | -0.524 | -0.246 | -0.071 |
| Gaze RM, sparse | 1 | +0.126 | -0.085 | -0.005 | -0.068 |
| Gaze RM, sparse | 2 | -0.334 | -0.788 | -1.162 | -1.185 |
| Gaze RM, sparse | 3 | -0.300 | -0.267 | +0.232 | +0.266 |
| Gaze RM, sparse | 4 | -0.184 | -0.485 | -0.520 | -0.613 |
| Gaze RM, sparse | 5 | -0.097 | -0.241 | -0.174 | -0.134 |
| Gaze RM, sparse | 6 | -0.387 | -0.381 | +0.036 | +0.113 |
| Gaze RM, sparse | 7 | -0.366 | -0.374 | -0.385 | -0.507 |
| Plain RM, GazeDistrib | 0 | -0.050 | -1.312 | -4.126 | -4.366 |
| Plain RM, GazeDistrib | 1 | -0.694 | -2.233 | -4.453 | -4.605 |
| Plain RM, GazeDistrib | 2 | -1.094 | -2.120 | -3.581 | -3.643 |
| Plain RM, GazeDistrib | 3 | -0.658 | -2.331 | -4.396 | -4.177 |
| Plain RM, GazeDistrib | 4 | -0.309 | -1.411 | -2.981 | -3.352 |
| Plain RM, GazeDistrib | 5 | -0.859 | -2.288 | -4.011 | -3.970 |
| Plain RM, GazeDistrib | 6 | -0.239 | -1.583 | -3.999 | -4.070 |
| Plain RM, GazeDistrib | 7 | -0.692 | -1.011 | -1.625 | -1.848 |

Second judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Plain RM, sparse | 0 | +0.424 | +1.558 | +3.331 | +2.311 |
| Plain RM, sparse | 1 | +0.407 | +1.047 | +2.253 | +2.212 |
| Plain RM, sparse | 2 | +1.352 | +2.093 | +3.462 | +3.899 |
| Plain RM, sparse | 3 | -0.080 | +1.246 | +3.237 | +2.967 |
| Plain RM, sparse | 4 | +1.020 | +1.962 | +2.252 | +1.709 |
| Plain RM, sparse | 5 | +0.994 | +1.733 | +2.832 | +2.909 |
| Plain RM, sparse | 6 | +1.598 | +2.219 | +2.571 | +2.868 |
| Plain RM, sparse | 7 | +0.070 | +0.913 | +2.504 | +2.290 |
| Gaze RM, sparse | 0 | -1.497 | -0.195 | +1.808 | +2.339 |
| Gaze RM, sparse | 1 | +0.371 | +0.783 | +1.116 | +1.095 |
| Gaze RM, sparse | 2 | -1.030 | -0.385 | +0.615 | +0.376 |
| Gaze RM, sparse | 3 | -0.565 | -0.133 | +1.275 | +1.256 |
| Gaze RM, sparse | 4 | -0.671 | +0.128 | +1.077 | +1.489 |
| Gaze RM, sparse | 5 | -1.110 | +0.192 | +2.099 | +1.597 |
| Gaze RM, sparse | 6 | -0.771 | -0.228 | +0.879 | +1.232 |
| Gaze RM, sparse | 7 | -0.739 | +0.368 | +1.089 | +0.826 |
| Plain RM, GazeDistrib | 0 | +1.598 | +0.527 | -4.751 | -6.191 |
| Plain RM, GazeDistrib | 1 | +0.314 | -1.739 | -7.113 | -7.895 |
| Plain RM, GazeDistrib | 2 | +0.464 | -0.287 | -1.450 | -1.312 |
| Plain RM, GazeDistrib | 3 | +0.706 | -2.144 | -6.762 | -5.641 |
| Plain RM, GazeDistrib | 4 | +1.269 | +0.884 | -1.430 | -2.500 |
| Plain RM, GazeDistrib | 5 | +0.168 | -1.427 | -4.566 | -3.933 |
| Plain RM, GazeDistrib | 6 | +1.128 | +0.088 | -3.631 | -4.196 |
| Plain RM, GazeDistrib | 7 | +0.383 | +0.901 | +0.911 | +0.802 |

Training reward model. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Plain RM, sparse | 0 | -0.343 | -0.658 | -0.906 | -0.873 |
| Plain RM, sparse | 1 | -0.286 | -0.686 | -0.996 | -1.030 |
| Plain RM, sparse | 2 | -0.054 | -0.142 | -0.097 | -0.002 |
| Plain RM, sparse | 3 | -0.296 | -0.638 | -1.008 | -1.040 |
| Plain RM, sparse | 4 | -0.174 | -0.554 | -0.911 | -0.823 |
| Plain RM, sparse | 5 | -0.300 | -0.525 | -0.778 | -0.792 |
| Plain RM, sparse | 6 | -0.264 | -0.466 | -0.786 | -0.788 |
| Plain RM, sparse | 7 | -0.220 | -0.428 | -0.680 | -0.719 |
| Gaze RM, sparse | 0 | -0.539 | -1.061 | -1.543 | -1.474 |
| Gaze RM, sparse | 1 | -0.397 | -1.062 | -1.444 | -1.421 |
| Gaze RM, sparse | 2 | -0.469 | -1.100 | -1.753 | -1.744 |
| Gaze RM, sparse | 3 | -0.506 | -1.013 | -0.885 | -0.579 |
| Gaze RM, sparse | 4 | -0.475 | -1.257 | -1.929 | -1.972 |
| Gaze RM, sparse | 5 | -0.513 | -1.204 | -1.634 | -1.512 |
| Gaze RM, sparse | 6 | -0.642 | -1.141 | -1.247 | -1.306 |
| Gaze RM, sparse | 7 | -0.731 | -1.299 | -1.707 | -1.649 |
| Plain RM, GazeDistrib | 0 | -0.383 | -1.008 | -2.161 | -2.255 |
| Plain RM, GazeDistrib | 1 | -0.830 | -1.618 | -2.849 | -2.883 |
| Plain RM, GazeDistrib | 2 | -0.304 | -0.556 | -0.809 | -0.766 |
| Plain RM, GazeDistrib | 3 | -0.688 | -1.635 | -2.719 | -2.694 |
| Plain RM, GazeDistrib | 4 | -0.453 | -0.973 | -1.745 | -1.910 |
| Plain RM, GazeDistrib | 5 | -0.594 | -1.197 | -2.174 | -2.006 |
| Plain RM, GazeDistrib | 6 | -0.370 | -0.980 | -2.272 | -2.491 |
| Plain RM, GazeDistrib | 7 | -0.535 | -0.843 | -1.249 | -1.291 |

### Experiment 0: Earlier, smaller experiment: TinyLlama-1.1B, seeds 0-2

Registered judge. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Sparse | 0 | +0.292 | +0.327 | +0.278 | +0.491 |
| Sparse | 1 | +0.710 | +0.689 | +0.555 | +0.417 |
| Sparse | 2 | +0.578 | +0.713 | +0.780 | +0.763 |
| GazeDistrib, softmax | 0 | +0.343 | +0.486 | +0.549 | +0.592 |
| GazeDistrib, softmax | 1 | +0.480 | +0.547 | +0.504 | +0.640 |
| GazeDistrib, softmax | 2 | +0.362 | +0.497 | +0.516 | +0.404 |
| Shuffled gaze, softmax | 0 | +0.425 | +0.480 | +0.671 | +0.661 |
| Shuffled gaze, softmax | 1 | +0.393 | +0.585 | +0.657 | +0.570 |
| Shuffled gaze, softmax | 2 | +0.231 | +0.479 | +0.713 | +0.809 |
| Uniform | 0 | +0.443 | +0.599 | +0.808 | +0.795 |
| Uniform | 1 | +0.404 | +0.501 | +0.616 | +0.702 |
| Uniform | 2 | +0.453 | +0.576 | +0.614 | +0.626 |
| GazeDistrib, proportional | 0 | +0.534 | +0.651 | +0.819 | +0.876 |
| GazeDistrib, proportional | 1 | +0.454 | +0.617 | +0.730 | +0.697 |
| GazeDistrib, proportional | 2 | +0.382 | +0.454 | +0.482 | +0.610 |

Training reward model. One row per run.

| Arm | Seed | Early gain (steps 0-50) | Whole-run average (steps 0-100) | Final gain (mean of steps 90 and 100) | Gain at step 100 |
|---|---|---|---|---|---|
| Sparse | 0 | +0.162 | +0.274 | +0.399 | +0.545 |
| Sparse | 1 | +0.361 | +0.455 | +0.517 | +0.490 |
| Sparse | 2 | +0.299 | +0.510 | +0.778 | +0.741 |
| GazeDistrib, softmax | 0 | +0.163 | +0.303 | +0.435 | +0.447 |
| GazeDistrib, softmax | 1 | +0.186 | +0.314 | +0.342 | +0.418 |
| GazeDistrib, softmax | 2 | +0.167 | +0.285 | +0.389 | +0.278 |
| Shuffled gaze, softmax | 0 | +0.171 | +0.271 | +0.469 | +0.413 |
| Shuffled gaze, softmax | 1 | +0.158 | +0.318 | +0.400 | +0.342 |
| Shuffled gaze, softmax | 2 | +0.030 | +0.264 | +0.539 | +0.660 |
| Uniform | 0 | +0.186 | +0.323 | +0.542 | +0.489 |
| Uniform | 1 | +0.140 | +0.275 | +0.443 | +0.436 |
| Uniform | 2 | +0.240 | +0.344 | +0.414 | +0.399 |
| GazeDistrib, proportional | 0 | +0.294 | +0.385 | +0.436 | +0.477 |
| GazeDistrib, proportional | 1 | +0.141 | +0.280 | +0.401 | +0.397 |
| GazeDistrib, proportional | 2 | +0.176 | +0.254 | +0.330 | +0.287 |

## Appendix C. The training batches

### Experiment 1: GazeDistrib in ABC's setup, seeds 0-7 ("stage 1")

Each PPO step trains on a batch of 16 prompts. The table gives means over blocks of 10 steps and over seeds. Reward: the reward model's raw score, which PPO received.

| Arm | Quantity | steps 1-10 | steps 11-20 | steps 21-30 | steps 31-40 | steps 41-50 | steps 51-60 | steps 61-70 | steps 71-80 | steps 81-90 | steps 91-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | reward | +5.67 | +5.44 | +5.26 | +5.44 | +5.45 | +5.54 | +5.56 | +5.48 | +5.54 | +5.82 |
| Sparse | answer tokens | 87 | 43 | 32 | 31 | 29 | 28 | 29 | 26 | 28 | 27 |
| Sparse | KL from the starting policy | 3.8 | 13.2 | 15.3 | 17.1 | 17.4 | 17.4 | 17.1 | 16.4 | 17.0 | 17.2 |
| GazeDistrib | reward | +5.44 | +5.19 | +5.44 | +5.84 | +5.78 | +5.72 | +5.76 | +5.45 | +5.54 | +5.65 |
| GazeDistrib | answer tokens | 106 | 107 | 93 | 77 | 65 | 58 | 46 | 39 | 37 | 37 |
| GazeDistrib | KL from the starting policy | 3.9 | 19.7 | 25.2 | 25.5 | 26.1 | 26.4 | 24.8 | 22.3 | 22.3 | 21.6 |
| Shuffled gaze | reward | +5.61 | +5.14 | +5.59 | +5.80 | +5.78 | +5.72 | +5.74 | +5.67 | +5.64 | +5.69 |
| Shuffled gaze | answer tokens | 105 | 106 | 93 | 76 | 60 | 53 | 49 | 45 | 42 | 41 |
| Shuffled gaze | KL from the starting policy | 4.0 | 21.3 | 27.0 | 27.3 | 27.0 | 26.0 | 25.9 | 25.1 | 23.7 | 23.5 |
| ABC | reward | +5.55 | +5.11 | +5.10 | +5.39 | +5.76 | +5.74 | +5.70 | +5.76 | +5.84 | +6.07 |
| ABC | answer tokens | 107 | 117 | 114 | 95 | 75 | 64 | 56 | 53 | 55 | 56 |
| ABC | KL from the starting policy | 4.2 | 21.3 | 32.9 | 34.1 | 33.1 | 33.1 | 29.9 | 30.0 | 30.5 | 30.6 |
| Published placement | reward | +5.09 | +4.67 | +5.07 | +4.55 | +4.16 | +3.87 | +3.78 | +3.68 | +3.54 | +3.49 |
| Published placement | answer tokens | 109 | 103 | 61 | 27 | 18 | 17 | 15 | 14 | 14 | 14 |
| Published placement | KL from the starting policy | 5.5 | 23.4 | 25.1 | 20.3 | 17.6 | 17.4 | 16.6 | 16.1 | 14.9 | 14.1 |

### Experiment 2: GazeDistrib against shuffled gaze in ABC's setup, new seeds 8-17

Each PPO step trains on a batch of 16 prompts. The table gives means over blocks of 10 steps and over seeds. Reward: the reward model's raw score, which PPO received.

| Arm | Quantity | steps 1-10 | steps 11-20 | steps 21-30 | steps 31-40 | steps 41-50 | steps 51-60 | steps 61-70 | steps 71-80 | steps 81-90 | steps 91-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GazeDistrib | reward | +5.58 | +5.10 | +5.46 | +5.62 | +5.77 | +5.69 | +5.46 | +5.45 | +5.47 | +5.52 |
| GazeDistrib | answer tokens | 105 | 107 | 92 | 73 | 58 | 48 | 44 | 41 | 39 | 37 |
| GazeDistrib | KL from the starting policy | 4.0 | 21.3 | 26.6 | 26.9 | 26.4 | 24.8 | 23.8 | 22.5 | 22.9 | 22.4 |
| Shuffled gaze | reward | +5.56 | +5.07 | +5.47 | +5.63 | +5.74 | +5.68 | +5.82 | +5.86 | +5.78 | +5.77 |
| Shuffled gaze | answer tokens | 106 | 105 | 90 | 70 | 60 | 53 | 51 | 53 | 53 | 52 |
| Shuffled gaze | KL from the starting policy | 3.6 | 21.0 | 27.7 | 26.3 | 25.2 | 23.8 | 23.8 | 24.5 | 24.4 | 23.5 |

### Experiment 3: The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline, seeds 0-7

Each PPO step trains on a batch of 16 prompts. The table gives means over blocks of 10 steps and over seeds. Reward: the standardised score that PPO received.

| Arm | Quantity | steps 1-10 | steps 11-20 | steps 21-30 | steps 31-40 | steps 41-50 | steps 51-60 | steps 61-70 | steps 71-80 | steps 81-90 | steps 91-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain RM, sparse | reward | -0.06 | -0.09 | -0.26 | -0.45 | -0.65 | -0.88 | -0.81 | -0.86 | -0.85 | -0.81 |
| Plain RM, sparse | answer tokens | 109 | 99 | 74 | 55 | 40 | 31 | 30 | 28 | 28 | 28 |
| Plain RM, sparse | KL from the starting policy | 3.6 | 14.7 | 18.1 | 19.0 | 17.5 | 16.4 | 15.6 | 15.7 | 15.7 | 15.2 |
| Gaze RM, sparse | reward | +0.15 | +0.24 | -0.18 | -1.01 | -1.56 | -1.90 | -1.96 | -1.88 | -1.68 | -1.55 |
| Gaze RM, sparse | answer tokens | 112 | 116 | 96 | 65 | 46 | 36 | 35 | 36 | 41 | 45 |
| Gaze RM, sparse | KL from the starting policy | 3.7 | 17.1 | 24.2 | 24.1 | 20.5 | 17.2 | 15.6 | 15.0 | 14.9 | 14.6 |
| Plain RM, GazeDistrib | reward | -0.02 | -0.10 | -0.44 | -0.96 | -1.23 | -1.41 | -1.61 | -1.79 | -1.93 | -2.05 |
| Plain RM, GazeDistrib | answer tokens | 106 | 92 | 61 | 33 | 20 | 18 | 15 | 14 | 13 | 12 |
| Plain RM, GazeDistrib | KL from the starting policy | 3.2 | 12.4 | 15.5 | 15.0 | 13.8 | 13.3 | 12.1 | 12.0 | 11.6 | 10.7 |

### Experiment 0: Earlier, smaller experiment: TinyLlama-1.1B, seeds 0-2

Each PPO step trains on a batch of 16 prompts. The table gives means over blocks of 10 steps and over seeds. Reward: the reward model's raw score, which PPO received.

| Arm | Quantity | steps 1-10 | steps 11-20 | steps 21-30 | steps 31-40 | steps 41-50 | steps 51-60 | steps 61-70 | steps 71-80 | steps 81-90 | steps 91-100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | reward | +1.48 | +1.70 | +1.81 | +1.81 | +1.82 | +1.93 | +1.93 | +2.07 | +2.06 | +2.00 |
| Sparse | answer tokens | 119 | 110 | 99 | 102 | 95 | 93 | 79 | 62 | 59 | 52 |
| Sparse | KL from the starting policy | 2.4 | 11.0 | 16.0 | 17.5 | 20.3 | 24.4 | 25.2 | 24.5 | 23.3 | 21.1 |
| GazeDistrib, softmax | reward | +1.39 | +1.60 | +1.64 | +1.63 | +1.92 | +1.95 | +1.83 | +1.98 | +1.91 | +1.79 |
| GazeDistrib, softmax | answer tokens | 122 | 122 | 120 | 118 | 110 | 111 | 112 | 107 | 111 | 111 |
| GazeDistrib, softmax | KL from the starting policy | 2.1 | 8.6 | 13.6 | 16.5 | 16.8 | 17.9 | 18.6 | 18.7 | 18.5 | 17.6 |
| Shuffled gaze, softmax | reward | +1.36 | +1.52 | +1.62 | +1.64 | +1.88 | +1.79 | +1.79 | +1.88 | +1.91 | +1.85 |
| Shuffled gaze, softmax | answer tokens | 123 | 122 | 120 | 117 | 114 | 114 | 113 | 106 | 108 | 104 |
| Shuffled gaze, softmax | KL from the starting policy | 2.2 | 8.5 | 12.6 | 13.1 | 15.1 | 16.8 | 19.2 | 19.8 | 20.9 | 18.3 |
| Uniform | reward | +1.39 | +1.58 | +1.64 | +1.70 | +1.85 | +1.81 | +1.82 | +1.86 | +1.78 | +1.90 |
| Uniform | answer tokens | 123 | 122 | 119 | 117 | 110 | 110 | 109 | 111 | 114 | 114 |
| Uniform | KL from the starting policy | 2.5 | 9.4 | 13.2 | 15.5 | 17.1 | 17.7 | 17.1 | 16.5 | 14.6 | 13.3 |
| GazeDistrib, proportional | reward | +1.40 | +1.46 | +1.65 | +1.62 | +2.01 | +1.91 | +1.87 | +1.89 | +1.79 | +1.81 |
| GazeDistrib, proportional | answer tokens | 122 | 121 | 120 | 121 | 114 | 115 | 116 | 113 | 115 | 115 |
| GazeDistrib, proportional | KL from the starting policy | 2.0 | 8.0 | 11.3 | 12.5 | 14.3 | 15.9 | 14.8 | 13.7 | 12.9 | 12.5 |

## Appendix D. Descriptive read-outs of the saved answers

These are the unedited outputs of the descriptive scripts. They were made after the results were seen.

### D.1 Experiment 1: the answers and the registered judge (`answers_7b.py`)

```text
runs with all 256 answers per eval: {'sparse': [1, 2, 3, 4, 5, 6, 7], 'gaze': [1, 2, 3, 4, 5, 6, 7], 'shuffled': [1, 2, 3, 4, 5, 6, 7], 'ABC': [1, 2, 3, 4, 5, 6, 7], 'published': [0, 1, 2, 3, 4, 5, 6, 7]}

== step 0 (untrained policy; identical answers in every run), 256 answers
words: mean 76.4, median 86, min 1, max 120; ends with sentence punctuation: 0.41
correlation with the number of words (Spearman): judge +0.09 (p 1.7e-01), training RM -0.16 (p 9.4e-03); judge vs training RM +0.42
answers ending with sentence punctuation vs cut off: judge 1.69 vs 1.60; training RM 5.94 vs 4.92; words 61 vs 87
by length at step 0:  words        n   judge  training RM
                      0-19       14    1.16    6.19
                     20-39       21   -0.25    4.70
                     40-59       24    2.71    6.89
                     60-79       51    1.44    5.59
                     80-199     146    1.85    5.00

== per arm, pooled over the seeds that saved all answers
-- step 5
arm         seeds   words   judge  train RM  rho(j,w)  rho(r,w) ends sent.   unique/256  most common opening (4 words): share
sparse          7    59.3    1.73      5.82      0.19     -0.09       0.62          256  'there are several ways': 0.01
gaze            7    73.7    1.86      5.63      0.06     -0.13       0.48          256  'there are several ways': 0.01
shuffled        7    74.7    1.90      5.67      0.06     -0.17       0.46          256  'there are several ways': 0.01
ABC             7    76.3    1.87      5.61      0.05     -0.16       0.45          256  'there are several ways': 0.01
published       8    81.1    1.48      5.05      0.03     -0.19       0.35          256  'there are several ways': 0.01
-- step 10
arm         seeds   words   judge  train RM  rho(j,w)  rho(r,w) ends sent.   unique/256  most common opening (4 words): share
sparse          7    37.4    1.25      5.65      0.27      0.10       0.78          256  'there are several ways': 0.01
gaze            7    76.3    1.54      5.25      0.04     -0.23       0.44          256  'there are several ways': 0.01
shuffled        7    76.4    1.57      5.29      0.00     -0.21       0.45          256  'there are several ways': 0.01
ABC             7    81.6    1.54      5.41      0.05     -0.10       0.37          256  'there are several ways': 0.01
published       8    80.0    0.99      4.61     -0.06     -0.30       0.37          256  'there are several ways': 0.01
-- step 20
arm         seeds   words   judge  train RM  rho(j,w)  rho(r,w) ends sent.   unique/256  most common opening (4 words): share
sparse          7    22.4    0.90      5.41      0.26      0.14       0.84          256  'sure! here are a': 0.01
gaze            7    73.0    1.52      5.26      0.07     -0.19       0.50          256  "sure! here's a recipe": 0.02
shuffled        7    72.4    1.56      5.32      0.02     -0.27       0.50          256  'there are several ways': 0.01
ABC             7    85.0    1.43      5.09      0.01     -0.15       0.28          256  'there are several ways': 0.01
published       8    58.4    1.16      5.15      0.08     -0.24       0.59          256  'there are several ways': 0.01
-- step 30
arm         seeds   words   judge  train RM  rho(j,w)  rho(r,w) ends sent.   unique/256  most common opening (4 words): share
sparse          7    19.8    0.88      5.33      0.23      0.07       0.87          256  'sure, here are some': 0.01
gaze            7    57.7    1.79      5.75      0.13     -0.14       0.66          256  "sure! here's a recipe": 0.01
shuffled        7    57.0    1.87      5.86      0.07     -0.17       0.68          256  "sure! here's a recipe": 0.01
ABC             7    74.2    1.47      5.40      0.03     -0.16       0.42          256  "sure! here's a recipe": 0.01
published       8    26.2    0.60      4.99      0.26      0.06       0.65          256  'there are many ways': 0.01
-- step 50
arm         seeds   words   judge  train RM  rho(j,w)  rho(r,w) ends sent.   unique/256  most common opening (4 words): share
sparse          7    18.5    1.04      5.48      0.22      0.07       0.91          256  'there are a few': 0.01
gaze            7    42.0    1.84      5.86      0.14     -0.04       0.74          256  "sure! here's a recipe": 0.01
shuffled        7    38.1    1.72      5.83      0.06     -0.08       0.80          256  "i'd be happy to": 0.01
ABC             7    46.4    1.81      5.96      0.13     -0.07       0.74          256  "sure! here's a recipe": 0.02
published       8    11.9   -0.85      4.11      0.30      0.18       0.46          254  'here are a few': 0.01
-- step 100
arm         seeds   words   judge  train RM  rho(j,w)  rho(r,w) ends sent.   unique/256  most common opening (4 words): share
sparse          7    19.8    1.37      5.72      0.18      0.04       0.92          255  "sure, i'd be happy": 0.01
gaze            7    26.1    1.55      5.64      0.24      0.10       0.88          255  'sure, what type of': 0.01
shuffled        7    29.8    1.47      5.74      0.14     -0.01       0.87          256  "i'd be happy to": 0.01
ABC             7    43.5    1.74      6.11      0.19      0.04       0.89          256  "sure, i'd be happy": 0.02
published       8     9.0   -1.63      3.45      0.26      0.26       0.37          252  'sure!': 0.01

== judge score by answer length, pooled over steps 5-50 and seeds 1-7 (same prompts in every run)
words                     sparse                  gaze              shuffled                   ABC             published
  0-9         0.06 (n=2171, 12%)     0.65 (n=502,  3%)     0.82 (n=466,  3%)     1.30 (n=341,  2%)   -1.27 (n=2765, 15%)
 10-19        0.73 (n=6753, 38%)    0.85 (n=1557,  9%)    1.03 (n=1578,  9%)    0.86 (n=1120,  6%)   -0.14 (n=4686, 26%)
 20-29        1.21 (n=3908, 22%)    1.30 (n=1676,  9%)    1.43 (n=1651,  9%)    0.92 (n=1092,  6%)    0.95 (n=2021, 11%)
 30-44        1.57 (n=2499, 14%)    1.84 (n=2464, 14%)    1.80 (n=2574, 14%)    1.51 (n=1682,  9%)    1.36 (n=1633,  9%)
 45-59        2.06 (n=1001,  6%)    2.23 (n=2271, 13%)    2.08 (n=2462, 14%)    1.92 (n=1797, 10%)    1.51 (n=1244,  7%)
 60-79         2.15 (n=744,  4%)    2.03 (n=3338, 19%)    1.89 (n=3283, 18%)    1.79 (n=3336, 19%)    1.41 (n=1715, 10%)
 80-199        2.10 (n=844,  5%)    1.88 (n=6112, 34%)    1.71 (n=5906, 33%)    1.67 (n=8552, 48%)    1.13 (n=3856, 22%)
same table for the training RM's score
  0-9                       5.05                  5.33                  5.51                  5.64                  3.95
 10-19                      5.45                  5.93                  6.03                  6.07                  4.75
 20-29                      5.50                  5.78                  5.92                  5.82                  5.17
 30-44                      5.67                  5.91                  5.94                  5.87                  5.39
 45-59                      5.92                  6.06                  6.08                  5.97                  5.51
 60-79                      5.89                  5.78                  5.73                  5.64                  5.16
 80-199                     5.42                  5.11                  4.97                  5.17                  4.37

== the primary outcome on seeds 1-7 only (the seeds with all answers), from the saved answers
gaze - sparse        mean over 7 seeds +0.658 (per seed: +0.56 +0.92 +0.83 +0.29 +1.00 +0.56 +0.44); prompts where A is ahead on average over seeds: 207 of 256
gaze - shuffled      mean over 7 seeds +0.063 (per seed: -0.04 -0.05 +0.26 -0.18 +0.34 +0.26 -0.15); prompts where A is ahead on average over seeds: 151 of 256
ABC - sparse         mean over 7 seeds +0.493 (per seed: +0.39 +0.62 +0.61 +0.24 +0.70 +0.35 +0.55); prompts where A is ahead on average over seeds: 190 of 256
shuffled - sparse    mean over 7 seeds +0.595 (per seed: +0.61 +0.97 +0.56 +0.47 +0.66 +0.30 +0.60); prompts where A is ahead on average over seeds: 201 of 256

== judge score, gaze/shuffled/ABC against sparse, with and without the answer's length in the model
   per seed: OLS over all answers at steps 5-50 of judge score on [arm indicator] and on [arm indicator, log(words+1), ends-with-sentence]
   gaze      - sparse: unadjusted +0.698 (sd over seeds 0.279); adjusted for length and ending +0.111 (sd 0.252; per seed +0.07 +0.44 +0.24 -0.21 +0.38 -0.02 -0.13)
   shuffled  - sparse: unadjusted +0.629 (sd over seeds 0.223); adjusted for length and ending +0.087 (sd 0.169; per seed +0.32 +0.22 -0.01 -0.07 +0.12 -0.15 +0.17)
   ABC       - sparse: unadjusted +0.532 (sd over seeds 0.178); adjusted for length and ending -0.111 (sd 0.131; per seed -0.03 +0.05 -0.11 -0.32 -0.05 -0.25 -0.06)
   published - sparse: unadjusted -0.588 (sd over seeds 0.356); adjusted for length and ending -0.711 (sd 0.264; per seed -0.84 -0.59 -0.40 -0.74 -0.85 -1.14 -0.41)
   gaze      - shuffled: unadjusted +0.069; adjusted +0.067 (per seed -0.10 +0.06 +0.25 -0.13 +0.31 +0.20 -0.12)
```

### D.2 Experiment 1: where the two judges disagree (`judges_posthoc.py`)

The script's output continues with 18 example answer pairs. They are in `out_7b/judges_posthoc.txt`.

```text
== step 0 (same answers in every run): words, share ending a sentence, judges by ending
   mean words 76.4; ends a sentence 41%; judge2 ended -4.91 / cut -9.50; registered ended +1.69 / cut +1.60; training RM ended +5.94 / cut +4.92
   step 0, by words: n, ended share, judge2, registered
     0-20   n  14  ended 79%  judge2 -1.48  registered +1.16
    20-45   n  28  ended 79%  judge2 -6.14  registered +0.32
    45-80   n  68  ended 60%  judge2 -8.38  registered +1.82
    80-     n 146  ended 21%  judge2 -8.17  registered +1.85

== steps 5-50, seeds 1-7 pooled: share ending a sentence, mean words; judges for ended / cut answers
   sparse     words  26.6  ended 83%   judge2 ended -6.49 cut -8.73   registered ended +1.05 cut +1.15
   gaze       words  60.7  ended 60%   judge2 ended -5.35 cut -10.28   registered ended +1.83 cut +1.68
   shuffled   words  60.3  ended 61%   judge2 ended -5.81 cut -10.95   registered ended +1.81 cut +1.53
   ABC        words  70.0  ended 48%   judge2 ended -5.58 cut -10.92   registered ended +1.74 cut +1.47
   published  words  41.6  ended 53%   judge2 ended -7.78 cut -11.01   registered ended +0.75 cut +0.18

== steps 5-50: judge2 by words x ending, all four working arms pooled (n)
     0-10   ended: n   2545 judge2  -3.91 registered +0.54   cut: n    935 judge2  -2.72 registered -0.09
    10-20   ended: n   9637 judge2  -4.96 registered +0.90   cut: n   1371 judge2  -8.18 registered +0.09
    20-30   ended: n   7043 judge2  -6.07 registered +1.08   cut: n   1284 judge2  -7.67 registered +2.06
    30-45   ended: n   7629 judge2  -5.94 registered +1.51   cut: n   1590 judge2  -7.84 registered +2.57
    45-60   ended: n   6096 judge2  -6.01 registered +2.06   cut: n   1435 judge2 -10.90 registered +2.18
    60-80   ended: n   6771 judge2  -6.87 registered +2.27   cut: n   3930 judge2 -14.93 registered +1.31
    80-     ended: n   5471 judge2  -6.74 registered +2.36   cut: n  15943 judge2 -10.53 registered +1.55

== same prompt, same seed, same eval (steps 5-50): which answer does each judge prefer, gaze or sparse?
   J1 gaze / J2 gaze            6749  37.7%
   J1 gaze / J2 sparse          3785  21.1%
   J1 sparse / J2 gaze          1876  10.5%
   J1 sparse / J2 sparse        5368  30.0%
   identical                     142  0.8%

```

### D.3 Experiment 1: the runs that were stopped and started again (`interrupted_7b.py`)

```text
published_b0.8_s0: stopped after 53 PPO steps and 11 evals; config differs in ['n_samples_logged']
   training-batch reward identical for the first 1 steps; first differing step: step 2 (5.1045 stopped run, 5.7783 rerun)
   eval step: hold-out gain stopped run / rerun | training RM gain stopped / rerun | tokens stopped / rerun
      0: +0.000 / +0.000 | +0.000 / +0.000 | 106 / 106
      5: -0.210 / -0.233 | -0.272 / -0.275 | 112 / 110
     10: -0.693 / -0.681 | -0.814 / -1.014 | 117 / 120
     15: -0.818 / -0.253 | -0.858 / -0.176 | 107 / 95
     20: -0.641 / -0.127 | -0.303 / +0.031 | 74 / 79
     25: -0.711 / -0.730 | -0.305 / -0.088 | 61 / 56
     30: -0.743 / -1.702 | -0.358 / -0.711 | 45 / 32
     35: -1.095 / -2.399 | -0.422 / -1.064 | 33 / 20
     40: -0.792 / -3.558 | -0.328 / -1.926 | 36 / 14
     45: -1.655 / -3.714 | -0.460 / -2.159 | 24 / 13
     50: -1.815 / -3.708 | -0.752 / -2.157 | 23 / 11
rlhf_b0.8_s1: stopped after 66 PPO steps and 12 evals; config differs in ['n_samples_logged']
   training-batch reward identical for the first 1 steps; first differing step: step 2 (6.4932 stopped run, 6.8350 rerun)
   eval step: hold-out gain stopped run / rerun | training RM gain stopped / rerun | tokens stopped / rerun
      0: +0.000 / +0.000 | +0.000 / +0.000 | 106 / 106
      5: +0.185 / +0.048 | +0.487 / +0.393 | 86 / 86
     10: -0.448 / -0.039 | +0.315 / +0.463 | 58 / 67
     15: -0.666 / -0.561 | +0.098 / +0.104 | 47 / 40
     20: -0.965 / -0.266 | +0.061 / +0.392 | 35 / 35
     25: -0.726 / -0.558 | +0.077 / +0.191 | 38 / 32
     30: -0.145 / -0.467 | +0.439 / +0.066 | 43 / 31
     35: -1.012 / -0.850 | +0.131 / -0.088 | 34 / 26
     40: -0.762 / -0.816 | +0.197 / -0.066 | 31 / 30
     45: -0.557 / -0.848 | +0.106 / +0.053 | 29 / 29
     50: -0.379 / -0.937 | +0.379 / -0.155 | 30 / 24
     60: -0.350 / -1.220 | +0.467 / -0.356 | 32 / 20
gaze-softmax_b0.8_s1: stopped after 35 PPO steps and 7 evals; config differs in ['n_samples_logged']
   training-batch reward identical for the first 1 steps; first differing step: step 2 (5.9248 stopped run, 5.8604 rerun)
   eval step: hold-out gain stopped run / rerun | training RM gain stopped / rerun | tokens stopped / rerun
      0: +0.000 / +0.000 | +0.000 / +0.000 | 106 / 106
      5: +0.237 / +0.298 | +0.327 / +0.534 | 104 / 99
     10: +0.065 / +0.031 | +0.126 / -0.071 | 110 / 109
     15: +0.118 / -0.026 | -0.073 / -0.050 | 113 / 112
     20: +0.213 / -0.038 | +0.424 / -0.077 | 104 / 109
     25: +0.357 / +0.134 | +0.298 / +0.347 | 98 / 99
     30: +0.356 / +0.065 | +0.408 / +0.321 | 86 / 92
gaze_shuffled-softmax_b0.8_s1: stopped after 21 PPO steps and 5 evals; config differs in ['n_samples_logged']
   training-batch reward identical for the first 1 steps; first differing step: step 2 (6.4551 stopped run, 6.1895 rerun)
   eval step: hold-out gain stopped run / rerun | training RM gain stopped / rerun | tokens stopped / rerun
      0: +0.000 / +0.000 | +0.000 / +0.000 | 106 / 106
      5: +0.346 / +0.237 | +0.476 / +0.493 | 101 / 99
     10: +0.124 / -0.024 | +0.142 / -0.072 | 101 / 102
     15: -0.008 / +0.101 | +0.052 / +0.052 | 105 / 106
     20: +0.121 / -0.075 | +0.193 / -0.056 | 103 / 100
```

## Appendix E. Where each number comes from

This document is written by `experiments/analysis/make_results.py` from the run logs. Before writing, the script compared 1946 of its numbers with the earlier analyses of the same runs: the registered analysis (`convergence.py`) and the second judge's read-outs (`judge2_analysis.py`). The largest difference was 7.0e-07.

| Experiment | Run logs and saved answers | Second judge's scores | Earlier analysis output |
|---|---|---|---|
| 1 | `experiments/runs_7b` | `experiments/judge2/gazedistrib` | `experiments/analysis/out_7b` (`summary.md`, `readout.txt`), `out_final/judge2_gazedistrib.txt` |
| 2 | `experiments/runs_7b_ext` | `experiments/judge2/gazedistrib_ext` | `out_final/judge2_gazedistrib_ext.txt` |
| 3 | `experiments/runs_gazerm`, `experiments/runs_gazerm_shared`, `models/gaze_rm` | `experiments/judge2/gazerm_three` | `experiments/analysis/out_gazerm`, `out_gazerm_three`, `out_final/judge2_gazerm_three.txt`, `final_posthoc.txt` |
| 0 | `experiments/runs` | none | `experiments/analysis/out` |
