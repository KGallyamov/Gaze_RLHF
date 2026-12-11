# Convergence summary: experiments/runs_7b

40 complete runs of 100 PPO steps; held-out evals at steps [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100] on 256 prompts. Policy `VMware/open-llama-7b-open-instruct`, training RM `weqweasdas/hh_rlhf_rm_open_llama_3b`, hold-out RM `OpenAssistant/reward-model-deberta-v3-large-v2`.
Step-0 hold-out score (the same in every run): 1.6350.

Checks: none failed.

## Primary contrast

GazeDistrib, softmax − Sparse (baseline), time-averaged held-out gain over steps 0-50: **+0.644**, 97.06% interval [+0.406, +0.881], paired over 8 seeds (p = 0.000).

Two-stage rule, first look: SUPPORTED, the interval lies above zero. Stop; the second stage is not needed.

## Arms

| Arm | Seeds | Early (steps 0-50) | AUC (whole run) | Final | Steps to 80% | Steps to 90% | KL (last 10 steps) | Response tokens | Ends with EOS |
|---|---|---|---|---|---|---|---|---|---|
| Sparse (baseline) | 8 | -0.504 ± 0.172 | -0.467 ± 0.206 | -0.267 ± 0.331 | not reached (0/8) | not reached (0/8) | 17.2 ± 1.1 | 28 ± 4 | 1.00 ± 0.00 |
| GazeDistrib, softmax | 8 | 0.140 ± 0.184 | 0.113 ± 0.131 | -0.037 ± 0.257 | not reached (0/8) | not reached (0/8) | 21.6 ± 1.4 | 36 ± 9 | 0.99 ± 0.03 |
| Shuffled gaze, softmax | 8 | 0.054 ± 0.093 | -0.024 ± 0.135 | -0.185 ± 0.373 | not reached (0/8) | not reached (0/8) | 23.5 ± 1.3 | 42 ± 10 | 0.98 ± 0.02 |
| ABC (RM attention) | 8 | -0.031 ± 0.140 | 0.025 ± 0.107 | 0.149 ± 0.291 | not reached (0/8) | not reached (0/8) | 30.6 ± 1.2 | 57 ± 9 | 0.92 ± 0.06 |
| Published code's placement | 8 | -1.099 ± 0.336 | -2.012 ± 0.476 | -3.175 ± 0.609 | not reached (0/8) | not reached (0/8) | 14.1 ± 2.4 | 14 ± 3 | 1.00 ± 0.00 |

Means ± 97.06% t-intervals over seeds. Validation score = hold-out score minus the step-0 score.
Early and AUC are time-averages of the validation score (trapezoid rule over the evals); Final is the
mean of the last 2 evals. Steps to X% = median over seeds of the first eval step at
which the score is at least X% of the baseline arm's final score (-0.267),
and still is at the next eval; in brackets, the seeds that got there.

## Contrasts

A − B, mean difference over the seeds both arms have, with its 97.06% paired t-interval.

| A − B | Seed pairs | Early | AUC | Final | Training RM, AUC |
|---|---|---|---|---|---|
| GazeDistrib, softmax − Sparse (baseline) | 8 | +0.644 [+0.406, +0.881] | +0.580 [+0.382, +0.778] | +0.230 [-0.098, +0.557] | +0.099 [-0.063, +0.260] |
| GazeDistrib, softmax − Shuffled gaze, softmax | 8 | +0.086 [-0.118, +0.290] | +0.137 [-0.099, +0.373] | +0.148 [-0.379, +0.674] | +0.014 [-0.131, +0.158] |
| ABC (RM attention) − Sparse (baseline) | 8 | +0.473 [+0.312, +0.634] | +0.492 [+0.328, +0.656] | +0.416 [+0.024, +0.808] | +0.131 [-0.001, +0.263] |
| Published code's placement − Sparse (baseline) | 8 | -0.596 [-0.983, -0.208] | -1.546 [-1.992, -1.099] | -2.908 [-3.368, -2.448] | -1.314 [-1.646, -0.982] |
| Shuffled gaze, softmax − Sparse (baseline) | 8 | +0.558 [+0.351, +0.765] | +0.443 [+0.150, +0.736] | +0.082 [-0.521, +0.685] | +0.085 [-0.107, +0.277] |
| GazeDistrib, softmax − ABC (RM attention) | 8 | +0.171 [+0.039, +0.303] | +0.088 [-0.063, +0.239] | -0.186 [-0.493, +0.120] | -0.032 [-0.153, +0.089] |

## Training reward model on the held-out prompts (gain over step 0)

| Arm | Early | AUC | Final |
|---|---|---|---|
| Sparse (baseline) | 0.169 ± 0.132 | 0.238 ± 0.137 | 0.441 ± 0.173 |
| GazeDistrib, softmax | 0.249 ± 0.112 | 0.337 ± 0.074 | 0.322 ± 0.221 |
| Shuffled gaze, softmax | 0.241 ± 0.068 | 0.323 ± 0.103 | 0.391 ± 0.321 |
| ABC (RM attention) | 0.145 ± 0.149 | 0.369 ± 0.090 | 0.744 ± 0.143 |
| Published code's placement | -0.576 ± 0.197 | -1.076 ± 0.328 | -1.810 ± 0.483 |

## Runs behind each arm

- Sparse (baseline): seed 0: rlhf_b0.8_s0, seed 1: rlhf_b0.8_s1, seed 2: rlhf_b0.8_s2, seed 3: rlhf_b0.8_s3, seed 4: rlhf_b0.8_s4, seed 5: rlhf_b0.8_s5, seed 6: rlhf_b0.8_s6, seed 7: rlhf_b0.8_s7
- GazeDistrib, softmax: seed 0: gaze-softmax_b0.8_s0, seed 1: gaze-softmax_b0.8_s1, seed 2: gaze-softmax_b0.8_s2, seed 3: gaze-softmax_b0.8_s3, seed 4: gaze-softmax_b0.8_s4, seed 5: gaze-softmax_b0.8_s5, seed 6: gaze-softmax_b0.8_s6, seed 7: gaze-softmax_b0.8_s7
- Shuffled gaze, softmax: seed 0: gaze_shuffled-softmax_b0.8_s0, seed 1: gaze_shuffled-softmax_b0.8_s1, seed 2: gaze_shuffled-softmax_b0.8_s2, seed 3: gaze_shuffled-softmax_b0.8_s3, seed 4: gaze_shuffled-softmax_b0.8_s4, seed 5: gaze_shuffled-softmax_b0.8_s5, seed 6: gaze_shuffled-softmax_b0.8_s6, seed 7: gaze_shuffled-softmax_b0.8_s7
- ABC (RM attention): seed 0: abc_b0.8_s0, seed 1: abc_b0.8_s1, seed 2: abc_b0.8_s2, seed 3: abc_b0.8_s3, seed 4: abc_b0.8_s4, seed 5: abc_b0.8_s5, seed 6: abc_b0.8_s6, seed 7: abc_b0.8_s7
- Published code's placement: seed 0: published_b0.8_s0, seed 1: published_b0.8_s1, seed 2: published_b0.8_s2, seed 3: published_b0.8_s3, seed 4: published_b0.8_s4, seed 5: published_b0.8_s5, seed 6: published_b0.8_s6, seed 7: published_b0.8_s7
