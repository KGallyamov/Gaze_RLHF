# Convergence summary: experiments/runs_gazerm_three

24 complete runs of 100 PPO steps; held-out evals at steps [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100] on 256 prompts. Policy `VMware/open-llama-7b-open-instruct`, training RMs: each seed's own matched pair in `models/gaze_rm`, hold-out RM `OpenAssistant/reward-model-deberta-v3-large-v2`.
Step-0 hold-out score (the same in every run): 1.6350.

Checks: none failed.

## Primary contrast

GazeDistrib on the plain reward model − Plain reward model, time-averaged held-out gain over steps 0-50: **-0.555**, 95% interval [-0.904, -0.205], paired over 8 seeds (p = 0.007).

## Arms

| Arm | Seeds | Early (steps 0-50) | AUC (whole run) | Final | Steps to 80% | Steps to 90% | KL (last 10 steps) | Response tokens | Ends with EOS |
|---|---|---|---|---|---|---|---|---|---|
| Plain reward model | 8 | -0.020 ± 0.140 | -0.468 ± 0.278 | -1.002 ± 0.584 | not reached (0/8) | not reached (0/8) | 15.2 ± 0.6 | 27 ± 4 | 1.00 ± 0.00 |
| GazeRM (gaze reward model) | 8 | -0.274 ± 0.192 | -0.393 ± 0.178 | -0.278 ± 0.360 | not reached (0/8) | not reached (0/8) | 14.6 ± 0.9 | 48 ± 13 | 0.94 ± 0.07 |
| GazeDistrib on the plain reward model | 8 | -0.575 ± 0.290 | -1.786 ± 0.432 | -3.646 ± 0.789 | not reached (0/8) | not reached (0/8) | 10.7 ± 2.1 | 12 ± 4 | 1.00 ± 0.01 |

Means ± 95% t-intervals over seeds. Validation score = hold-out score minus the step-0 score.
Early and AUC are time-averages of the validation score (trapezoid rule over the evals); Final is the
mean of the last 2 evals. Steps to X% = median over seeds of the first eval step at
which the score is at least X% of the baseline arm's final score (-1.002),
and still is at the next eval; in brackets, the seeds that got there.

## Contrasts

A − B, mean difference over the seeds both arms have, with its 95% paired t-interval.

| A − B | Seed pairs | Early | AUC | Final | Training RM, AUC |
|---|---|---|---|---|---|
| GazeRM (gaze reward model) − Plain reward model | 8 | -0.254 [-0.454, -0.055] | +0.075 [-0.191, +0.342] | +0.723 [+0.145, +1.302] | -0.630 [-0.819, -0.441] |
| GazeDistrib on the plain reward model − Plain reward model | 8 | -0.555 [-0.904, -0.205] | -1.318 [-1.811, -0.825] | -2.645 [-3.473, -1.817] | -0.589 [-0.799, -0.379] |
| GazeRM (gaze reward model) − GazeDistrib on the plain reward model | 8 | +0.300 [-0.118, +0.718] | +1.393 [+0.879, +1.907] | +3.368 [+2.372, +4.364] | -0.041 [-0.401, +0.319] |

## Training reward model on the held-out prompts (gain over step 0, in units of each reward model's own step-0 spread)

| Arm | Early | AUC | Final |
|---|---|---|---|
| Plain reward model | -0.242 ± 0.077 | -0.512 ± 0.147 | -0.770 ± 0.246 |
| GazeRM (gaze reward model) | -0.534 ± 0.088 | -1.142 ± 0.085 | -1.518 ± 0.274 |
| GazeDistrib on the plain reward model | -0.519 ± 0.149 | -1.101 ± 0.310 | -1.997 ± 0.584 |

## Runs behind each arm

- Plain reward model: seed 0: rm-plain_b0.8_s0, seed 1: rm-plain_b0.8_s1, seed 2: rm-plain_b0.8_s2, seed 3: rm-plain_b0.8_s3, seed 4: rm-plain_b0.8_s4, seed 5: rm-plain_b0.8_s5, seed 6: rm-plain_b0.8_s6, seed 7: rm-plain_b0.8_s7
- GazeRM (gaze reward model): seed 0: rm-gaze_b0.8_s0, seed 1: rm-gaze_b0.8_s1, seed 2: rm-gaze_b0.8_s2, seed 3: rm-gaze_b0.8_s3, seed 4: rm-gaze_b0.8_s4, seed 5: rm-gaze_b0.8_s5, seed 6: rm-gaze_b0.8_s6, seed 7: rm-gaze_b0.8_s7
- GazeDistrib on the plain reward model: seed 0: rm-plain-gaze_b0.8_s0, seed 1: rm-plain-gaze_b0.8_s1, seed 2: rm-plain-gaze_b0.8_s2, seed 3: rm-plain-gaze_b0.8_s3, seed 4: rm-plain-gaze_b0.8_s4, seed 5: rm-plain-gaze_b0.8_s5, seed 6: rm-plain-gaze_b0.8_s6, seed 7: rm-plain-gaze_b0.8_s7
