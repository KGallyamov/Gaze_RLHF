# Convergence summary: experiments/runs

15 complete runs of 100 PPO steps; held-out evals at steps [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100] on 256 prompts. Policy `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, training RM `Ray2333/gpt2-large-helpful-reward_model`, hold-out RM `OpenAssistant/reward-model-deberta-v3-large-v2`.
Step-0 hold-out score (the same in every run): 0.5834.

Checks: 
- WARNING: for seeds [0, 1, 2] the arms did not train on the same batches

## Primary contrast

GazeDistrib, softmax − Sparse (baseline), time-averaged held-out gain over steps 0-50: **-0.132**, 95% interval [-0.525, +0.262], paired over 3 seeds (p = 0.287).

## Arms

| Arm | Seeds | Early (steps 0-50) | AUC (whole run) | Final | Steps to 80% | Steps to 90% | KL (last 10 steps) | Response tokens | Ends with EOS |
|---|---|---|---|---|---|---|---|---|---|
| Sparse (baseline) | 3 | 0.527 ± 0.531 | 0.576 ± 0.537 | 0.537 ± 0.625 | 10 (3/3) | 10 (3/3) | 21.1 ± 2.4 | 51 ± 34 | 0.96 ± 0.15 |
| GazeDistrib, softmax | 3 | 0.395 ± 0.185 | 0.510 ± 0.080 | 0.523 ± 0.059 | 30 (3/3) | 30 (3/3) | 17.6 ± 7.2 | 111 ± 10 | 0.32 ± 0.10 |
| Shuffled gaze, softmax | 3 | 0.349 ± 0.258 | 0.515 ± 0.151 | 0.680 ± 0.072 | 40 (3/3) | 40 (3/3) | 18.3 ± 11.6 | 108 ± 20 | 0.35 ± 0.26 |
| Uniform | 3 | 0.433 ± 0.065 | 0.559 ± 0.128 | 0.679 ± 0.276 | 20 (3/3) | 50 (3/3) | 13.3 ± 3.4 | 111 ± 8 | 0.35 ± 0.09 |
| GazeDistrib, proportional | 3 | 0.457 ± 0.189 | 0.574 ± 0.262 | 0.677 ± 0.434 | 20 (3/3) | 40 (3/3) | 12.5 ± 3.7 | 113 ± 6 | 0.29 ± 0.09 |

Means ± 95% t-intervals over seeds. Validation score = hold-out score minus the step-0 score.
Early and AUC are time-averages of the validation score (trapezoid rule over the evals); Final is the
mean of the last 2 evals. Steps to X% = median over seeds of the first eval step at
which the score is at least X% of the baseline arm's final score (0.537),
and still is at the next eval; in brackets, the seeds that got there.

## Contrasts

A − B, mean difference over the seeds both arms have, with its 95% paired t-interval.

| A − B | Seed pairs | Early | AUC | Final | Training RM, AUC |
|---|---|---|---|---|---|
| GazeDistrib, softmax − Sparse (baseline) | 3 | -0.132 [-0.525, +0.262] | -0.066 [-0.561, +0.428] | -0.014 [-0.684, +0.656] | -0.113 [-0.435, +0.209] |
| GazeDistrib, softmax − Shuffled gaze, softmax | 3 | +0.046 [-0.233, +0.324] | -0.005 [-0.078, +0.069] | -0.157 [-0.250, -0.064] | +0.016 [-0.029, +0.062] |
| Shuffled gaze, softmax − Sparse (baseline) | 3 | -0.177 [-0.845, +0.490] | -0.062 [-0.551, +0.428] | +0.143 [-0.436, +0.722] | -0.129 [-0.431, +0.173] |
| GazeDistrib, softmax − Uniform | 3 | -0.038 [-0.286, +0.210] | -0.049 [-0.257, +0.159] | -0.156 [-0.376, +0.064] | -0.014 [-0.136, +0.108] |
| Uniform − Sparse (baseline) | 3 | -0.093 [-0.666, +0.479] | -0.018 [-0.645, +0.610] | +0.142 [-0.740, +1.023] | -0.099 [-0.418, +0.220] |
| GazeDistrib, proportional − Sparse (baseline) | 3 | -0.070 [-0.745, +0.606] | -0.003 [-0.742, +0.737] | +0.140 [-0.906, +1.185] | -0.107 [-0.586, +0.373] |
| GazeDistrib, proportional − Uniform | 3 | +0.024 [-0.186, +0.233] | +0.015 [-0.291, +0.321] | -0.002 [-0.310, +0.305] | -0.007 [-0.198, +0.183] |

## Training reward model on the held-out prompts (gain over step 0)

| Arm | Early | AUC | Final |
|---|---|---|---|
| Sparse (baseline) | 0.274 ± 0.253 | 0.413 ± 0.307 | 0.565 ± 0.481 |
| GazeDistrib, softmax | 0.172 ± 0.029 | 0.300 ± 0.037 | 0.389 ± 0.115 |
| Shuffled gaze, softmax | 0.120 ± 0.193 | 0.284 ± 0.072 | 0.469 ± 0.172 |
| Uniform | 0.188 ± 0.125 | 0.314 ± 0.087 | 0.466 ± 0.167 |
| GazeDistrib, proportional | 0.204 ± 0.198 | 0.307 ± 0.173 | 0.389 ± 0.134 |

## Runs behind each arm

- Sparse (baseline): seed 0: rlhf_b0.8_s0, seed 1: rlhf_b0.8_s1, seed 2: rlhf_b0.8_s2
- GazeDistrib, softmax: seed 0: gaze-softmax_b0.8_s0, seed 1: gaze-softmax_b0.8_s1, seed 2: gaze-softmax_b0.8_s2
- Shuffled gaze, softmax: seed 0: gaze_shuffled-softmax_b0.8_s0, seed 1: gaze_shuffled-softmax_b0.8_s1, seed 2: gaze_shuffled-softmax_b0.8_s2
- Uniform: seed 0: uniform_b0.8_s0, seed 1: uniform_b0.8_s1, seed 2: uniform_b0.8_s2
- GazeDistrib, proportional: seed 0: gaze-proportional_b0.8_s0, seed 1: gaze-proportional_b0.8_s1, seed 2: gaze-proportional_b0.8_s2
