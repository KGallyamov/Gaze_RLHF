# Reward models in models/gaze_rm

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
