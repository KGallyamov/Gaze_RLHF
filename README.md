## GazeRLHF

This repository contains the code for "Enhancing RLHF with Human Gaze Modeling" paper.

This repository reuses the code from repositories of [Dense Reward for Free in Reinforcement Learning from Human Feedback](https://openreview.net/forum?id=eyxVRMrZ4m) and [Seeing Eye to AI: Gaze-Based Response Rewards for LLMs](https://github.com/Telefonica-Scientific-Research/gaze_reward).


You may run the experiments with

```shell
python experiments/scripts/rlhf_openllama.py \
  --method gaze \
  --max_epochs 200 \
  --beta 0.8 \
  --l_rate 1.41e-5 \
  --min_generation 8 \
  --max_generation 128 \
  --repetition_penalty 1.0 \
  --project_name openllama_ppo \
  --batch_size 16 \
  --seed 0
```

### Models

Models can be downloaded from [gdrive](https://drive.google.com/drive/folders/1F5nnjLpyiIEJMkMqR1IIScXJl-RMmqO7)
