# Run notes

Details of the runs that the README leaves out: the models and the data, the checks, the remaining
commands and the order in which things were run. The numbers are in `RESULTS.md`.

The sets of runs have the numbers that `RESULTS.md` and the folder names use:

| Number | Runs | Question |
|---|---|---|
| Experiment 1 | GazeDistrib | GazeDistrib in the setup of ABC |
| Experiment 2 | GazeDistrib against shuffled gaze, more seeds | The same contrast on new seeds |
| Experiment 3 | GazeRM | GazeRM, and GazeDistrib on the same baseline |
| Experiment 0 | Pilot | GazeDistrib on a small policy (TinyLlama-1.1B) |

Run every command from the repository's root.

## Models and data

| What | Source |
|---|---|
| Policy, experiments 1 to 3 | `VMware/open-llama-7b-open-instruct`, LoRA rank 32 |
| Policy, experiment 0 | `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, LoRA rank 32 |
| Training reward model, experiments 1 and 2 | `weqweasdas/hh_rlhf_rm_open_llama_3b` |
| Training reward model, experiment 0 | `Ray2333/gpt2-large-helpful-reward_model` |
| Training reward models, experiment 3 | Trained here: `unsloth/mistral-7b-v0.3` with LoRA rank 8, on OASST1 preference pairs (`OpenAssistant/oasst1`) |
| Judge (hold-out reward model) | `OpenAssistant/reward-model-deberta-v3-large-v2` |
| Second judge | `Skywork/Skywork-Reward-V2-Llama-3.1-8B`, revision `cba2f842f3f1af2f1b2f0d35e794d789976390c5` |
| Prompts | `Anthropic/hh-rlhf`, `helpful-base`, single-turn prompts |
| Gaze predictor | Trained here on the CMCL-2021 shared-task data (`github.com/SPOClab-ca/cmcl-shared-task`); RoBERTa-base |

The versions in `environment.yml` are the ones the experiments ran with: Python 3.11, torch 2.7.1,
transformers 4.36.2, trl 0.7.4, peft 0.10.0, accelerate 0.32.0. Experiments 1 to 3 ran with NVIDIA
driver 570.195.03 (CUDA 12.8) and the CUDA 12.6 build of torch (`2.7.1+cu126`), one run per GPU.

## Checks

These need no GPU.

```bash
python experiments/analysis/test_convergence.py
python experiments/scripts/test_gaze_rm.py --tokenizer models/mistral_tokenizer --gaze_model_path models/gaze_predictor/model.pth
```

The first tests the analysis on synthetic runs (about a minute). The second tests the reward-model
code on a tiny random model (a few minutes).

A short test of the whole pipeline on GPUs, with the real models: 4 PPO steps of every arm, then a
check of the logs and the saved weights.

```bash
source experiments/settings.sh
python experiments/scripts/run_sweep.py --gpus all --arms "${ARMS_7B[@]}" --seeds 0 --output_dir experiments/runs_smoke -- "${ARGS_7B[@]}" "${SHORT_ARGS[@]}"
python experiments/scripts/check_smoke.py experiments/runs_smoke --arms "${ARMS_7B[@]}" --eval_steps 0 1 2 4
```

`experiments/scripts/check_published_placement.py` compares the arm `published` with eyetrackpy, and
`experiments/scripts/eval_reward_models.py` gives a reward model's accuracy on HH-RLHF pairs.

## More commands

`run_sweep.py` and `run_rm_training.py` skip finished runs and start unfinished ones again. With
`--save_model`, a run counts as finished only if its weights are in `<run>/model`.

The pilot (experiment 0):

```bash
python experiments/scripts/run_sweep.py --arms rlhf gaze-softmax gaze_shuffled-softmax uniform gaze-proportional --seeds 0 1 2 --output_dir experiments/new_runs -- --max_steps 100 --n_eval_prompts 256 --gaze_model_path models/gaze_predictor/model.pth
```

The analysis of every set of runs:

```bash
python experiments/analysis/convergence.py --runs_dir experiments/runs_7b --out_dir experiments/analysis/out_7b --two_stage
python experiments/analysis/convergence.py --runs_dir experiments/runs_gazerm --out_dir experiments/analysis/out_gazerm --primary rm-gaze rm-plain --baseline_arm rm-plain
python experiments/analysis/convergence.py --runs_dir experiments/runs_gazerm_three --out_dir experiments/analysis/out_gazerm_three --primary rm-plain-gaze rm-plain --baseline_arm rm-plain
python experiments/analysis/convergence.py --runs_dir experiments/runs --out_dir experiments/analysis/out
python experiments/analysis/rm_pairs.py models/gaze_rm --seeds 0 1 2 3 4 5 6 7 --out experiments/analysis/out_gazerm/reward_models.md
```

`experiments/runs_gazerm_three` is a folder that holds the runs of all three arms of experiment 3. Make
it first:

```bash
mkdir experiments/runs_gazerm_three
cp -r experiments/runs_gazerm/rm-* experiments/runs_gazerm_shared/rm-* experiments/runs_gazerm_three/
```

The descriptive read-outs and the results document:

```bash
python experiments/analysis/readout_7b.py experiments/runs_7b experiments/analysis/out_7b/summary.json > experiments/analysis/out_7b/readout.txt
python experiments/analysis/answers_7b.py experiments/runs_7b > experiments/analysis/out_7b/answers_posthoc.txt
python experiments/analysis/judges_posthoc.py experiments/runs_7b experiments/judge2/gazedistrib examples > experiments/analysis/out_7b/judges_posthoc.txt
python experiments/analysis/interrupted_7b.py experiments/runs_7b_before_restart experiments/runs_7b > experiments/analysis/out_7b/interrupted_runs.txt
python experiments/analysis/final_posthoc.py > experiments/analysis/out_final/final_posthoc.txt
python experiments/analysis/make_results.py
```

## The second judge

The second judge needs a newer transformers. It ran in an environment of its own, made on top of the
first one:

```bash
python -m venv --system-site-packages judge2_env
judge2_env/bin/python -m pip install transformers==4.53.3
```

It scores the saved answers on a GPU. Then the read-out is made. For experiment 1:

```bash
judge2_env/bin/python experiments/analysis/judge2_score.py --runs_dir experiments/runs_7b --out_dir experiments/judge2/gazedistrib --arms rlhf gaze-softmax gaze_shuffled-softmax abc published --seeds 0 1 2 3 4 5 6 7
python experiments/analysis/judge2_analysis.py --runs_dir experiments/runs_7b --scores_dir experiments/judge2/gazedistrib --arms rlhf gaze-softmax gaze_shuffled-softmax abc published --seeds 1 2 3 4 5 6 7 --contrasts gaze-softmax:rlhf gaze-softmax:gaze_shuffled-softmax gaze_shuffled-softmax:rlhf abc:rlhf published:rlhf gaze-softmax:abc --out_json experiments/judge2/gazedistrib/judge2.json > experiments/judge2/gazedistrib/readout.txt
```

The scoring keeps finished score files. With the files of this repository in place it scores nothing
new. The other experiments use the same two commands with these arguments:

| Experiment | `--runs_dir` | `--out_dir` and `--scores_dir` | `--arms` | `--seeds` | `--contrasts` |
|---|---|---|---|---|---|
| 2 | `experiments/runs_7b_ext` | `experiments/judge2/gazedistrib_ext` | `gaze-softmax gaze_shuffled-softmax` | 8 to 17 | `gaze-softmax:gaze_shuffled-softmax` |
| 3, two arms | `experiments/runs_gazerm` | `experiments/judge2/gazerm` | `rm-plain rm-gaze` | 0 to 7 | `rm-gaze:rm-plain` |
| 3, three arms | `experiments/runs_gazerm_three` | `experiments/judge2/gazerm_three` | `rm-plain rm-gaze rm-plain-gaze` | 0 to 7 | `rm-plain-gaze:rm-plain rm-gaze:rm-plain rm-gaze:rm-plain-gaze` |

## Log of the runs

| Experiment | Arms | Seeds | Runs | Logs | Weights in `checkpoints` |
|---|---|---|---|---|---|
| 0 | `rlhf`, `gaze-softmax`, `gaze_shuffled-softmax`, `uniform`, `gaze-proportional` | 0 to 2 | 15 | `experiments/runs` | none saved |
| 1 | `rlhf`, `gaze-softmax`, `gaze_shuffled-softmax`, `abc`, `published` | 0 to 7 | 40 | `experiments/runs_7b` | `exp1_gazedistrib_abc_setup_seeds0-7` |
| 2 | `gaze-softmax`, `gaze_shuffled-softmax` | 8 to 17 | 20 | `experiments/runs_7b_ext` | `exp2_gazedistrib_vs_shuffled_seeds8-17` |
| 3 | `rm-plain`, `rm-gaze`, `rm-plain-gaze` | 0 to 7 | 24, on 16 reward models | `experiments/runs_gazerm`, `experiments/runs_gazerm_shared`, `models/gaze_rm` | `exp3_gazerm_baseline_seeds0-7` |

The arms that the README's table does not have, and one detail of the `rm-` arms:

| Arm | Reward that PPO receives |
|---|---|
| `uniform` | 0.2 on the last token, 0.8 spread evenly. |
| `gaze-proportional` | As `gaze-softmax`, with weights proportional to the predicted reading time. |
| `rm-plain`, `rm-gaze`, `rm-plain-gaze` | The reward model's score is standardised with its mean and spread at step 0. Each seed has its own pair of reward models. |

In the order in which things were run:

1. **Experiment 0.** It ran before the others, with an earlier version of `rlhf_gaze.py`. In that version the
   arms of one seed did not all train on the same batches. Evals were made every 10 steps, and 4 answers
   per eval were saved. No weights were saved.
2. **Experiment 1.** The outcome (the early gain by the judge) and the
   decision rule were fixed before the runs. The first four runs, seed 0 of `rlhf`, `gaze-softmax`,
   `gaze_shuffled-softmax` and `abc`, saved 4 answers per eval. Then `--n_samples_logged` was set to
   256, and all later runs saved all 256 answers of every eval. The four runs that were in progress at
   that moment were stopped and started again from step 0. Their unfinished logs are in
   `experiments/runs_7b_before_restart`. The plan had a second stage of seeds 8 to 15 for the case that
   the first look did not decide. The rule decided at the first look, so the second stage was not run.
3. **Second judge.** It was added after the results of experiment 1 by the first
   judge had been seen and before it scored any answer. It scored the saved answers of experiment 1.
   Its read-out uses seeds 1 to 7, the seeds for which every arm has all 256 answers.
4. **Experiment 3, reward models and the first two arms.** For every seed a plain and
   a gaze reward model were trained as a matched pair: the same starting weights and the same training
   pairs in the same order. Then came the 16 PPO runs of `rm-plain` and `rm-gaze`. The second judge
   scored their answers.
5. **Experiment 2.** Its test was fixed before the runs, after the second judge's read-out of
   experiment 1. The second judge scored the answers of all 20 runs.
6. **Experiment 3, third arm.** The arm `rm-plain-gaze` was added before
   any PPO result of experiment 3 had been seen. Its 8 runs were started from a copy of the scripts in
   a folder `experiments/shared_code`, which is the path that its `sweep.log` shows. The second judge
   scored the answers of all three arms.

`RESULTS.md` states each rule that was fixed beforehand and what it returned. It calls the judge of the
analysis the registered judge.

Versions of the code. Experiments 1 and 2 ran with a version that did not yet have the reward models
and arms of experiment 3. The first two arms of experiment 3 ran with a version that did not yet have
the arm `rm-plain-gaze`. The later versions add these options and change nothing that the earlier runs
use. The descriptive read-out scripts and `make_results.py` were written after the runs. Since the runs,
comments, documentation and message texts were edited, and machine paths, device names, GPU ids and
dates were removed from the log files.
