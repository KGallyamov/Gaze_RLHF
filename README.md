# Gaze-informed RLHF: code and experiment logs

Code and logs for the two methods of "Enhancing RLHF with Human Gaze Modeling" (arXiv 2507.09016):

- **GazeDistrib** spreads the reward model's score over the tokens of the answer by predicted human
  reading time.
- **GazeRM** trains PPO against a reward model that reads predicted gaze features.

The code extends `abcrl`, the package of "Dense Reward for Free in RLHF" (Chan et al., 2024).

The numbers are in `experiments/RESULTS.md`. `experiments/RUN_NOTES.md` has the details of the runs:
the models and the data, the checks, the order in which things were run, and the commands that are not
listed here.

## Setup

```bash
conda env create -f environment.yml
conda activate gaze-rlhf
export PYTHONPATH=$PWD
```

Run every command from this folder. `environment.yml` has the versions that the runs used. The PPO
trainer needs trl 0.7.4. A PPO run with the 7B policy uses about 28 GB of GPU memory.

The gaze predictor is the CMCL-2021 model of Li & Rudzicz (2021) that eyetrackpy ships as
`FixationsPredictor_2`. Its released weights can no longer be downloaded, so it was trained again on
the public CMCL-2021 data (`github.com/SPOClab-ca/cmcl-shared-task`) with the recipe of its authors:

```bash
python experiments/scripts/train_gaze_predictor.py --data_dir <clone of cmcl-shared-task> --out models/gaze_predictor/model.pth --mode final
```

The trained weights (the gaze predictor, the policies, the reward models) are not in this repository.
They are in the archive
[`checkpoints.zip`](https://drive.google.com/file/d/1GrEAhV5sTRqLEGbCUmhhJrkqVAhResM1/view?usp=sharing)
(about 6 GB unpacked). Its `INDEX.md` lists every checkpoint, and its `SHA256SUMS.txt` lists every
file. Where `INDEX.md` writes `code/`, it means this repository. The scripts expect the weights in
these places, with the unpacked folder for `<checkpoints>`:

```bash
mkdir -p models/gaze_predictor
cp <checkpoints>/gaze_predictor/model.pth models/gaze_predictor/model.pth
cp -r <checkpoints>/exp3_gazerm_baseline_seeds0-7/reward_models/*_s* models/gaze_rm/
```

The last line is needed only to use the trained reward models of the GazeRM runs.

## Methods

Every method is an arm of one script, `experiments/scripts/rlhf_gaze.py`. The arm decides which reward
PPO receives.

| Arm | Reward that PPO receives |
|---|---|
| `rlhf` | The whole score on the last token (sparse baseline). |
| `gaze-softmax` | GazeDistrib: 0.2 of the score on the last token, 0.8 spread by a softmax over the predicted total reading time (Eq. 1 of the paper). |
| `gaze_shuffled-softmax` | As `gaze-softmax`, with the weights of each answer in random order over its tokens (control). |
| `abc` | 0.2 on the last token, 0.8 spread by the reward model's attention (ABC). |
| `published` | The placement that the earlier version of this code computed (`abcrl/gaze/published.py`). |
| `rm-plain` | The whole score of a plain reward model on the last token. |
| `rm-gaze` | GazeRM: the same with a reward model that reads gaze features. |
| `rm-plain-gaze` | The score of the plain reward model, placed as in `gaze-softmax`. |

## Runs

| Runs | Arms | Seeds | Logs | Section of `RESULTS.md` |
|---|---|---|---|---|
| GazeDistrib | `rlhf`, `gaze-softmax`, `gaze_shuffled-softmax`, `abc`, `published` | 0 to 7 | `experiments/runs_7b` | Experiment 1 |
| GazeDistrib against shuffled gaze, more seeds | `gaze-softmax`, `gaze_shuffled-softmax` | 8 to 17 | `experiments/runs_7b_ext` | Experiment 2 |
| GazeRM | `rm-plain`, `rm-gaze`, `rm-plain-gaze` | 0 to 7 | `experiments/runs_gazerm`, `experiments/runs_gazerm_shared`, `models/gaze_rm` | Experiment 3 |
| Pilot on a small policy (TinyLlama-1.1B) | see `RUN_NOTES.md` | 0 to 2 | `experiments/runs` | Experiment 0 |

Every run trains for 100 PPO steps with batches of 16 prompts. Runs of one seed see the same prompts in
the same order. A run is evaluated on the same 256 held-out prompts at steps 0, 5, 10, ..., 50, 60,
..., 100. The settings are in `experiments/settings.sh`, and each run writes its full configuration to
`<run>/config.json`.

`run_sweep.py` skips finished runs and starts unfinished ones again. The run folders in this repository
hold logs without weights, so the sweep would treat them as unfinished and delete the logs. Give new
runs a new `--output_dir`, as the commands below do.

GazeDistrib:

```bash
source experiments/settings.sh
python experiments/scripts/run_sweep.py --gpus all --arms "${ARMS_7B[@]}" --seeds 0 1 2 3 4 5 6 7 --output_dir experiments/new_runs_7b -- "${ARGS_7B[@]}"
```

GazeDistrib against shuffled gaze, ten more seeds:

```bash
python experiments/scripts/run_sweep.py --gpus all --arms gaze-softmax gaze_shuffled-softmax --seeds 8 9 10 11 12 13 14 15 16 17 --output_dir experiments/new_runs_7b_ext -- "${ARGS_7B[@]}"
```

GazeRM: first the reward models (a plain and a gaze model for every seed), then the PPO runs. To keep
the logs in `models/gaze_rm`, set `RM_DIR` to a new folder first.

```bash
python experiments/scripts/run_rm_training.py --seeds 0 1 2 3 4 5 6 7 --modes "${RM_MODES[@]}" --rm_dir "$RM_DIR" --gpus all -- "${RM_ARGS[@]}"
python experiments/scripts/run_sweep.py --gpus all --arms rm-plain rm-gaze --seeds 0 1 2 3 4 5 6 7 --rm_dir "$RM_DIR" --output_dir experiments/new_runs_gazerm -- "${ARGS_GAZERM[@]}"
python experiments/scripts/run_sweep.py --gpus all --arms rm-plain-gaze --seeds 0 1 2 3 4 5 6 7 --rm_dir "$RM_DIR" --output_dir experiments/new_runs_gazerm_shared -- "${ARGS_GAZERM[@]}"
```

A single run, for example GazeDistrib with seed 3:

```bash
python experiments/scripts/run_sweep.py --arms gaze-softmax --seeds 3 --output_dir experiments/new_runs_7b -- "${ARGS_7B[@]}"
```

## Analysis

The outcome and the decision rule of each analysis were fixed beforehand. `RESULTS.md` states each
rule, when it was fixed and what it returned. The analysis writes `summary.md`, `summary.json`, the
curves and the figures:

```bash
python experiments/analysis/convergence.py --runs_dir experiments/runs_7b --out_dir experiments/analysis/out_7b --two_stage
python experiments/analysis/convergence.py --runs_dir experiments/runs_gazerm --out_dir experiments/analysis/out_gazerm --primary rm-gaze rm-plain --baseline_arm rm-plain
python experiments/analysis/make_results.py
```

`make_results.py` computes every number of `RESULTS.md` from the logs. It stops if a number differs
from the analyses. The other analysis commands are in `RUN_NOTES.md`.

## Additional evaluation: a second judge

This part is not in the paper. The analysis above uses the paper's hold-out reward model,
`OpenAssistant/reward-model-deberta-v3-large-v2`, as its judge. As an additional check, a second and
larger reward model, `Skywork/Skywork-Reward-V2-Llama-3.1-8B`, scored the saved answers of the same
runs. It was added after the first results had been seen and before it scored any answer. Its scores
and read-outs are in `experiments/judge2`. `RESULTS.md` gives its numbers beside the first judge's, and
`RUN_NOTES.md` has its commands.

## Changes from the earlier version of this code

This version replaces the code that was first published with the paper (this repository up to commit
`1eba30d`). It differs from it in the points below. The earlier reward placement is kept as the arm
`published`, so the two can be compared.

**GazeDistrib**

- *What the gaze model reads.* The gaze model reads the decoded answer, and its predictions are mapped
  to the policy's tokens through character positions. In the earlier version the policy's token ids
  were decoded with the reward model's tokenizer, which has another vocabulary, and the weights were
  taken from the last positions of the gaze model's own tokens. So the weights did not follow the words
  of the answer.
- *Which gaze feature.* The weights come from the predicted total reading time, as in Eq. 1. The
  earlier version used the predicted number of fixations.
- *Last token.* 0.2 of the score stays on the last token, as in Eq. 1. The earlier version placed 0.8
  of the score and left the rest out.
- *Prompts and the reward model's input.* Prompts are not padded, and the reward model gets its text
  in the format it was trained on. The earlier version padded prompts on the right to 128 tokens with
  the end-of-sequence token, gave the reward model a `###Human: ... ###Assistant:` format where it was
  trained on Mistral's `[INST]` format, and read the score of a padded text at a padding position.
- *Reward model.* The reward model is an option of the script and is written to the run's
  `config.json`. In the earlier version one gaze reward model was fixed in the script for every
  method. It was loaded with two of the five gaze features (`features_used=[0, 1, 0, 1, 0]`; the paper
  names the setup with all five). An error in loading its gaze projector was passed over, which leaves
  a projector with random weights.
- *Evaluation and seeds.* A run is evaluated on held-out prompts, and its seed is set again after the
  models are loaded. In the earlier version the validation score was computed on the prompts of each
  training batch. The trainer of trl 0.7.4 set the seed to 0 when it was created, so `--seed` affected
  only what ran before that: the order of the prompts and the initial adapter weights.

**Reward models of GazeRM**

The reward models are trained with new code, `abcrl/gaze_rm`. It follows the reward-model code of
López-Cardona et al., 2025 (`Telefonica-Scientific-Research/gaze_reward`, commit `952e550`) and differs
from it in the data in two points:

- *Direction of the OASST1 pairs.* That code sorts the replies of a prompt by OASST1's `rank` and takes
  the last one as "chosen" (`rlhf_rw/reward_utils/dataset_proceser_reward.py`). Rank 0 is the reply
  that the annotators preferred, so in all 7,745 training pairs and all 416 test pairs that the code
  builds, "chosen" is the lower-ranked reply. Accuracy on the pairs is the same either way. The
  direction of the score is not. Here the best-ranked reply is the chosen one. The HelpSteer2 pairs of
  that code have the usual direction.
- *Grouping of the replies.* That code groups the replies by the text of the question, which merges
  conversations that contain the same message. Here the replies are grouped by their parent message.

`abcrl/gaze_rm/model.py` lists the other differences. One of them is a choice of design: here the gaze
projector and the two boundary embeddings are trained, and in that code they keep their initial values.

**Original models.** The paper's GazeRM results were obtained with the released weights of the gaze
model and with reward models that were trained with it. Those weights can no longer be downloaded, and
the paper's reward models were not kept. The GazeRM runs here use the gaze model trained again and
reward models trained here. They are not a re-run with the original models.
