# The settings of the experiments, as bash arrays. The commands in the README use them:
#     source experiments/settings.sh
# Every hyperparameter is spelled out, even where it equals a script's default. beta (0.8) is set by
# run_sweep.py. Each run also records its full argument list in <run>/config.json.

# Experiments 1 and 2: PPO on open-llama-7b with the reward model of ABC (Chan et al., 2024). The arms
# differ in where the reward model's score is placed.
ARMS_7B=(rlhf gaze-softmax gaze_shuffled-softmax abc published)
ARGS_7B=(
    --policy_model VMware/open-llama-7b-open-instruct --prompt_format alpaca
    --reward_model weqweasdas/hh_rlhf_rm_open_llama_3b --reward_format raft
    --holdout_model OpenAssistant/reward-model-deberta-v3-large-v2 --holdout_format pair
    --gaze_model_path models/gaze_predictor/model.pth --gaze_temperature 1.0 --gaze_segmentation whitespace
    --published_tokenizer models/mistral_tokenizer
    --max_steps 100 --batch_size 16 --mini_batch_size 1 --ppo_epochs 10 --l_rate 1.41e-5
    --lora_rank 32 --lora_alpha 32 --lora_dropout 0.0 --init_kl_coef 0.2
    --min_generation 8 --max_generation 128 --repetition_penalty 1.0
    --eval_every 10 --eval_dense_every 5 --eval_dense_until 50
    --n_eval_prompts 256 --eval_seed 1234 --eval_data_seed 1234
    --save_model --n_samples_logged 256
)

# Experiment 3, the reward models. One replicate per seed: a plain and a gaze reward model trained with
# that seed (a matched pair), then one PPO run with that seed on each.
RM_MODES=(plain gaze)
RM_DIR=models/gaze_rm
RM_BASE=unsloth/mistral-7b-v0.3  # the ungated copy of mistralai/Mistral-7B-v0.3
RM_ARGS=(
    --base_model "$RM_BASE" --tokenizer models/mistral_tokenizer
    --gaze_model_path models/gaze_predictor/model.pth
    --epochs 2 --batch_size 8 --lr 5e-5 --min_lr_ratio 0.7 --warmup_ratio 0.01
    --weight_decay 0.1 --max_grad_norm 1.0
    --lora_r 8 --lora_alpha 32 --lora_dropout 0.1 --fp_dropout 0.1 0.3
    --max_tokens 1350 --dtype bf16
    # how the work is cut up, not what is trained: a batch's 8 pairs go through the model 2 at a time
    # (the same gradient; 8 at once need too much memory with gaze), evaluation 4 inputs at a time, and
    # every training first pushes its longest inputs through so that a memory problem shows at once
    --pairs_per_forward 2 --eval_batch_size 4 --stress_test
)

# Experiment 3, PPO: the sparse-reward arm of experiment 1 with the reward model swapped. The arms set
# --reward_model, --reward_format gazerm, --reward_arm and --reward_normalise step0.
ARMS_GAZERM=(rm-plain rm-gaze)
ARGS_GAZERM=(
    --policy_model VMware/open-llama-7b-open-instruct --prompt_format alpaca
    --holdout_model OpenAssistant/reward-model-deberta-v3-large-v2 --holdout_format pair
    --gaze_model_path models/gaze_predictor/model.pth
    --max_steps 100 --batch_size 16 --mini_batch_size 1 --ppo_epochs 10 --l_rate 1.41e-5
    --lora_rank 32 --lora_alpha 32 --lora_dropout 0.0 --init_kl_coef 0.2
    --min_generation 8 --max_generation 128 --repetition_penalty 1.0
    --eval_every 10 --eval_dense_every 5 --eval_dense_until 50
    --n_eval_prompts 256 --eval_seed 1234 --eval_data_seed 1234
    --save_model --n_samples_logged 256
)

# Options of a short test of a few PPO steps (see experiments/RUN_NOTES.md)
SHORT_ARGS=(--max_steps 4 --eval_every 2 --eval_dense_every 1 --eval_dense_until 2 --n_eval_prompts 16)
