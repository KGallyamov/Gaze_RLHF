import torch
import wandb
import datetime
import argparse
import logging
import os
import numpy as np
import time
from tqdm import tqdm
from transformers import (
    LlamaTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    set_seed,
    AutoTokenizer,
    AutoModelForCausalLM
)
from peft import LoraConfig
from peft import PeftConfig, PeftModel, get_peft_model
from abcrl.datasets import build_anthropic_dataset, collator
from gaze_reward.rlhf_rw.trainers.reward_trainer_general import model_init_func as reward_model_init_func
from trl import (
    PPOConfig,
    PPOTrainer,
)

def main(
    max_epochs: int = 50,
    l_rate: float = 1.41e-5,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    min_generation: int = 16,
    max_generation: int = 256,
    ppo_epochs: int = 1,
    use_score_scaling: bool = False,
    use_score_normalization: bool = False,
    repetition_penalty: float = 1.0,
    max_instruction_length: int = 512,
    project_name: str = "rlhf",
    batch_size: int = 2,
    mini_batch_size: int = 1,
    seed: int = 0,
    logging_level: str = "DEBUG",
    model_name: str = "mistralai/Mistral-7B-v0.3", # "meta-llama/Llama-3.2-3B-Instruct", # 
    reward_model_name: str = "weqweasdas/hh_rlhf_rm_open_llama_3b",
    run_name: str = "baseline"
):
    now = datetime.datetime.now()
    date_time = now.strftime("%Y%m%d_%H%M")

    print(f"Run name: {run_name}")

    # Set up logging
    logger = logging.getLogger(__name__)
    level = logging.getLevelName(logging_level)
    logger.setLevel(level)
    
    LOG_DIRECTORY = f"experiments/logs/{run_name}"
    if not os.path.exists(LOG_DIRECTORY):
        os.makedirs(LOG_DIRECTORY)

    c_handler = logging.StreamHandler()
    f_handler = logging.FileHandler(LOG_DIRECTORY + "/debug.log")
    c_handler.setLevel(logging.WARNING)
    f_handler.setLevel(level)

    c_format = logging.Formatter("%(name)s - %(levelname)s - %(message)s")
    f_format = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    c_handler.setFormatter(c_format)
    f_handler.setFormatter(f_format)

    logger.addHandler(c_handler)
    logger.addHandler(f_handler)

    if seed is not None:
        print(f"Setting seed to {seed}")
        set_seed(seed)

    # You might need to use your own HF token here
    hf_token = None
    try:
        with open("../gaze-informed-orig/.hf_token", "r") as f:
            hf_token = f.readline().strip()
    except FileNotFoundError:
        print("No HF token found. Proceeding without token.")

    # Load dataset
    dataset = build_anthropic_dataset(model_name, max_instruction_length)
    dataset = dataset.shuffle()
    logger.info(f"Dataset length: {len(dataset)}")
    logger.debug(dataset[0])

    # Initialize wandb
    wandb.init(**{"project": project_name, "name": run_name})

    # Configure LoRA
    peft_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Configure quantization
    nf4_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, token=hf_token
    )
    tokenizer.pad_token = tokenizer.eos_token

    # # Load policy model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=hf_token,
        quantization_config=nf4_config,
    )
    model.config.pad_token_id = tokenizer.eos_token_id
    model = get_peft_model(model, peft_config)

    value_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, trust_remote_code=True, num_labels=1
    )
    value_model.config.pad_token_id = tokenizer.eos_token_id
    value_model = get_peft_model(value_model, peft_config)

    # # Load reference model
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        token=hf_token,
        quantization_config=nf4_config,
    )
    
    ref_model.config.pad_token_id = tokenizer.eos_token_id
    print("Reference and Policy models loaded")
    # Load reward model
    rank_model = reward_model_init_func(
        model_name="mistralai/Mistral-7B-v0.3",
        bnb_config=nf4_config,
        input_layer=[3],
        freeze_layer=None,
        freeze=False,
        use_softprompt=True,
        concat=False,
        noise_factor=0.0,
        load_local_folder_name="./gaze_reward/models_save/mistralai-Mistral-7B-v0.3/OpenAssistant-oasst1/True/False_batch_size_8_train_epochs_2_gradient_acum_steps_1_logging_steps_64_learning_rate_1e-05_lr_scheduler_type_cosine_with_min_lr_min_lr_ratio_0.7_weight_decay_0.1_seed_0_fmv_2_fp_dropout_0.1_0.3",
        fp_dropout=[0.0, 0.3],
        fixations_model_version=2,
        load_fix_model=True,
        features_used=[0, 1, 0, 1, 0],
    )
    print("Reward model loaded")

    reward_tokenizer = AutoTokenizer.from_pretrained(
        reward_model_name, trust_remote_code=True, token=hf_token
    )

    ppo_config = PPOConfig(
        learning_rate=l_rate,
        batch_size=batch_size,
        mini_batch_size=mini_batch_size,
        num_ppo_epochs=ppo_epochs,
        num_mini_batches=1,
        gradient_accumulation_steps=8,
        max_grad_norm=0.5,
        # total_episodes=max_epochs,
        # target_kl=0.1,
        # kl_penalty="kl",
        seed=seed,
    )

    # Initialize PPO trainer
    trainer = PPOTrainer(
        args=ppo_config,
        processing_class=tokenizer,
        model=model,
        ref_model=ref_model,
        value_model=value_model,
        reward_model=rank_model,
        train_dataset=dataset,
        data_collator=collator,
        peft_config=peft_config
    )
    print("Liftoff")

    # Train the model
    trainer.train()

    # Save the model
    output_dir = f"experiments/models/{run_name}"
    trainer.save_model(output_dir)
    logger.info(f"Model saved to {output_dir}")

    # Finish wandb tracking
    wandb.finish()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_epochs", type=int, default=2)
    parser.add_argument("--l_rate", type=float, default=3e-5)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--min_generation", type=int, default=8)
    parser.add_argument("--max_generation", type=int, default=16)
    parser.add_argument("--ppo_epochs", type=int, default=10)
    parser.add_argument("--use_score_scaling", type=bool, default=False)
    parser.add_argument("--use_score_normalization", type=bool, default=False)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--max_instruction_length", type=int, default=256)
    parser.add_argument("--project_name", type=str, default="trl_ppo")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--mini_batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logging_level", type=str, default="DEBUG")
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-v0.3")
    parser.add_argument("--reward_model_name", type=str, default="weqweasdas/hh_rlhf_rm_open_llama_3b")
    parser.add_argument("--run_name", type=str, default="baseline")

    args = parser.parse_args()

    main(**args.__dict__)