"""
PPO with the sequence reward redistributed over response tokens, to test GazeDistrib against
matched controls.

Every method uses the same reward model; they differ only in where its score is placed:
    rlhf           the whole score on the last token (sparse baseline)
    gaze           (1 - beta) on the last token, beta spread by predicted total reading time (Eq. 1)
    gaze_shuffled  as gaze, but each response's gaze weights are randomly permuted over its tokens
    uniform        (1 - beta) on the last token, beta spread evenly over the tokens
    abc            (1 - beta) on the last token, beta spread by the reward model's last-layer attention
                   from its final token (ABC, Chan et al. 2024); needs a "raft" RM with the policy's
                   tokenizer, as in ABC
    published      what the paper's earlier public code computed for its gaze method: beta of the
                   score, nearly all of it on one token unrelated to the response, and nothing on the
                   last token (abcrl/gaze/published.py). An arm for comparison, not a gaze method.

The GazeRM experiment is the other way round: the placement is fixed (rlhf) and the runs differ in the
reward model, one trained with predicted gaze features and its matched twin without
(--reward_format gazerm, --reward_arm, --reward_normalise step0; see experiments/scripts/train_gaze_rm.py).
One more arm puts GazeDistrib on that experiment's baseline: the plain reward model's standardised score,
placed by predicted gaze (--method gaze with --reward_format gazerm).

Policy quality is tracked with a hold-out reward model that is never trained on: on each training
batch (the paper's "validation score") and on a fixed set of HH-RLHF test prompts every
`eval_dense_every` steps up to `eval_dense_until`, then every `eval_every` steps.

Example:
    python experiments/scripts/rlhf_gaze.py --method gaze --seed 0 \
        --gaze_model_path models/gaze_predictor/model.pth
"""

import argparse
import datetime
import json
import os
import time

import numpy as np
import torch
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import AutoModelForCausalLMWithValueHead, PPOConfig

from abcrl.datasets import build_hh_prompts, collator
from abcrl.gaze import TRT, GazePredictor, gaze_distribution, get_token_char_spans
from abcrl.gaze.published import PublishedPlacement
from abcrl.reward_modelling.hf_reward_model import RewardModel
from abcrl.rl.ppo import PPOTrainerABC

METHODS = ["rlhf", "gaze", "gaze_shuffled", "uniform", "abc", "published"]


def token_rewards(method, score, n_tokens, beta, weights=None, generator=None):
    """
    Place a sequence score on the response tokens. The result sums to `score`, except for
    "published", which sums to beta * score as in the paper's earlier public code.
    """
    reward = torch.zeros(n_tokens)
    if method == "rlhf":
        reward[-1] = score
        return reward
    if method == "published":
        return beta * score * weights
    if method == "uniform":
        weights = torch.full((n_tokens,), 1.0 / n_tokens)
    elif method == "gaze_shuffled":
        weights = weights[torch.randperm(n_tokens, generator=generator)]
    elif method not in ["gaze", "abc"]:
        raise ValueError(method)
    reward[-1] += (1 - beta) * score
    return reward + beta * score * weights


def scalar_stats(stats):
    out = {}
    for key, value in stats.items():
        if isinstance(value, (int, float, np.floating, np.integer)):
            out[key] = float(value)
        elif isinstance(value, (np.ndarray, torch.Tensor)) and np.size(value) == 1:
            out[key] = float(np.asarray(value).reshape(-1)[0])
    return out


def is_eval_step(step, max_steps, every, dense_every=0, dense_until=0):
    """Evals come every `dense_every` steps up to `dense_until`, then every `every` steps, and at the end."""
    if step == max_steps or step % every == 0:
        return True
    return dense_every > 0 and step <= dense_until and step % dense_every == 0


def write_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def main(args):
    assert args.method in METHODS
    set_seed(args.seed)
    method_name = args.method
    if args.method.startswith("gaze"):
        method_name += f"-{args.gaze_scheme}"
    run_name = args.run_name or (
        f"{method_name}_b{args.beta}_s{args.seed}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    )
    run_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Run: {run_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.policy_model, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_hh_prompts(
        tokenizer, "train", args.prompt_format, args.max_instruction_length
    )
    # the same evaluation prompts for every run, whatever the training seed
    eval_set = build_hh_prompts(
        tokenizer, "test", args.prompt_format, args.max_instruction_length
    ).shuffle(seed=args.eval_data_seed)
    eval_set = eval_set.select(range(min(args.n_eval_prompts, len(eval_set))))
    print(f"Train prompts: {len(dataset)}, eval prompts: {len(eval_set)}", flush=True)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if args.load_in_4bit:
        model_kwargs = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        }
    else:
        model_kwargs = {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        args.policy_model, peft_config=lora_config, **model_kwargs
    )
    # keep the trainable LoRA and value-head weights in fp32; PEFT casts activations to match
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.config.pad_token_id = tokenizer.pad_token_id

    config = PPOConfig(
        model_name=args.policy_model,
        learning_rate=args.l_rate,
        log_with="wandb" if args.wandb_project else None,
        tracker_project_name=args.wandb_project or "trl",
        ppo_epochs=args.ppo_epochs,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        init_kl_coef=args.init_kl_coef,
        adap_kl_ctrl=not args.fixed_kl,
        # True makes TRL 0.7.4 run gc.collect() around every minibatch: ~9x slower, same results
        optimize_device_cache=False,
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = PPOTrainerABC(
        config=config,
        model=model,
        ref_model=None,
        tokenizer=tokenizer,
        dataset=dataset,
        data_collator=collator,
    )
    device = trainer.accelerator.device
    print(f"Policy on {next(trainer.model.parameters()).device}", flush=True)

    if args.reward_format == "gazerm":
        # a reward model trained by train_gaze_rm.py; it refuses to load if anything is missing
        from abcrl.gaze_rm import GazeRMScorer

        reward_model = GazeRMScorer(
            args.reward_model, device, args.gaze_model_path,
            torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        print(
            f"Reward model {args.reward_model} ({reward_model.model.mode}) reproduces its recorded scores "
            f"(largest gap {reward_model.model.reference_gap:.4f})",
            flush=True,
        )
    else:
        reward_model = RewardModel(args.reward_model, args.reward_format, device, torch.bfloat16)
    # an RM with the policy's vocabulary scores the policy's own response tokens, as in ABC, so its
    # attention lines up with the response token for token
    same_vocab = (
        args.reward_format == "raft" and reward_model.tokenizer.get_vocab() == tokenizer.get_vocab()
    )
    if args.method == "abc" and not same_vocab:
        raise ValueError("abc needs a --reward_format raft reward model with the policy's tokenizer")
    holdout_model = RewardModel(args.holdout_model, args.holdout_format, device, torch.float32)
    gaze_model, published = None, None
    if args.method.startswith("gaze"):
        gaze_model = GazePredictor(
            args.gaze_model_path, segmentation=args.gaze_segmentation, device=device
        )
    elif args.method == "published":
        published = PublishedPlacement(
            GazePredictor(args.gaze_model_path, device=device), args.published_tokenizer
        )
    shuffle_generator = torch.Generator().manual_seed(args.seed)
    weight_kind = args.method if args.method in ["abc", "published"] else "gaze"

    generation_kwargs = {
        "min_length": -1,
        "top_k": 0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": args.repetition_penalty,
        "max_new_tokens": args.max_generation,
        "min_new_tokens": args.min_generation,
    }

    def generate(queries, batch_size):
        responses = trainer.generate(
            queries, batch_size=batch_size, return_prompt=False, **generation_kwargs
        )
        texts = [tokenizer.decode(r, skip_special_tokens=True) for r in responses]
        return responses, texts

    def gaze_weights_for(responses, texts):
        features = gaze_model.token_features(texts, tokenizer, [r.tolist() for r in responses])
        return [
            gaze_distribution(f[:, TRT], args.gaze_scheme, args.gaze_temperature)
            for f in features
        ]

    def rm_ids(responses):
        """The responses as the reward model reads them: the policy's tokens without the final EOS."""
        if not same_vocab:
            return None
        return [
            r.tolist()[:-1] if r[-1].item() == tokenizer.eos_token_id else r.tolist() for r in responses
        ]

    def abc_weights_for(instructions, texts, responses):
        scores, attention = reward_model.score_with_attention(
            instructions, texts, response_ids=rm_ids(responses)
        )
        weights = []
        for row, response in zip(attention, responses):
            # a final EOS isn't shown to the reward model, so it gets no weight
            w = torch.zeros(len(response))
            w[: len(row)] = row
            if w.sum() <= 0:
                w[-1] = 1.0
            weights.append(w / w.sum())
        return scores, weights

    def evaluate(step):
        start = time.time()
        queries = list(eval_set["input_ids"])
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(args.eval_seed)
            responses, texts = generate(queries, args.eval_gen_batch_size)
        instructions = list(eval_set["instruction"])
        rm_scores = reward_model.score(instructions, texts, response_ids=rm_ids(responses))
        holdout_scores = holdout_model.score(instructions, texts)
        row = {
            "step": step,
            "eval/reward_mean": rm_scores.mean().item(),
            "eval/holdout_mean": holdout_scores.mean().item(),
            "eval/holdout_std": holdout_scores.std().item(),
            "eval/response_tokens_mean": float(np.mean([len(r) for r in responses])),
            "eval/eos_fraction": float(
                np.mean([r[-1].item() == tokenizer.eos_token_id for r in responses])
            ),
            "eval/time": time.time() - start,
        }
        if args.reward_normalise != "none":
            row["eval/reward_std"] = rm_scores.std().item()
        write_jsonl(os.path.join(run_dir, "eval.jsonl"), row)
        samples = {
            "step": step,
            "samples": [
                {"instruction": q, "response": t, "reward": r.item(), "holdout": h.item()}
                for q, t, r, h in list(zip(instructions, texts, rm_scores, holdout_scores))[: args.n_samples_logged]
            ],
        }
        weights = None
        if gaze_model is not None:
            weights = gaze_weights_for(responses[:1], texts[:1])[0]
        elif published is not None:
            weights = published.weights(responses[0].tolist())
            samples["published_gaze_input"] = published.sentence(responses[0].tolist())
        elif args.method == "abc":
            weights = abc_weights_for(instructions[:1], texts[:1], responses[:1])[1][0]
        if weights is not None:
            spans = get_token_char_spans(tokenizer, responses[0].tolist())
            samples[f"{weight_kind}_example"] = [
                [texts[0][s:e], round(w.item(), 4)] for (s, e), w in zip(spans, weights)
            ]
        write_jsonl(os.path.join(run_dir, "samples.jsonl"), samples)
        print(
            f"[eval step {step}] reward {row['eval/reward_mean']:.3f} "
            f"holdout {row['eval/holdout_mean']:.3f} len {row['eval/response_tokens_mean']:.1f} "
            f"({row['eval/time']:.0f}s)",
            flush=True,
        )
        return rm_scores

    # loading the gaze model draws from the global RNG, so reseed: for a given seed every method then
    # trains on the same batches (the dataloader draws its shuffle seed when iteration starts)
    set_seed(args.seed)
    step0_scores = evaluate(0)
    # "step0": rewards in units of the reward model's own spread over the untrained policy's responses
    # to the evaluation prompts, so that reward models with different scales weigh the same against
    # the KL penalty
    reward_shift, reward_scale = 0.0, 1.0
    if args.reward_normalise == "step0":
        reward_shift, reward_scale = step0_scores.mean().item(), step0_scores.std().item()
        if not reward_scale > 0:
            raise ValueError("the reward model gives every step-0 response the same score")
        with open(os.path.join(run_dir, "reward_scale.json"), "w") as f:
            json.dump({"shift": reward_shift, "scale": reward_scale, "n": len(step0_scores)}, f)
        print(f"Rewards are (score - {reward_shift:.4f}) / {reward_scale:.4f}", flush=True)
    step = 0
    while step < args.max_steps:
        for batch in trainer.dataloader:
            if step >= args.max_steps:
                break
            t0 = time.time()
            queries = batch["input_ids"]
            responses, texts = generate(queries, args.gen_batch_size)
            t_generate = time.time() - t0

            t1 = time.time()
            weights = None
            if args.method == "abc":
                scores, weights = abc_weights_for(batch["instruction"], texts, responses)
            else:
                scores = reward_model.score(batch["instruction"], texts, response_ids=rm_ids(responses))
            raw_scores = scores
            if args.reward_normalise != "none":
                scores = (scores - reward_shift) / reward_scale
            if gaze_model is not None:
                weights = gaze_weights_for(responses, texts)
            elif published is not None:
                weights = [published.weights(r.tolist()) for r in responses]
            holdout_scores = holdout_model.score(batch["instruction"], texts)
            rewards = [
                token_rewards(
                    args.method,
                    score.item(),
                    len(response),
                    args.beta,
                    None if weights is None else weights[i],
                    shuffle_generator,
                ).to(device)
                for i, (score, response) in enumerate(zip(scores, responses))
            ]
            t_reward = time.time() - t1

            t2 = time.time()
            stats = trainer.step(queries, responses, rewards)
            t_step = time.time() - t2
            step += 1

            row = {
                "step": step,
                "env/reward_mean": scores.mean().item(),
                "env/reward_std": scores.std().item(),
                "env/holdout_mean": holdout_scores.mean().item(),
                "env/holdout_std": holdout_scores.std().item(),
                "env/response_tokens_mean": float(np.mean([len(r) for r in responses])),
                # what PPO was given, summed over each response's tokens
                "env/token_reward_sum_mean": float(np.mean([r.sum().item() for r in rewards])),
                "time/generate": t_generate,
                "time/reward": t_reward,
                "time/ppo_step": t_step,
            }
            if device.type == "cuda":
                row["memory/peak_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
            if args.reward_normalise != "none":
                row["env/reward_raw_mean"] = raw_scores.mean().item()
                row["env/reward_raw_std"] = raw_scores.std().item()
            if weights is not None:
                row[f"{weight_kind}/max_weight_mean"] = float(np.mean([w.max().item() for w in weights]))
                row[f"{weight_kind}/effective_tokens_mean"] = float(
                    np.mean(
                        [torch.exp(-(w * torch.log(w.clamp_min(1e-12))).sum()).item() for w in weights]
                    )
                )
            row.update(scalar_stats(stats))
            write_jsonl(os.path.join(run_dir, "metrics.jsonl"), row)
            if args.wandb_project:
                batch["response"] = texts
                trainer.log_stats(stats, batch, [r.sum().cpu() for r in rewards])
            print(
                f"step {step}: reward {row['env/reward_mean']:.3f} holdout {row['env/holdout_mean']:.3f} "
                f"kl {row.get('objective/kl', float('nan')):.3f} len {row['env/response_tokens_mean']:.1f} "
                f"time gen {t_generate:.1f}s rew {t_reward:.1f}s ppo {t_step:.1f}s",
                flush=True,
            )
            if is_eval_step(
                step, args.max_steps, args.eval_every, args.eval_dense_every, args.eval_dense_until
            ):
                evaluate(step)

    if args.save_model:
        trainer.save_pretrained(os.path.join(run_dir, "model"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="rlhf", choices=METHODS)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=100)
    # policy
    parser.add_argument("--policy_model", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--prompt_format", type=str, default="chat", choices=["chat", "alpaca"])
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    # reward models
    parser.add_argument("--reward_model", type=str, default="Ray2333/gpt2-large-helpful-reward_model")
    parser.add_argument("--reward_format", type=str, default="hh", choices=["hh", "pair", "raft", "gazerm"])
    parser.add_argument("--reward_normalise", type=str, default="none", choices=["none", "step0"])
    parser.add_argument("--reward_arm", type=str, default="",
                        help="names the arm when arms differ by reward model (GazeRM experiment)")
    parser.add_argument("--holdout_model", type=str, default="OpenAssistant/reward-model-deberta-v3-large-v2")
    parser.add_argument("--holdout_format", type=str, default="pair", choices=["hh", "pair", "raft"])
    # gaze
    parser.add_argument("--gaze_model_path", type=str, default=None)
    parser.add_argument("--gaze_scheme", type=str, default="softmax", choices=["softmax", "proportional"])
    parser.add_argument("--gaze_temperature", type=float, default=1.0)
    parser.add_argument("--gaze_segmentation", type=str, default="whitespace", choices=["whitespace", "roberta"])
    # the "published" arm: the Mistral-7B-v0.3 tokenizer the earlier public code decoded responses with
    parser.add_argument("--published_tokenizer", type=str, default="unsloth/mistral-7b-v0.3")
    # PPO (defaults follow the paper's README / ABC)
    parser.add_argument("--l_rate", type=float, default=1.41e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--mini_batch_size", type=int, default=1)
    parser.add_argument("--ppo_epochs", type=int, default=10)
    parser.add_argument("--init_kl_coef", type=float, default=0.2)
    parser.add_argument("--fixed_kl", action="store_true")
    parser.add_argument("--min_generation", type=int, default=8)
    parser.add_argument("--max_generation", type=int, default=128)
    parser.add_argument("--max_instruction_length", type=int, default=256)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--gen_batch_size", type=int, default=16)
    # evaluation and logging
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--eval_dense_every", type=int, default=0, help="0 turns the denser early evals off")
    parser.add_argument("--eval_dense_until", type=int, default=0)
    parser.add_argument("--n_eval_prompts", type=int, default=128)
    parser.add_argument("--eval_gen_batch_size", type=int, default=32)
    parser.add_argument("--eval_seed", type=int, default=1234)
    parser.add_argument("--eval_data_seed", type=int, default=1234)
    parser.add_argument("--n_samples_logged", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="experiments/runs")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--save_model", action="store_true")
    args = parser.parse_args()
    if (args.method.startswith("gaze") or args.method == "published") and args.gaze_model_path is None:
        parser.error("--gaze_model_path is required for the gaze and published methods")
    if args.reward_format == "gazerm" and args.method not in ("rlhf", "gaze"):
        parser.error(
            "gazerm reward models are compared under the sparse reward (--method rlhf); the one dense "
            "placement planned on them is GazeDistrib (--method gaze)"
        )
    main(args)
