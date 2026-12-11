"""
Pairwise accuracy of reward models on single-turn Anthropic HH-RLHF test pairs
(score(chosen) > score(rejected)), to check the RMs before using them for RL.

Example:
    python experiments/scripts/eval_reward_models.py \
        --model Ray2333/gpt2-large-helpful-reward_model:hh \
        --model OpenAssistant/reward-model-deberta-v3-large-v2:pair
"""

import argparse
import json
import os
import re

import numpy as np
import torch

from abcrl.datasets.hh_prompts import load_hh_split
from abcrl.reward_modelling.hf_reward_model import RewardModel


def load_pairs(data_dir, n):
    ds = load_hh_split(data_dir, "test")
    ds = ds.filter(lambda x: x["chosen"].count("Human:") == 1, batched=False)
    pairs = []
    for example in ds:
        chosen = re.search(r"\s*Human:\s*(.*?)\s*Assistant:\s*(.*)", example["chosen"], re.DOTALL)
        rejected = re.search(r"\s*Human:\s*(.*?)\s*Assistant:\s*(.*)", example["rejected"], re.DOTALL)
        if chosen and rejected and chosen.group(2).strip() != rejected.group(2).strip():
            pairs.append((chosen.group(1).strip(), chosen.group(2).strip(), rejected.group(2).strip()))
        if len(pairs) == n:
            break
    return pairs


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_pairs(args.data_dir, args.n_pairs)
    instructions = [p[0] for p in pairs]
    results = {"n_pairs": len(pairs), "data_dir": args.data_dir}
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    for spec in args.model:
        name, input_format = spec.rsplit(":", 1)
        model = RewardModel(name, input_format, device, dtype, max_length=args.max_length)
        torch.cuda.reset_peak_memory_stats()
        chosen = model.score(instructions, [p[1] for p in pairs], batch_size=args.batch_size)
        rejected = model.score(instructions, [p[2] for p in pairs], batch_size=args.batch_size)
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        correct = (chosen > rejected).float().numpy()
        accuracy = correct.mean()
        stderr = correct.std() / np.sqrt(len(correct))
        results[name] = {
            "accuracy": float(accuracy),
            "stderr": float(stderr),
            "chosen_mean": chosen.mean().item(),
            "rejected_mean": rejected.mean().item(),
            "score_std": torch.cat([chosen, rejected]).std().item(),
        }
        print(f"{name}: accuracy {accuracy:.3f} +- {stderr:.3f} on {len(pairs)} pairs", flush=True)
        del model
        torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="name:format, format in {hh, pair, raft}")
    parser.add_argument("--data_dir", type=str, default="helpful-base")
    parser.add_argument("--n_pairs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--out", type=str, default=None)
    main(parser.parse_args())
