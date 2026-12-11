"""
Train one reward model for the GazeRM experiment on OASST1 preference pairs.

A matched pair is two runs of this script that differ only in --mode (plain / gaze): same seed, hence
the same adapter and head initialisation and the same order of the same training pairs.

    python experiments/scripts/train_gaze_rm.py --mode gaze --seed 0 --output_dir models/gaze_rm/gaze_s0 \
        --base_model unsloth/mistral-7b-v0.3 --gaze_model_path models/gaze_predictor/model.pth

Hyperparameters default to the documented command of the original code (learning rate 5e-5, cosine
schedule down to 0.7 of it after 1% warm-up, 2 epochs, batches of 8 pairs, AdamW with weight decay 0.1,
LoRA r 8 / alpha 32 / dropout 0.1, projector dropout 0.1 and 0.3, inputs cut at 1350 tokens). There is
no checkpoint selection: the model after the last step is the model.

A batch's gradient is summed over groups of --pairs_per_forward pairs, longest first. It is the same
gradient as from all 8 pairs at once, but the memory needed is set by one group. With gaze an input is
up to 2,435 positions long (its tokens plus one vector per word), and 8 pairs of that length at once
don't fit in the memory of one GPU.

Writes into --output_dir: adapter/, head.pt, tokenizer/, model.json (what GazeRewardModel.load needs),
config.json, train_log.jsonl and, last, metrics.json, whose presence marks the run as complete.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import set_seed

from abcrl.gaze_rm import MODES, GazeRewardModel, load_pairs

N_REFERENCE = 8


def lr_factor(step, total_steps, warmup_ratio, min_lr_ratio):
    """Linear warm-up, then a cosine from 1 down to min_lr_ratio (the original code's schedule)."""
    warmup = int(total_steps * warmup_ratio)
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def pair_loss(chosen, rejected):
    """The preference loss of TRL's RewardTrainer."""
    return -torch.nn.functional.logsigmoid(chosen - rejected).mean()


def batch_groups(batch, pairs_per_forward):
    """The batch's pairs, the ones with the most tokens first, in the groups that go through the model together."""
    order = sorted(range(len(batch)), key=lambda i: -max(len(batch[i][0]["input_ids"]), len(batch[i][1]["input_ids"])))
    return [[batch[i] for i in order[start : start + pairs_per_forward]] for start in range(0, len(order), pairs_per_forward)]


def backward_batch(model, batch, pairs_per_forward):
    """Adds the gradient of the batch's mean pair loss, one group of pairs at a time. Returns (loss, accuracy)."""
    loss_sum, correct = 0.0, 0
    for group in batch_groups(batch, pairs_per_forward):
        chosen = model.forward_encoded([c for c, _ in group])
        rejected = model.forward_encoded([r for _, r in group])
        loss = -torch.nn.functional.logsigmoid(chosen - rejected).sum() / len(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"the loss is {loss.item()}")
        loss.backward()
        loss_sum += loss.item()
        correct += int((chosen > rejected).sum().item())
    return loss_sum, correct / len(batch)


def stress_test(model, train_inputs, eval_inputs, pairs_per_forward, eval_batch_size, device):
    """
    Pushes the largest inputs any training group and any evaluation batch can hold through the model, so
    that a memory problem shows at the start and not hours in. Leaves the random state, the gradients
    and the model untouched.
    """
    def longest(inputs, n):
        return sorted(inputs, key=lambda e: -model.input_length(e))[:n]

    def peak():
        return torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")

    result = {}
    # gaze features are cached per text, and a text's features differ in the last digits with the batch
    # they were computed in: the training must find the cache as it would without this test
    word_gaze = getattr(model, "_word_gaze", None)
    cache = None if word_gaze is None else dict(word_gaze[0].cache)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        group = longest(train_inputs, pairs_per_forward)
        start = time.time()
        # the same inputs as chosen and as rejected: both forward passes at the largest size
        loss = pair_loss(model.forward_encoded(group), model.forward_encoded(group))
        loss.backward()
        model.zero_grad(set_to_none=True)
        del loss
        result.update(train_positions=model.input_length(group[0]), train_seconds=time.time() - start, train_gb=peak())
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        batch = longest(eval_inputs, eval_batch_size)
        start = time.time()
        model.eval()
        with torch.no_grad():
            model.forward_encoded(batch)
        model.train()
        result.update(eval_positions=model.input_length(batch[0]), eval_seconds=time.time() - start, eval_gb=peak())
    if word_gaze is not None:
        word_gaze[0].cache = cache
    print(
        f"stress test: training, {len(group)} inputs of {result['train_positions']} positions (the longest of "
        f"{len(train_inputs)}) as chosen and as rejected: {result['train_seconds']:.1f}s, peak memory {result['train_gb']:.1f} GB",
        flush=True,
    )
    print(
        f"stress test: evaluation, {len(batch)} inputs of {result['eval_positions']} positions (the longest of "
        f"{len(eval_inputs)}): {result['eval_seconds']:.1f}s, peak memory {result['eval_gb']:.1f} GB",
        flush=True,
    )
    return result


@torch.no_grad()
def evaluate(model, encoded, batch_size):
    """Share of pairs whose chosen reply scores higher (a tie counts as wrong), and the score spread."""
    model.eval()
    chosen, rejected = [], []
    # longest first, so that an out-of-memory error would come at once
    order = sorted(range(len(encoded)), key=lambda i: -max(len(encoded[i][0]["input_ids"]), len(encoded[i][1]["input_ids"])))
    for start in range(0, len(order), batch_size):
        batch = [encoded[i] for i in order[start : start + batch_size]]
        chosen.append(model.forward_encoded([c for c, _ in batch]).float().cpu())
        rejected.append(model.forward_encoded([r for _, r in batch]).float().cpu())
    model.train()
    chosen, rejected = torch.cat(chosen), torch.cat(rejected)
    return {
        "accuracy": (chosen > rejected).float().mean().item(),
        "loss": pair_loss(chosen, rejected).item(),
        "n_pairs": len(order),
        "score_mean": torch.cat([chosen, rejected]).mean().item(),
        "score_std": torch.cat([chosen, rejected]).std().item(),
    }


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    for name in ["metrics.json", "train_log.jsonl"]:
        if os.path.exists(os.path.join(args.output_dir, name)):
            os.remove(os.path.join(args.output_dir, name))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    set_seed(args.seed)
    model = GazeRewardModel.create(
        args.base_model, args.mode, device, dtype, tokenizer=args.tokenizer,
        gaze_model_path=args.gaze_model_path,
        lora={"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        fp_dropout=tuple(args.fp_dropout), max_tokens=args.max_tokens,
    )
    if not args.no_gradient_checkpointing:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in trainable)
    n_trainable = sum(p.numel() for p in trainable)
    print(f"{args.mode} reward model on {device}: {n_trainable / 1e6:.2f}M trained parameters", flush=True)

    all_pairs = load_pairs()
    pairs = dict(all_pairs)
    if args.max_train_pairs:
        pairs["train"] = pairs["train"][: args.max_train_pairs]
    if args.max_eval_pairs:
        pairs["validation"] = pairs["validation"][: args.max_eval_pairs]
        pairs["test"] = pairs["test"][: args.max_eval_pairs]
    encode = model.encoder.encode
    encoded = {
        split: [(encode(p["question"], p["chosen"]), encode(p["question"], p["rejected"])) for p in rows]
        for split, rows in pairs.items()
    }
    reference = [{"question": p["question"], "answer": p["chosen"]} for p in pairs["test"][:N_REFERENCE]]
    n_train = len(encoded["train"])
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    run_steps = min(total_steps, args.max_steps) if args.max_steps else total_steps

    config = {
        **vars(args), "n_trainable": n_trainable, "total_steps": total_steps,
        **{f"n_{split}": len(rows) for split, rows in pairs.items()},
        "device": str(device), "torch": torch.__version__,
    }
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps, args.warmup_ratio, args.min_lr_ratio)
    )

    stress = None
    if args.stress_test:
        # a shortened run evaluates on a few pairs only; the test still takes the longest of them all
        if args.max_eval_pairs:
            eval_inputs = [
                encode(p["question"], p[side])
                for split in ["validation", "test"] for p in all_pairs[split] for side in ["chosen", "rejected"]
            ]
        else:
            eval_inputs = [e for split in ["validation", "test"] for pair in encoded[split] for e in pair]
        train_inputs = [e for pair in encoded["train"] for e in pair]
        stress = stress_test(model, train_inputs, eval_inputs, args.pairs_per_forward, args.eval_batch_size, device)

    # the order of the training pairs depends on the seed alone, not on how many random numbers the model drew
    order_rng = np.random.default_rng(args.seed)
    log_path = os.path.join(args.output_dir, "train_log.jsonl")
    evals, step, start, positions, window = [], 0, time.time(), 0, []
    for epoch in range(args.epochs):
        order = order_rng.permutation(n_train)
        for batch_start in range(0, n_train, args.batch_size):
            if step >= run_steps:
                break
            batch = [encoded["train"][i] for i in order[batch_start : batch_start + args.batch_size]]
            try:
                loss, accuracy = backward_batch(model, batch, args.pairs_per_forward)
            except RuntimeError as error:
                raise RuntimeError(f"step {step + 1}: {error}") from error
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            positions += sum(len(e["input_ids"]) for pair in batch for e in pair)
            window.append(loss)
            if step % args.log_every == 0 or step == run_steps:
                row = {
                    "step": step, "epoch": epoch + batch_start / n_train, "loss": float(np.mean(window)),
                    "accuracy": accuracy, "grad_norm": grad_norm,
                    "lr": scheduler.get_last_lr()[0], "seconds": time.time() - start, "tokens": positions,
                }
                if device.type == "cuda":
                    row["memory/peak_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
                with open(log_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"step {step}/{run_steps} loss {row['loss']:.4f} lr {row['lr']:.2e} "
                    f"{row['seconds'] / step:.2f}s/step",
                    flush=True,
                )
                window = []
        if step < steps_per_epoch * (epoch + 1):
            break  # a shortened run stopped inside this epoch
        evals.append({"epoch": epoch + 1, "step": step, "validation": evaluate(model, encoded["validation"], args.eval_batch_size)})
        print(f"epoch {epoch + 1}: validation accuracy {evals[-1]['validation']['accuracy']:.4f}", flush=True)

    train_seconds = time.time() - start
    final = {split: evaluate(model, encoded[split], args.eval_batch_size) for split in ["validation", "test"]}
    model.save(args.output_dir, reference)
    print(
        f"saved; scoring the {len(reference)} reference examples with gaze features from the cache instead of fresh "
        f"ones moves a score by at most {model.reference_gap_with_cached_gaze:.4f}",
        flush=True,
    )
    metrics = {
        "mode": args.mode, "seed": args.seed, "steps": step, "total_steps": total_steps,
        "complete": step == total_steps, "train_seconds": train_seconds, "tokens": positions,
        "epochs": evals, **final,
    }
    if device.type == "cuda":
        metrics["memory/peak_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
    if stress is not None:
        metrics["stress"] = stress
        if device.type == "cuda":
            # the peak counter was reset after the stress test's training part
            metrics["memory/peak_gb"] = max(metrics["memory/peak_gb"], stress["train_gb"])
    if step < total_steps:
        # a shortened run: what the full schedule would take at this speed per token
        total_tokens = args.epochs * sum(len(e["input_ids"]) for pair in encoded["train"] for e in pair)
        metrics["projected_hours"] = train_seconds / max(positions, 1) * total_tokens / 3600
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(
        f"done: {step} steps in {train_seconds / 60:.1f} min, validation accuracy "
        f"{final['validation']['accuracy']:.4f}, test accuracy {final['test']['accuracy']:.4f}",
        flush=True,
    )
    return metrics


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=MODES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="unsloth/mistral-7b-v0.3")
    parser.add_argument("--tokenizer", type=str, default=None, help="defaults to the base model's")
    parser.add_argument("--gaze_model_path", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "float32"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min_lr_ratio", type=float, default=0.7)
    parser.add_argument("--warmup_ratio", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--fp_dropout", type=float, nargs=2, default=[0.1, 0.3])
    parser.add_argument("--max_tokens", type=int, default=1350)
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--pairs_per_forward", type=int, default=2,
                        help="pairs of a batch that go through the model together; changes memory and speed, not the gradient")
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=20)
    # shortened runs for smoke tests
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--max_train_pairs", type=int, default=0)
    parser.add_argument("--max_eval_pairs", type=int, default=0)
    parser.add_argument("--stress_test", action="store_true",
                        help="first push the longest inputs through, so that a memory problem shows at once")
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.mode != "plain" and arguments.gaze_model_path is None:
        build_parser().error("--gaze_model_path is required for the gaze and shuffled modes")
    main(arguments)
