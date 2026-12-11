"""
The reward models of the GazeRM experiment, pair by pair: accuracy on OASST1's held-out preference
pairs with and without gaze features, and the paired difference over seeds.

    python experiments/analysis/rm_pairs.py models/gaze_rm --seeds 0 1 2 3 4 5 6 7 [--out summary.md]

With --smoke it instead reports what shortened runs say about the full training: time, memory and that
every trained part moved.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
from scipy import stats


def read(model_dir, name):
    with open(os.path.join(model_dir, name)) as f:
        return json.load(f)


def interval(diffs, level=0.95):
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) < 2:
        return float(diffs.mean()), float("nan")
    half = stats.t.ppf((1 + level) / 2, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
    return float(diffs.mean()), float(half)


def table(rm_dir, seeds, modes, treatment, control):
    rows, missing = {}, []
    for seed in seeds:
        for mode in modes:
            model_dir = os.path.join(rm_dir, f"{mode}_s{seed}")
            try:
                metrics = read(model_dir, "metrics.json")
            except OSError:
                missing.append(f"{mode}_s{seed}")
                continue
            if not metrics["complete"]:
                missing.append(f"{mode}_s{seed} (shortened run)")
                continue
            rows[(seed, mode)] = metrics
    lines = [f"# Reward models in {rm_dir}", ""]
    if missing:
        lines += ["Not trained or not complete: " + ", ".join(missing) + ".", ""]
    lines += [
        "Accuracy = share of held-out preference pairs in which the reply annotators preferred scores higher.",
        "",
        "| Seed | " + " | ".join(f"{mode}: validation | {mode}: test" for mode in modes) + f" | test, {treatment} − {control} |",
        "|---|" + "---|---|" * len(modes) + "---|",
    ]
    diffs = {"validation": [], "test": []}
    for seed in seeds:
        if not all((seed, mode) in rows for mode in modes):
            continue
        cells = []
        for mode in modes:
            cells += [f"{rows[(seed, mode)]['validation']['accuracy']:.4f}", f"{rows[(seed, mode)]['test']['accuracy']:.4f}"]
        for split in diffs:
            diffs[split].append(rows[(seed, treatment)][split]["accuracy"] - rows[(seed, control)][split]["accuracy"])
        lines.append(f"| {seed} | " + " | ".join(cells) + f" | {diffs['test'][-1]:+.4f} |")
    summary = {"rm_dir": rm_dir, "n_pairs": len(diffs["test"]), "missing": missing}
    if diffs["test"]:
        lines.append("")
        for split, n in [("test", rows[next(iter(rows))]["test"]["n_pairs"]), ("validation", rows[next(iter(rows))]["validation"]["n_pairs"])]:
            mean, half = interval(diffs[split])
            summary[split] = {"diff": mean, "low": mean - half, "high": mean + half}
            lines.append(
                f"{treatment} − {control}, {split} accuracy ({n} pairs): **{mean:+.4f}**, 95% paired t-interval "
                f"[{mean - half:+.4f}, {mean + half:+.4f}] over {len(diffs[split])} seeds."
            )
        hours = {mode: np.mean([m["train_seconds"] for (s, md), m in rows.items() if md == mode]) / 3600 for mode in modes}
        lines += ["", "Training time per model: " + ", ".join(f"{mode} {h:.2f} h" for mode, h in hours.items()) + "."]
    return lines, summary


MEMORY_SHARE = 0.85  # of the smallest GPU's memory; the rest is for PyTorch's own overhead


def smallest_gpu_gb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        return min(float(line) for line in out.stdout.split()) / 1024
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def smoke(rm_dir, seeds, modes, gpu_gb):
    import torch
    from safetensors.torch import load_file

    failures, lines = [], []

    def check(condition, message):
        lines.append(("  ok    " if condition else "  FAIL  ") + message)
        if not condition:
            failures.append(message)

    total_hours = 0.0
    for seed in seeds:
        for mode in modes:
            name = f"{mode}_s{seed}"
            model_dir = os.path.join(rm_dir, name)
            try:
                metrics = read(model_dir, "metrics.json")
            except OSError:
                check(False, f"{name}: no metrics.json (see {model_dir}/stdout.log)")
                continue
            with open(os.path.join(model_dir, "train_log.jsonl")) as f:
                log = [json.loads(line) for line in f if line.strip()]
            check(all(np.isfinite(row["loss"]) for row in log) and len(log) > 0,
                  f"{name}: {metrics['steps']} steps, loss {log[0]['loss']:.3f} -> {log[-1]['loss']:.3f}")
            adapter = load_file(os.path.join(model_dir, "adapter", "adapter_model.safetensors"))
            lora_b = [t for key, t in adapter.items() if "lora_B" in key]
            check(len(lora_b) > 0 and all(t.abs().sum() > 0 for t in lora_b), f"{name}: all {len(lora_b)} LoRA B matrices trained")
            head = torch.load(os.path.join(model_dir, "head.pt"), map_location="cpu", weights_only=True)
            if mode == "plain":
                check(sorted(head) == ["score.weight"], f"{name}: the head file holds the score head only")
            else:
                # both LayerNorms start at exactly one, so any training shows
                moved = not torch.equal(head["norm.weight"], torch.ones_like(head["norm.weight"])) and not torch.equal(
                    head["projector.1.weight"], torch.ones_like(head["projector.1.weight"])
                )
                check(moved, f"{name}: the gaze projector and its norms moved from their initial values")
            hours = metrics.get("projected_hours", metrics["train_seconds"] / 3600)
            total_hours += hours
            peak = metrics.get("memory/peak_gb", float("nan"))
            stress = metrics.get("stress")
            check(stress is not None, f"{name}: the longest inputs went through at the start"
                  + ("" if stress is None else f" ({stress['train_positions']} positions in training, {stress['eval_positions']} in evaluation)"))
            if gpu_gb is None or not np.isfinite(peak):
                lines.append(f"  note  {name}: peak memory {peak:.1f} GB (not compared with a GPU: no GPU run or no nvidia-smi)")
            else:
                check(peak <= MEMORY_SHARE * gpu_gb,
                      f"{name}: peak memory {peak:.1f} GB, within {100 * MEMORY_SHARE:.0f}% of the smallest GPU's {gpu_gb:.1f} GB")
            lines.append(
                f"  note  {name}: {metrics['train_seconds'] / max(metrics['steps'], 1):.2f} s/step here; the full "
                f"training would take about {hours:.1f} h"
            )
    per_pair = total_hours / max(len(seeds), 1)
    lines.append(f"  note  one matched pair: about {per_pair:.1f} GPU-hours, plus evaluation")
    return lines, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rm_dir")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--modes", type=str, nargs="+", default=["plain", "gaze"])
    parser.add_argument("--treatment", type=str, default="gaze")
    parser.add_argument("--control", type=str, default="plain")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu_memory_gb", type=float, default=None, help="for the smoke check; default: the smallest GPU here")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.smoke:
        lines, failures = smoke(args.rm_dir, args.seeds, args.modes, args.gpu_memory_gb or smallest_gpu_gb())
        print("\n".join(lines))
        if failures:
            raise SystemExit(f"REWARD-MODEL SMOKE CHECK FAILED ({len(failures)} problems)")
        return
    lines, summary = table(args.rm_dir, args.seeds, args.modes, args.treatment, args.control)
    print("\n".join(lines))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
