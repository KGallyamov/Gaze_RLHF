"""
Checks the runs of a short test (one per arm, same seed, a few PPO steps) before a full sweep:
    - every arm finished and has exactly the evals asked for;
    - every arm started from the same evaluation (identical step-0 scores);
    - every arm trained on the same batches;
    - the per-token rewards handed to PPO add up to the reward model's score (to beta x the score
      for the published-placement arm, as in the paper's earlier public code);
    - the dense arms logged their weights, and each run saved a trained LoRA adapter and value head.

    python experiments/scripts/check_smoke.py experiments/runs_smoke --arms rlhf gaze-softmax ... --eval_steps 0 1 2 4

With --own_reward_models (the GazeRM experiment, where every run has its own reward model), the step-0
reward-model scores are not compared between arms; instead each run's rewards must be its reward
model's scores standardised with the step-0 mean and spread it recorded.
"""

import argparse
import json
import os

WEIGHT_KEYS = {"gaze-softmax": "gaze", "gaze_shuffled-softmax": "gaze", "gaze-proportional": "gaze",
               "abc": "abc", "published": "published"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(condition, message, failures):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs_dir")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--eval_steps", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--skip_weights", action="store_true", help="don't look for saved models")
    parser.add_argument("--own_reward_models", action="store_true",
                        help="the runs differ in their reward model (GazeRM experiment)")
    parser.add_argument("--step0_tolerance", type=float, default=1e-4,
                        help="largest spread of the step-0 scores between arms that counts as identical")
    args = parser.parse_args()

    failures, runs = [], {}
    for arm in args.arms:
        run_dir = os.path.join(args.runs_dir, f"{arm}_b{args.beta}_s{args.seed}")
        try:
            with open(os.path.join(run_dir, "config.json")) as f:
                config = json.load(f)
            runs[arm] = {
                "dir": run_dir, "config": config,
                "evals": read_jsonl(os.path.join(run_dir, "eval.jsonl")),
                "metrics": read_jsonl(os.path.join(run_dir, "metrics.jsonl")),
                "samples": read_jsonl(os.path.join(run_dir, "samples.jsonl")),
            }
        except OSError as error:
            check(False, f"{arm}: logs are missing ({error})", failures)
    if failures:
        raise SystemExit("SMOKE CHECK FAILED")

    print("Evals and steps")
    for arm, run in runs.items():
        steps = [m["step"] for m in run["metrics"]]
        eval_steps = [e["step"] for e in run["evals"]]
        check(steps == list(range(1, run["config"]["max_steps"] + 1)), f"{arm}: PPO steps {steps}", failures)
        check(eval_steps == args.eval_steps, f"{arm}: evals at steps {eval_steps}", failures)

    print("Same starting point and same batches for every arm")
    for key in ["eval/holdout_mean"] if args.own_reward_models else ["eval/holdout_mean", "eval/reward_mean"]:
        values = {arm: run["evals"][0][key] for arm, run in runs.items() if run["evals"]}
        spread = max(values.values()) - min(values.values())
        check(
            spread < args.step0_tolerance,
            f"step-0 {key}: {min(values.values()):.5f} to {max(values.values()):.5f} across arms",
            failures,
        )
    batches = {arm: tuple(m["tokens/queries_len_mean"] for m in run["metrics"]) for arm, run in runs.items()}
    check(len(set(batches.values())) == 1, "prompt lengths per step are identical across arms", failures)

    print("Rewards handed to PPO")
    for arm, run in runs.items():
        share = args.beta if arm == "published" else 1.0
        worst = max(
            abs(m["env/token_reward_sum_mean"] - share * m["env/reward_mean"]) for m in run["metrics"]
        )
        check(worst < 2e-3, f"{arm}: token rewards sum to {share:g} x the score (largest gap {worst:.1e})", failures)
        kind = WEIGHT_KEYS.get(arm)
        if kind:
            top = [m.get(f"{kind}/max_weight_mean") for m in run["metrics"]]
            effective = [m.get(f"{kind}/effective_tokens_mean") for m in run["metrics"]]
            logged = None not in top and None not in effective
            text = f"top token {top[0]:.2f}, effective tokens {effective[0]:.1f}" if logged else "not logged"
            check(logged, f"{arm}: weights at step 1: {text}", failures)
            example = [s for s in run["samples"] if f"{kind}_example" in s]
            check(bool(example), f"{arm}: a weighted example response is in samples.jsonl", failures)
    if args.own_reward_models:
        print("Each run's own reward model")
        for arm, run in runs.items():
            try:
                with open(os.path.join(run["dir"], "reward_scale.json")) as f:
                    scale = json.load(f)
            except OSError:
                check(False, f"{arm}: no reward_scale.json, so its rewards weren't standardised", failures)
                continue
            first = run["evals"][0]
            recorded = abs(scale["shift"] - first["eval/reward_mean"]) < 1e-6 and abs(scale["scale"] - first["eval/reward_std"]) < 1e-6
            worst = max(
                abs(m["env/reward_mean"] - (m["env/reward_raw_mean"] - scale["shift"]) / scale["scale"])
                for m in run["metrics"]
            )
            check(
                recorded and scale["scale"] > 0 and worst < 1e-3,
                f"{arm}: rewards are (score - {scale['shift']:.3f}) / {scale['scale']:.3f}, the step-0 mean and "
                f"spread of `{os.path.basename(os.path.normpath(run['config']['reward_model']))}` (largest gap {worst:.1e})",
                failures,
            )
            expected = f"{run['config']['reward_arm']}_s{args.seed}"
            check(os.path.basename(os.path.normpath(run["config"]["reward_model"])) == expected,
                  f"{arm}: it used the reward model `{expected}`", failures)
        spread = {arm: run["evals"][0]["eval/reward_std"] for arm, run in runs.items() if run["evals"]}
        print("  note  raw score spread at step 0: " + ", ".join(f"{arm} {value:.3f}" for arm, value in spread.items()))
    if "published" in runs and runs["published"]["samples"]:
        seen = runs["published"]["samples"][0].get("published_gaze_input", "")
        print(f"  note  published arm, text its gaze model was given (expected to be garbled): {seen[:100]!r}")

    if not args.skip_weights:
        from safetensors.torch import load_file

        print("Saved weights")
        for arm, run in runs.items():
            model_dir = os.path.join(run["dir"], "model")
            try:
                tensors = load_file(os.path.join(model_dir, "adapter_model.safetensors"))
            except OSError:
                check(False, f"{arm}: no adapter in {model_dir}", failures)
                continue
            lora_b = [t for name, t in tensors.items() if "lora_B" in name]
            trained = sum(int(t.abs().sum() > 0) for t in lora_b)
            has_head = os.path.exists(os.path.join(model_dir, "pytorch_model.bin"))
            check(
                trained == len(lora_b) > 0 and has_head,
                f"{arm}: {trained}/{len(lora_b)} LoRA B matrices trained, value head saved: {has_head}",
                failures,
            )

    if failures:
        raise SystemExit(f"SMOKE CHECK FAILED ({len(failures)} problems)")
    print("All smoke checks passed.")


if __name__ == "__main__":
    main()
