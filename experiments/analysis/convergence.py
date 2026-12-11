"""
Summarise rlhf_gaze.py runs: held-out validation curves, how fast and how far each arm improves,
contrasts between arms paired by seed, and t-intervals over seeds.

Validation score = the hold-out reward model's mean score on the fixed held-out prompts minus the
same score for the untrained policy (step 0, identical in every run). Per run:
    early   time-average of the validation score over steps 0..early_until (the primary outcome)
    auc     the same over the whole run
    final   mean of the last `final_evals` evals
Time-averages use the trapezoid rule over the logged evals, so they don't depend on how densely a
stretch of the run was evaluated.

The script refuses to mix runs that shouldn't be compared: every run must share one configuration
apart from arm and seed, have exactly the evals its configuration asks for, start from the same
step-0 score, and be the only run of its arm and seed. `summary.md` lists the runs behind every
number, and `curves.csv` / `curves_per_seed.csv` hold exactly what the figures show.

Example:
    python experiments/analysis/convergence.py --runs_dir experiments/runs_7b \
        --out_dir experiments/analysis/out_7b --two_stage
"""

import argparse
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# fixed arm order -> fixed categorical slot (the dataviz reference palette, light surface)
ARMS = [
    ("rlhf", "Sparse (baseline)"),
    ("gaze-softmax", "GazeDistrib, softmax"),
    ("gaze_shuffled-softmax", "Shuffled gaze, softmax"),
    ("uniform", "Uniform"),
    ("gaze-proportional", "GazeDistrib, proportional"),
    ("gaze_shuffled-proportional", "Shuffled gaze, proportional"),
    ("abc", "ABC (RM attention)"),
    ("published", "Published code's placement"),
    # the GazeRM experiment: the same sparse reward, from a reward model with or without gaze features
    ("rm-plain", "Plain reward model"),
    ("rm-gaze", "GazeRM (gaze reward model)"),
    # GazeDistrib on the GazeRM experiment's baseline: the plain reward model's score, placed by gaze
    ("rm-plain-gaze", "GazeDistrib on the plain reward model"),
]
# The GazeRM arms are never drawn with the others (check_runs refuses the mix), so in their own
# figures they take the baseline's and the treatments' slots instead of further hues.
ARM_SLOT = {"rm-plain": 0, "rm-gaze": 1, "rm-plain-gaze": 2}
# the reward model each of these arms trains on: <rm_dir>/<mode>_s<seed>
RM_MODE = {"plain": "plain", "gaze": "gaze", "plain-gaze": "plain"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
EXTRA_STYLES = ["--", ":", "-."]  # arms outside ARMS share the secondary ink and differ by line style

# reported as A - B over the seeds both arms have
CONTRASTS = [
    ("gaze-softmax", "rlhf"),  # the paper's claim
    ("rm-gaze", "rm-plain"),  # the paper's other claim: a gaze-informed reward model
    ("rm-plain-gaze", "rm-plain"),  # GazeDistrib on the same baseline as GazeRM
    ("rm-gaze", "rm-plain-gaze"),  # the two methods against each other, on that baseline
    ("gaze-softmax", "gaze_shuffled-softmax"),  # the gaze pattern itself: same weights, permuted
    ("abc", "rlhf"),  # positive control: can a dense reward help here at all?
    ("published", "rlhf"),  # what the published code did
    ("gaze_shuffled-softmax", "rlhf"),
    ("gaze-softmax", "abc"),
    ("gaze-softmax", "uniform"),
    ("uniform", "rlhf"),
    ("gaze-proportional", "rlhf"),
    ("gaze-proportional", "gaze_shuffled-proportional"),
    ("gaze-proportional", "uniform"),
]
CONTRAST_KEYS = ["early", "auc", "final", "rm_auc"]

# config keys that differ between runs by design, and those the arm's name encodes
RUN_KEYS = {"seed", "run_name", "output_dir", "wandb_project", "save_model", "n_samples_logged"}
ARM_KEYS = {"method", "gaze_scheme", "beta", "reward_arm"}
# runs that differ in these have different evals, so their curves can't be averaged at all
SCHEDULE_KEYS = {"max_steps", "eval_every", "eval_dense_every", "eval_dense_until"}
# arguments added to rlhf_gaze.py after some runs were made, with the behaviour those runs had
ADDED_LATER = {
    "eval_dense_every": 0,
    "eval_dense_until": 0,
    "published_tokenizer": "unsloth/mistral-7b-v0.3",
    "reward_normalise": "none",
    "reward_arm": "",
}
STEP0_TOLERANCE = 1e-4
# two looks with Pocock's boundary: each look's two-sided level that keeps 5% overall
POCOCK_TWO_LOOKS = 1 - 0.0294


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def arm_of(config):
    if config.get("reward_arm"):
        return "rm-" + config["reward_arm"]
    arm = config["method"]
    if arm.startswith("gaze"):
        arm += "-" + config["gaze_scheme"]
    if arm != "rlhf" and config.get("beta", 0.8) != 0.8:
        arm += f"-b{config['beta']}"
    return arm


def expected_eval_steps(config):
    """Step 0 plus the steps rlhf_gaze.py's `is_eval_step` picks."""
    every = config["eval_every"]
    dense_every, dense_until = config["eval_dense_every"], config["eval_dense_until"]
    steps = [0]
    for step in range(1, config["max_steps"] + 1):
        dense = dense_every > 0 and step <= dense_until and step % dense_every == 0
        if step == config["max_steps"] or step % every == 0 or dense:
            steps.append(step)
    return steps


def load_runs(runs_dir):
    """Returns the complete runs, the unfinished run dirs, and the dirs whose logs are malformed."""
    runs, unfinished, malformed = [], [], []
    for config_path in sorted(glob.glob(os.path.join(runs_dir, "*", "config.json"))):
        run_dir = os.path.dirname(config_path)
        with open(config_path) as f:
            config = {**ADDED_LATER, **json.load(f)}
        evals = read_jsonl(os.path.join(run_dir, "eval.jsonl"))
        metrics = read_jsonl(os.path.join(run_dir, "metrics.jsonl"))
        eval_steps = [e["step"] for e in evals]
        metric_steps = [m["step"] for m in metrics]
        want_evals = expected_eval_steps(config)
        want_metrics = list(range(1, config["max_steps"] + 1))
        if eval_steps != want_evals or metric_steps != want_metrics:
            is_prefix = (
                eval_steps == want_evals[: len(eval_steps)]
                and metric_steps == want_metrics[: len(metric_steps)]
            )
            (unfinished if is_prefix else malformed).append(run_dir)
            continue
        runs.append(
            {
                "dir": run_dir,
                "arm": arm_of(config),
                "seed": config["seed"],
                "config": config,
                "eval_steps": np.array(eval_steps),
                "heldout": np.array([e["eval/holdout_mean"] for e in evals]),
                "eval_reward": np.array([e["eval/reward_mean"] for e in evals]),
                "eval_reward_std": np.array([e.get("eval/reward_std", np.nan) for e in evals]),
                "eval_length": np.array([e["eval/response_tokens_mean"] for e in evals]),
                "eval_eos": np.array([e["eval/eos_fraction"] for e in evals]),
                "steps": np.array(metric_steps),
                "train_holdout": np.array([m["env/holdout_mean"] for m in metrics]),
                "kl": np.array([m.get("objective/kl", np.nan) for m in metrics]),
                "length": np.array([m["env/response_tokens_mean"] for m in metrics]),
                # fingerprint of the training batches: equal for two runs that saw the same prompts
                "batches": tuple(m.get("tokens/queries_len_mean") for m in metrics),
            }
        )
    return runs, unfinished, malformed


def check_runs(runs, malformed):
    """
    Returns (fatal, errors, warnings). Errors mean the runs shouldn't be averaged or compared as they
    are (--force reports anyway); fatal ones mean they can't be.
    """
    fatal, errors, warnings = [], [], []
    for run_dir in malformed:
        errors.append(f"{run_dir}: the logged steps don't match its config (restarted into the same folder?)")

    seen = {}
    for run in runs:
        key = (run["arm"], run["seed"])
        if key in seen:
            fatal.append(f"two runs of arm {key[0]} seed {key[1]}: {seen[key]} and {run['dir']}")
        seen[key] = run["dir"]

    # GazeRM runs: every run has its own reward model, which must be the one its arm and seed name
    own_rm = [run for run in runs if run["config"].get("reward_arm")]
    for run in own_rm:
        reward_arm = run["config"]["reward_arm"]
        expected = f"{RM_MODE.get(reward_arm, reward_arm)}_s{run['seed']}"
        used = os.path.basename(os.path.normpath(run["config"]["reward_model"]))
        if used != expected:
            errors.append(f"{run['dir']}: reward model `{used}`, but arm {run['arm']} seed {run['seed']} needs `{expected}`")
        if run["config"]["reward_normalise"] != "step0" or not np.isfinite(run["eval_reward_std"]).all():
            errors.append(f"{run['dir']}: its rewards weren't standardised (--reward_normalise step0)")
    if own_rm and len(own_rm) < len(runs):
        errors.append("GazeRM runs (their own reward models) are mixed with runs that share one reward model")
    own_rm_keys = {"reward_model"} if own_rm else set()

    shared_keys = sorted(set().union(*(run["config"] for run in runs)) - RUN_KEYS - ARM_KEYS - own_rm_keys)
    for key in shared_keys:
        values = {}
        for run in runs:
            values.setdefault(json.dumps(run["config"].get(key, "<absent>")), []).append(run["dir"])
        if len(values) > 1:
            listing = "; ".join(f"{value} in {len(dirs)} runs (e.g. {dirs[0]})" for value, dirs in values.items())
            (fatal if key in SCHEDULE_KEYS else errors).append(f"runs differ in `{key}`: {listing}")

    for key, name in [("heldout", "hold-out"), ("eval_reward", "training-RM")]:
        if key == "eval_reward" and own_rm:
            continue  # different reward models score the same responses differently
        step0 = np.array([run[key][0] for run in runs])
        if np.ptp(step0) > STEP0_TOLERANCE:
            low, high = runs[int(step0.argmin())], runs[int(step0.argmax())]
            errors.append(
                f"the step-0 {name} score differs between runs ({step0.min():.4f} in {low['dir']}, "
                f"{step0.max():.4f} in {high['dir']}): they didn't start from the same policy and evaluation"
            )

    seeds_by_arm = {}
    for run in runs:
        seeds_by_arm.setdefault(run["arm"], set()).add(run["seed"])
    if len({frozenset(seeds) for seeds in seeds_by_arm.values()}) > 1:
        listing = "; ".join(f"{arm}: {sorted(seeds)}" for arm, seeds in seeds_by_arm.items())
        warnings.append(f"arms have different seeds, so contrasts use the seeds both arms have ({listing})")

    by_seed = {}
    for run in runs:
        by_seed.setdefault(run["seed"], []).append(run)
    odd_seeds = sorted(
        seed
        for seed, seed_runs in by_seed.items()
        if None in seed_runs[0]["batches"] or len({run["batches"] for run in seed_runs}) > 1
    )
    if odd_seeds:
        warnings.append(f"for seeds {odd_seeds} the arms did not train on the same batches")
    return fatal, errors, warnings


def ema(values, alpha, start):
    out = np.empty(len(values), dtype=float)
    running = start
    for i, value in enumerate(values):
        running = alpha * value + (1 - alpha) * running
        out[i] = running
    return out


def time_average(steps, curve, until):
    """Mean of the curve over steps 0..until, taking it as linear between evals (trapezoid rule)."""
    steps, curve = np.asarray(steps, dtype=float), np.asarray(curve, dtype=float)
    if steps[0] != 0 or until not in steps:
        raise ValueError(f"need evals at step 0 and step {until}; have {steps.astype(int).tolist()}")
    keep = steps <= until
    steps, curve = steps[keep], curve[keep]
    return float(np.sum((curve[1:] + curve[:-1]) / 2 * np.diff(steps)) / until)


def sustained_crossing(steps, curve, threshold):
    """First eval step after step 0 at which the curve is at or above the threshold, and at the next eval too."""
    for i in range(1, len(curve) - 1):
        if curve[i] >= threshold and curve[i + 1] >= threshold:
            return float(steps[i])
    return np.nan


def t_half_width(values, level):
    """Half-width of the t-interval for the mean (nan for fewer than two values)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan
    return float(stats.t.ppf((1 + level) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def paired_contrast(rows_a, rows_b, key, level):
    """Mean of A - B over the seeds both arms have, its t-interval and the paired t-test's p-value."""
    b_by_seed = {row["seed"]: row[key] for row in rows_b}
    seeds = [row["seed"] for row in rows_a if row["seed"] in b_by_seed]
    diffs = np.array([row[key] - b_by_seed[row["seed"]] for row in rows_a if row["seed"] in b_by_seed])
    if len(diffs) < 2:
        return None
    mean, half = float(diffs.mean()), t_half_width(diffs, level)
    spread = diffs.std(ddof=1)
    if spread > 0:
        p = float(2 * stats.t.sf(abs(mean) / (spread / np.sqrt(len(diffs))), len(diffs) - 1))
    else:
        p = 1.0 if mean == 0 else 0.0
    return {"diff": mean, "low": mean - half, "high": mean + half, "p": p, "n_pairs": len(diffs), "seeds": seeds}


def two_stage_decision(contrast, stage1_seeds, total_seeds):
    """The rule fixed beforehand for the primary contrast of experiment 1 (stated in RESULTS.md)."""
    n, diff, low, high = contrast["n_pairs"], contrast["diff"], contrast["low"], contrast["high"]
    if n == stage1_seeds:
        if low > 0:
            return "first look: SUPPORTED, the interval lies above zero. Stop; the second stage is not needed."
        if high < 0:
            return "first look: the interval lies below zero, the gaze arm is BEHIND. Stop."
        if diff <= 0:
            return "first look: STOP FOR FUTILITY, the estimate is not positive. The second stage is not run."
        return (
            "first look: INCONCLUSIVE, the estimate is positive and the interval includes zero. "
            f"Run the second stage (seeds {stage1_seeds}-{total_seeds - 1})."
        )
    if n == total_seeds:
        if low > 0:
            return "second look (final): SUPPORTED, the interval lies above zero."
        if high < 0:
            return "second look (final): NOT SUPPORTED, the interval lies below zero: the gaze arm is behind."
        return "second look (final): NOT SUPPORTED, the interval includes zero."
    return f"no decision: {n} seed pairs is not a planned look ({stage1_seeds} or {total_seeds})."


def present_arms(by_arm):
    """(arm, label, colour, line style) for every arm that has runs, in the fixed order."""
    arms = [(arm, label, COLORS[ARM_SLOT.get(arm, i)], "-") for i, (arm, label) in enumerate(ARMS) if arm in by_arm]
    extra = sorted(set(by_arm) - {arm for arm, _ in ARMS})
    return arms + [(arm, arm, INK_2, EXTRA_STYLES[i % len(EXTRA_STYLES)]) for i, arm in enumerate(extra)]


def arm_curve(arm_runs, key, level):
    """Mean over seeds at every logged step and the half-width of its pointwise t-interval."""
    curves = np.array([run[key] for run in arm_runs], dtype=float)
    mean = curves.mean(0)
    if len(curves) < 2:
        return mean, np.full(mean.shape, np.nan)
    half = stats.t.ppf((1 + level) / 2, len(curves) - 1) * curves.std(0, ddof=1) / np.sqrt(len(curves))
    return mean, half


def analyse(runs, args):
    """Adds the validation curves to each run and returns the summary (arms, per-run rows, contrasts)."""
    level = args.level
    by_arm = {}
    for run in runs:
        by_arm.setdefault(run["arm"], []).append(run)
    for arm_runs in by_arm.values():
        arm_runs.sort(key=lambda run: run["seed"])

    eval_steps = runs[0]["eval_steps"]
    for until in [args.early_until, int(eval_steps[-1])]:
        if until not in eval_steps:
            raise SystemExit(f"--early_until {until} is not an eval step ({eval_steps.tolist()})")

    # every run starts from the same policy, evaluated the same way: one step-0 score for all
    initial_heldout = float(np.mean([run["heldout"][0] for run in runs]))
    initial_rm = float(np.mean([run["eval_reward"][0] for run in runs]))
    # paper-style curve: the untrained policy's hold-out score on training prompts, pooled over each
    # run's first batch (generated before any update)
    initial_train = float(np.mean([run["train_holdout"][0] for run in runs]))
    for run in runs:
        run["val"] = run["heldout"] - initial_heldout
        if run["config"].get("reward_arm"):
            # its own reward model: the gain in units of that model's spread over the step-0 responses,
            # the same units its rewards had in training
            run["val_rm"] = (run["eval_reward"] - run["eval_reward"][0]) / run["eval_reward_std"][0]
        else:
            run["val_rm"] = run["eval_reward"] - initial_rm
        run["val_train"] = ema(run["train_holdout"], args.ema_alpha, initial_train) - initial_train

    def run_row(run, baseline_final):
        row = {"seed": run["seed"], "dir": run["dir"]}
        for prefix, key in [("", "val"), ("rm_", "val_rm")]:
            row[prefix + "early"] = time_average(eval_steps, run[key], args.early_until)
            row[prefix + "auc"] = time_average(eval_steps, run[key], int(eval_steps[-1]))
            row[prefix + "final"] = float(run[key][-args.final_evals :].mean())
        row["final_kl"] = float(np.nanmean(run["kl"][-10:]))
        row["final_length"] = float(run["eval_length"][-1])
        row["final_eos"] = float(run["eval_eos"][-1])
        for fraction in args.fractions:
            reachable = np.isfinite(baseline_final) and baseline_final > 0
            row[f"steps_to_{int(fraction * 100)}"] = (
                sustained_crossing(eval_steps, run["val"], fraction * baseline_final) if reachable else np.nan
            )
        return row

    baseline_runs = by_arm.get(args.baseline_arm, [])
    baseline_final = (
        float(np.mean([run["val"][-args.final_evals :].mean() for run in baseline_runs])) if baseline_runs else np.nan
    )

    summary = {
        "level": level,
        "early_until": args.early_until,
        "baseline_arm": args.baseline_arm,
        "baseline_final_validation": baseline_final,
        "initial_heldout": initial_heldout,
        "initial_training_rm": initial_rm,
        "own_reward_models": any(run["config"].get("reward_arm") for run in runs),
        "eval_steps": eval_steps.tolist(),
        "arms": {},
        "per_run": {},
    }
    for arm, label, _, _ in present_arms(by_arm):
        rows = [run_row(run, baseline_final) for run in by_arm[arm]]
        summary["per_run"][arm] = rows
        arm_summary = {"label": label, "n_seeds": len(rows), "seeds": [row["seed"] for row in rows]}
        for key in rows[0]:
            if key in ("seed", "dir"):
                continue
            values = np.array([row[key] for row in rows], dtype=float)
            if key.startswith("steps_to_"):
                # a seed that never gets there counts as later than any that does
                median = float(np.median(np.where(np.isnan(values), np.inf, values)))
                arm_summary[key] = {"median": median, "n_reached": int(np.isfinite(values).sum())}
            else:
                arm_summary[key] = {"mean": float(values.mean()), "half_width": t_half_width(values, level)}
        summary["arms"][arm] = arm_summary

    contrasts = []
    for a, b in CONTRASTS:
        if a not in by_arm or b not in by_arm:
            continue
        entry = {"a": a, "b": b}
        for key in CONTRAST_KEYS:
            entry[key] = paired_contrast(summary["per_run"][a], summary["per_run"][b], key, level)
        if entry["early"] is not None:
            contrasts.append(entry)
    summary["contrasts"] = contrasts

    primary = next((c for c in contrasts if (c["a"], c["b"]) == tuple(args.primary)), None)
    if primary is not None:
        summary["primary"] = {"a": primary["a"], "b": primary["b"], "metric": "early", **primary["early"]}
        if args.two_stage:
            summary["primary"]["decision"] = two_stage_decision(
                primary["early"], args.stage1_seeds, args.total_seeds
            )
    return by_arm, summary


def curve_tables(by_arm, eval_steps, level):
    """The rows behind the held-out figures: per-arm means with intervals, and every run's own curve."""
    mean_rows, seed_rows = [], []
    for arm, label, _, _ in present_arms(by_arm):
        mean, half = arm_curve(by_arm[arm], "val", level)
        for i, step in enumerate(eval_steps):
            mean_rows.append(
                {
                    "arm": arm, "label": label, "step": int(step), "n_seeds": len(by_arm[arm]),
                    "mean": mean[i], "ci_low": mean[i] - half[i], "ci_high": mean[i] + half[i],
                }
            )
        for run in by_arm[arm]:
            for i, step in enumerate(eval_steps):
                seed_rows.append(
                    {
                        "arm": arm, "seed": run["seed"], "run_dir": run["dir"], "step": int(step),
                        "heldout_score": run["heldout"][i], "validation_score": run["val"][i],
                    }
                )
    return mean_rows, seed_rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def level_text(level):
    return f"{100 * level:.2f}".rstrip("0").rstrip(".") + "%"


def summary_lines(summary, by_arm, unfinished, warnings, args):
    level = level_text(summary["level"])
    arms = present_arms(by_arm)
    labels = {arm: label for arm, label, _, _ in arms}
    early = f"steps 0-{summary['early_until']}"
    config = next(iter(by_arm.values()))[0]["config"]

    def cell(entry, digits=3):
        text = f"{entry['mean']:.{digits}f}"
        if np.isfinite(entry["half_width"]):
            text += f" ± {entry['half_width']:.{digits}f}"
        return text

    def steps_cell(entry, n_seeds):
        text = "not reached" if not np.isfinite(entry["median"]) else f"{entry['median']:.0f}"
        return text + f" ({entry['n_reached']}/{n_seeds})"

    lines = [f"# Convergence summary: {args.runs_dir}", ""]
    n_runs = sum(len(arm_runs) for arm_runs in by_arm.values())
    lines.append(
        f"{n_runs} complete runs of {config['max_steps']} PPO steps; held-out evals at steps "
        f"{summary['eval_steps']} on {config['n_eval_prompts']} prompts. Policy `{config['policy_model']}`, "
        f"training RM `{config['reward_model']}`, hold-out RM `{config['holdout_model']}`."
    )
    if summary["own_reward_models"]:
        lines[-1] = lines[-1].replace(
            f"training RM `{config['reward_model']}`",
            f"training RMs: each seed's own matched pair in `{os.path.dirname(os.path.normpath(config['reward_model']))}`",
        )
    lines.append(f"Step-0 hold-out score (the same in every run): {summary['initial_heldout']:.4f}.")
    if unfinished:
        lines.append(f"Left out, unfinished: {', '.join(os.path.basename(d) for d in unfinished)}.")
    lines += ["", "Checks: " + ("none failed." if not warnings else "")]
    lines += [f"- WARNING: {warning}" for warning in warnings]

    if "primary" in summary:
        p = summary["primary"]
        lines += [
            "",
            "## Primary contrast",
            "",
            f"{labels[p['a']]} − {labels[p['b']]}, time-averaged held-out gain over {early}: "
            f"**{p['diff']:+.3f}**, {level} interval [{p['low']:+.3f}, {p['high']:+.3f}], "
            f"paired over {p['n_pairs']} seeds (p = {p['p']:.3f}).",
        ]
        if "decision" in p:
            lines += ["", f"Two-stage rule, {p['decision']}"]

    fractions = [int(f * 100) for f in args.fractions]
    lines += [
        "",
        "## Arms",
        "",
        f"| Arm | Seeds | Early ({early}) | AUC (whole run) | Final | "
        + " | ".join(f"Steps to {f}%" for f in fractions)
        + " | KL (last 10 steps) | Response tokens | Ends with EOS |",
        "|---|---|---|---|---|" + "---|" * len(fractions) + "---|---|---|",
    ]
    for arm, label, _, _ in arms:
        s = summary["arms"][arm]
        lines.append(
            f"| {label} | {s['n_seeds']} | {cell(s['early'])} | {cell(s['auc'])} | {cell(s['final'])} | "
            + " | ".join(steps_cell(s[f"steps_to_{f}"], s["n_seeds"]) for f in fractions)
            + f" | {cell(s['final_kl'], 1)} | {cell(s['final_length'], 0)} | {cell(s['final_eos'], 2)} |"
        )
    lines += [
        "",
        f"Means ± {level} t-intervals over seeds. Validation score = hold-out score minus the step-0 score.",
        f"Early and AUC are time-averages of the validation score (trapezoid rule over the evals); Final is the",
        f"mean of the last {args.final_evals} evals. Steps to X% = median over seeds of the first eval step at",
        f"which the score is at least X% of the baseline arm's final score ({summary['baseline_final_validation']:.3f}),",
        "and still is at the next eval; in brackets, the seeds that got there.",
        "",
        "## Contrasts",
        "",
        f"A − B, mean difference over the seeds both arms have, with its {level} paired t-interval.",
        "",
        "| A − B | Seed pairs | Early | AUC | Final | Training RM, AUC |",
        "|---|---|---|---|---|---|",
    ]
    for c in summary["contrasts"]:
        cells = [f"{c[key]['diff']:+.3f} [{c[key]['low']:+.3f}, {c[key]['high']:+.3f}]" for key in CONTRAST_KEYS]
        lines.append(f"| {labels[c['a']]} − {labels[c['b']]} | {c['early']['n_pairs']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Training reward model on the held-out prompts (gain over step 0"
        + (", in units of each reward model's own step-0 spread)" if summary["own_reward_models"] else ")"),
        "",
        "| Arm | Early | AUC | Final |",
        "|---|---|---|---|",
    ]
    for arm, label, _, _ in arms:
        s = summary["arms"][arm]
        lines.append(f"| {label} | {cell(s['rm_early'])} | {cell(s['rm_auc'])} | {cell(s['rm_final'])} |")
    lines += ["", "## Runs behind each arm", ""]
    for arm, label, _, _ in arms:
        runs_text = ", ".join(f"seed {run['seed']}: {os.path.basename(run['dir'])}" for run in by_arm[arm])
        lines.append(f"- {label}: {runs_text}")
    return lines


def style_axes(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)


def plot_curve(ax, steps, mean, half, color, label, style="-", marker="o"):
    ax.plot(steps, mean, color=color, linewidth=1.6, linestyle=style, marker=marker, markersize=4, label=label)
    if np.isfinite(half).all():
        ax.fill_between(steps, mean - half, mean + half, color=color, alpha=0.14, linewidth=0)


def plot_heldout(by_arm, eval_steps, level, early_until):
    """Every arm's mean validation curve with its interval band. Returns the figure."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4), facecolor=SURFACE)
    for arm, label, color, style in present_arms(by_arm):
        mean, half = arm_curve(by_arm[arm], "val", level)
        plot_curve(ax, eval_steps, mean, half, color, f"{label} (n={len(by_arm[arm])})", style)
    ax.axvline(early_until, color=AXIS, linewidth=1)
    ax.annotate(
        f"primary window: steps 0-{early_until}", xy=(early_until, 0.02), xycoords=("data", "axes fraction"),
        xytext=(-4, 0), textcoords="offset points", ha="right", color=INK_2, fontsize=8,
    )
    style_axes(ax, "PPO step", "Validation score (hold-out RM, gain over step 0)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    ax.set_title(f"Held-out prompts: mean over seeds, {level_text(level)} interval", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    return fig


def plot_vs_baseline(by_arm, eval_steps, level, baseline_arm):
    """Small multiples: each arm's seeds (thin) and mean against the baseline's mean."""
    arms = present_arms(by_arm)
    others = [a for a in arms if a[0] != baseline_arm]
    base = next((a for a in arms if a[0] == baseline_arm), None)
    if base is None or not others:
        return None
    columns = min(3, len(others))
    rows_n = int(np.ceil(len(others) / columns))
    fig, axes = plt.subplots(
        rows_n, columns, figsize=(3.7 * columns, 3.1 * rows_n), sharex=True, sharey=True,
        facecolor=SURFACE, squeeze=False,
    )
    base_mean, base_half = arm_curve(by_arm[baseline_arm], "val", level)
    for ax, (arm, label, color, style) in zip(axes.flat, others):
        for run in by_arm[arm]:
            ax.plot(eval_steps, run["val"], color=color, linewidth=0.7, alpha=0.45)
        plot_curve(ax, eval_steps, base_mean, base_half, base[2], base[1], base[3])
        mean, half = arm_curve(by_arm[arm], "val", level)
        plot_curve(ax, eval_steps, mean, np.full(mean.shape, np.nan), color, label, style)
        style_axes(ax, "PPO step", "Validation score" if ax.get_subplotspec().is_first_col() else "")
        ax.tick_params(labelbottom=True)
        ax.set_title(f"{label}: seeds and mean", color=INK, fontsize=10, loc="left")
    for ax in list(axes.flat)[len(others) :]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    return fig


def plot_contrasts(summary, by_arm):
    """The contrasts on the primary outcome as intervals around zero."""
    contrasts = summary["contrasts"]
    if not contrasts:
        return None
    labels = {arm: label for arm, label, _, _ in present_arms(by_arm)}
    fig, ax = plt.subplots(figsize=(7.4, 0.9 + 0.45 * len(contrasts)), facecolor=SURFACE)
    positions = np.arange(len(contrasts))[::-1]
    for y, c in zip(positions, contrasts):
        entry = c["early"]
        ax.plot([entry["low"], entry["high"]], [y, y], color=INK, linewidth=1.6, solid_capstyle="round")
        ax.plot([entry["diff"]], [y], marker="o", markersize=6, color=INK, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{labels[c['a']]} − {labels[c['b']]} (n={c['early']['n_pairs']})" for c in contrasts])
    ax.set_ylim(-0.6, len(contrasts) - 0.4)
    style_axes(ax, f"Difference in time-averaged validation score, steps 0-{summary['early_until']}", "")
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
    ax.grid(axis="y", visible=False)
    fig.suptitle(
        f"Contrasts paired by seed: mean difference, {level_text(summary['level'])} interval",
        color=INK, fontsize=11, x=0.01, ha="left",
    )
    fig.tight_layout()
    return fig


def plot_train_batches(by_arm, ema_alpha):
    """The paper's presentation: hold-out score on each step's training batch, EMA-smoothed."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4), facecolor=SURFACE)
    for arm, label, color, style in present_arms(by_arm):
        mean = np.mean([run["val_train"] for run in by_arm[arm]], axis=0)
        ax.plot(by_arm[arm][0]["steps"], mean, color=color, linewidth=1.6, linestyle=style, label=label)
    style_axes(ax, "PPO step", "Hold-out score on the training batch (EMA, gain)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    ax.set_title(f"Paper-style curve (EMA α={ema_alpha}), mean over seeds", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    return fig


def plot_diagnostics(by_arm, eval_steps, level):
    """KL, response length and the training RM's gain, side by side (never on a shared axis)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), facecolor=SURFACE)
    for arm, label, color, style in present_arms(by_arm):
        steps = by_arm[arm][0]["steps"]
        for ax, key in [(axes[0], "kl"), (axes[1], "length")]:
            mean = np.mean([ema(run[key], 0.2, run[key][0]) for run in by_arm[arm]], axis=0)
            ax.plot(steps, mean, color=color, linewidth=1.6, linestyle=style, label=label)
        mean, half = arm_curve(by_arm[arm], "val_rm", level)
        plot_curve(axes[2], eval_steps, mean, half, color, label, style)
    style_axes(axes[0], "PPO step", "KL to the initial policy (sum over tokens, EMA)")
    style_axes(axes[1], "PPO step", "Response length (tokens, EMA)")
    style_axes(axes[2], "PPO step", "Training RM on held-out prompts (gain)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    return fig


def main(args):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.two_stage:
        args.level = POCOCK_TWO_LOOKS
    runs, unfinished, malformed = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"No complete runs in {args.runs_dir}")
    fatal, errors, warnings = check_runs(runs, malformed)
    if fatal or (errors and not args.force):
        raise SystemExit(
            "These runs can't be summarised together:\n- " + "\n- ".join(fatal + errors)
            + "\n(--force reports anyway, unless runs are duplicated or differ in their eval schedule)"
        )
    warnings = [f"(forced past) {error}" for error in errors] + warnings

    by_arm, summary = analyse(runs, args)
    summary["warnings"] = warnings
    summary["unfinished"] = unfinished
    eval_steps = runs[0]["eval_steps"]
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    lines = summary_lines(summary, by_arm, unfinished, warnings, args)
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    mean_rows, seed_rows = curve_tables(by_arm, eval_steps, args.level)
    write_csv(os.path.join(args.out_dir, "curves.csv"), mean_rows)
    write_csv(os.path.join(args.out_dir, "curves_per_seed.csv"), seed_rows)
    figures = {
        "heldout_validation.png": plot_heldout(by_arm, eval_steps, args.level, args.early_until),
        "heldout_vs_baseline.png": plot_vs_baseline(by_arm, eval_steps, args.level, args.baseline_arm),
        "contrasts.png": plot_contrasts(summary, by_arm),
        "train_batch_validation.png": plot_train_batches(by_arm, args.ema_alpha),
        "diagnostics.png": plot_diagnostics(by_arm, eval_steps, args.level),
    }
    for name, fig in figures.items():
        if fig is not None:
            fig.savefig(os.path.join(args.out_dir, name), dpi=160, facecolor=SURFACE)
            plt.close(fig)
    print(f"\nWrote {args.out_dir}")
    return summary


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="experiments/runs")
    parser.add_argument("--out_dir", type=str, default="experiments/analysis/out")
    parser.add_argument("--baseline_arm", type=str, default="rlhf")
    parser.add_argument("--primary", type=str, nargs=2, default=["gaze-softmax", "rlhf"], metavar=("A", "B"))
    parser.add_argument("--early_until", type=int, default=50, help="last step of the primary window")
    parser.add_argument("--final_evals", type=int, default=2)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.8, 0.9])
    parser.add_argument("--level", type=float, default=0.95, help="confidence level of every interval")
    parser.add_argument("--two_stage", action="store_true",
                        help="the two-look design: 97.06%% intervals and the stop / continue decision")
    parser.add_argument("--stage1_seeds", type=int, default=8)
    parser.add_argument("--total_seeds", type=int, default=16)
    parser.add_argument("--ema_alpha", type=float, default=0.1)
    parser.add_argument("--force", action="store_true", help="report even if the runs fail the checks")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
