"""
Descriptive tables for experiments 2 and 3. Nothing here is a registered outcome; the registered
numbers come from convergence.py and judge2_analysis.py.

    python experiments/analysis/final_posthoc.py > experiments/analysis/out_final/final_posthoc.txt

Run from the repository root. It reads the saved answers, the second judge's scores and the logs of
- the GazeRM baseline: sparse reward on the plain and on the gaze reward model, and GazeDistrib on the
  plain reward model (seeds 0-7);
- ABC's setup: stage 1 (seeds 1-7; seed 0 kept 4 answers per eval) and the new seeds 8-17.

"Finished" is judge2_analysis.py's rule (the answer ends a sentence); an answer that isn't was cut off
at the 128-token limit in most cases.
"""
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge2_analysis import load_run, outcomes, paired, read_rows  # noqa: E402

E = "experiments"
SETS = {
    "GazeRM baseline, seeds 0-7": {
        "scores": f"{E}/judge2/gazerm_three", "seeds": list(range(8)),
        "arms": {
            "plain RM, sparse": (f"{E}/runs_gazerm", "rm-plain"),
            "gaze RM, sparse": (f"{E}/runs_gazerm", "rm-gaze"),
            "plain RM, GazeDistrib": (f"{E}/runs_gazerm_shared", "rm-plain-gaze"),
        },
    },
    "ABC's setup, stage 1, seeds 1-7": {
        "scores": f"{E}/judge2/gazedistrib", "seeds": list(range(1, 8)),
        "arms": {
            "sparse": (f"{E}/runs_7b", "rlhf"),
            "GazeDistrib": (f"{E}/runs_7b", "gaze-softmax"),
            "shuffled gaze": (f"{E}/runs_7b", "gaze_shuffled-softmax"),
        },
    },
    "ABC's setup, new seeds 8-17": {
        "scores": f"{E}/judge2/gazedistrib_ext", "seeds": list(range(8, 18)),
        "arms": {
            "GazeDistrib": (f"{E}/runs_7b_ext", "gaze-softmax"),
            "shuffled gaze": (f"{E}/runs_7b_ext", "gaze_shuffled-softmax"),
        },
    },
}
SHOWN = [0, 5, 10, 15, 20, 30, 40, 50, 70, 100]
WINDOWS = [(1, 10), (11, 20), (21, 30), (41, 50), (91, 100)]

data = {}
for set_name, spec in SETS.items():
    for arm, (runs_dir, key) in spec["arms"].items():
        for seed in spec["seeds"]:
            name = f"{key}_b0.8_s{seed}"
            run = load_run(runs_dir, spec["scores"], name)
            if run is None:
                raise SystemExit(f"{name}: answers or second-judge scores are missing")
            run["eval"] = read_rows(os.path.join(runs_dir, name, "eval.jsonl"))
            run["train"] = read_rows(os.path.join(runs_dir, name, "metrics.jsonl"))
            if [r["step"] for r in run["eval"]] != list(run["steps"]):
                raise SystemExit(f"{name}: eval.jsonl and samples.jsonl have different evals")
            data[set_name, arm, seed] = run


def over_seeds(set_name, arm, fn):
    return np.array([fn(data[set_name, arm, seed]) for seed in SETS[set_name]["seeds"]])


def row(label, values, fmt):
    print(f"   {label:<36}" + "".join(f"{format(v, fmt):>8}" for v in values))


for set_name, spec in SETS.items():
    steps = list(data[set_name, next(iter(spec["arms"])), spec["seeds"][0]]["steps"])
    idx = [steps.index(s) for s in SHOWN]
    early = [i for i, s in enumerate(steps) if 5 <= s <= 50]
    print(f"\n==== {set_name} ({len(spec['seeds'])} seeds per arm)")

    print("\n-- the answers at each eval (256 prompts, mean over seeds)")
    print("   " + " " * 36 + "".join(f"{s:>8}" for s in SHOWN) + "   <- PPO step")
    for arm in spec["arms"]:
        row(f"{arm}: tokens", over_seeds(set_name, arm, lambda r: [r["eval"][i]["eval/response_tokens_mean"] for i in idx]).mean(0), ".0f")
    for arm in spec["arms"]:
        row(f"{arm}: words", over_seeds(set_name, arm, lambda r: r["words"][idx].mean(1)).mean(0), ".0f")
    for arm in spec["arms"]:
        row(f"{arm}: finished", over_seeds(set_name, arm, lambda r: r["ends"][idx].mean(1)).mean(0), ".0%")

    print("\n-- gain over step 0 at each eval, in units of the scorer's step-0 standard deviation over the answers")
    print("   (training reward model: each run's own model and its own step-0 spread)")
    print("   " + " " * 36 + "".join(f"{s:>8}" for s in SHOWN))
    for judge, label in [("reward", "own RM"), ("holdout", "registered"), ("judge2", "second")]:
        for arm in spec["arms"]:
            row(f"{arm}: {label}", over_seeds(set_name, arm, lambda r: ((r[judge].mean(1) - r[judge][0].mean()) / r[judge][0].std(ddof=1))[idx]).mean(0), "+.2f")
    for arm in spec["arms"]:
        final = over_seeds(set_name, arm, lambda r: r["reward"][-1].mean() - r["reward"][0].mean())
        print(f"   {arm}: seeds that end above step 0 by their own reward model: {(final > 0).sum()} of {len(final)}")

    print("\n-- answers of steps 5-50, all seeds pooled: length, and the judges' mean score for finished and cut-off answers")
    for arm in spec["arms"]:
        W = np.concatenate([data[set_name, arm, s]["words"][early].ravel() for s in spec["seeds"]])
        F = np.concatenate([data[set_name, arm, s]["ends"][early].ravel() for s in spec["seeds"]])
        J2 = np.concatenate([data[set_name, arm, s]["judge2"][early].ravel() for s in spec["seeds"]])
        J1 = np.concatenate([data[set_name, arm, s]["holdout"][early].ravel() for s in spec["seeds"]])
        print(f"   {arm:<22} words {W.mean():5.1f}  under 20 words {np.mean(W < 20):4.0%}  80 or more {np.mean(W >= 80):4.0%}  finished {F.mean():4.0%}"
              f"   second judge: finished {J2[F].mean():+6.2f}, cut off {J2[~F].mean():+6.2f}   registered: finished {J1[F].mean():+5.2f}, cut off {J1[~F].mean():+5.2f}")

    print("\n-- training batches (16 answers per step), mean over the steps of each window and over seeds")
    print("   reward = the score PPO was given, as (score - step-0 mean) / step-0 standard deviation of that run's reward model")
    print("   " + " " * 34 + "".join(f"{f'{a}-{b}':>9}" for a, b in WINDOWS) + "   <- PPO steps")

    def window(run, key, transform=lambda v, run: v):
        by_step = {r["step"]: r[key] for r in run["train"]}
        return [np.mean([transform(by_step[s], run) for s in range(a, b + 1)]) for a, b in WINDOWS]

    def standardised(v, run):
        return (v - run["reward"][0].mean()) / run["reward"][0].std(ddof=1)

    for arm in spec["arms"]:
        raw_key = "env/reward_raw_mean" if "env/reward_raw_mean" in data[set_name, arm, spec["seeds"][0]]["train"][0] else "env/reward_mean"
        print(f"   {arm + ': reward':<34}" + "".join(f"{v:>+9.2f}" for v in over_seeds(set_name, arm, lambda r: window(r, raw_key, standardised)).mean(0)))
    for arm in spec["arms"]:
        print(f"   {arm + ': answer tokens':<34}" + "".join(f"{v:>9.0f}" for v in over_seeds(set_name, arm, lambda r: window(r, "tokens/responses_len_mean")).mean(0)))
    for arm in spec["arms"]:
        print(f"   {arm + ': KL from the start':<34}" + "".join(f"{v:>9.1f}" for v in over_seeds(set_name, arm, lambda r: window(r, "objective/kl")).mean(0)))
    for arm in spec["arms"]:
        print(f"   {arm + ': KL penalty per token':<34}" + "".join(f"{v:>+9.2f}" for v in over_seeds(set_name, arm, lambda r: window(r, "ppo/mean_non_score_reward")).mean(0)))
    for arm in spec["arms"]:
        print(f"   {arm + ': return per token':<34}" + "".join(f"{v:>+9.2f}" for v in over_seeds(set_name, arm, lambda r: window(r, "ppo/returns/mean")).mean(0)))
    for arm in spec["arms"]:
        print(f"   {arm + ': KL coefficient':<34}" + "".join(f"{v:>9.3f}" for v in over_seeds(set_name, arm, lambda r: window(r, "objective/kl_coef")).mean(0)))
    for arm in spec["arms"]:
        share = over_seeds(set_name, arm, lambda r: np.mean([row_["ppo/val/var_explained"] < 0 for row_ in r["train"]]))
        print(f"   {arm}: share of steps in which the value head's explained variance is below zero: {share.mean():.0%}")

print("\n==== the GazeRM reward models on the untrained policy's 256 answers (Spearman, mean over the 8 seeds, range)")
name = "GazeRM baseline, seeds 0-7"
rows = {"plain RM ~ registered judge": [], "gaze RM ~ registered judge": [], "plain RM ~ second judge": [],
        "gaze RM ~ second judge": [], "plain RM ~ gaze RM of the seed": [], "plain RM ~ number of words": [], "gaze RM ~ number of words": []}
for seed in SETS[name]["seeds"]:
    p, g = data[name, "plain RM, sparse", seed], data[name, "gaze RM, sparse", seed]
    rho = lambda a, b: stats.spearmanr(a, b)[0]
    rows["plain RM ~ registered judge"].append(rho(p["reward"][0], p["holdout"][0]))
    rows["gaze RM ~ registered judge"].append(rho(g["reward"][0], g["holdout"][0]))
    rows["plain RM ~ second judge"].append(rho(p["reward"][0], p["judge2"][0]))
    rows["gaze RM ~ second judge"].append(rho(g["reward"][0], g["judge2"][0]))
    rows["plain RM ~ gaze RM of the seed"].append(rho(p["reward"][0], g["reward"][0]))
    rows["plain RM ~ number of words"].append(rho(p["reward"][0], p["words"][0]))
    rows["gaze RM ~ number of words"].append(rho(g["reward"][0], g["words"][0]))
for label, values in rows.items():
    print(f"   {label:<34} {np.mean(values):+.2f}  ({min(values):+.2f} to {max(values):+.2f})")
both = lambda key: np.array([[data[name, arm, s][key][0].std(ddof=1) for s in SETS[name]["seeds"]] for arm in ("plain RM, sparse", "gaze RM, sparse")])
print("   step-0 standard deviation of the scores, per seed: plain " + " ".join(f"{v:.2f}" for v in both("reward")[0]) + " | gaze " + " ".join(f"{v:.2f}" for v in both("reward")[1]))

print("\n==== early gain (time-average of the gain over steps 0-50), every seed")
for set_name, spec in SETS.items():
    print(f"-- {set_name}")
    for judge, label in [("holdout", "registered judge"), ("judge2", "second judge")]:
        for arm in spec["arms"]:
            values = over_seeds(set_name, arm, lambda r: outcomes(r, judge, 50)["early"])
            print(f"   {label:<17} {arm:<22} " + " ".join(f"{v:+.3f}" for v in values) + f"   mean {values.mean():+.3f}")

print("\n==== GazeDistrib minus shuffled gaze in ABC's setup, pooled over seeds 1-7 and 8-17 (17 seeds)")
print("   Seeds 1-7 are the ones that suggested the difference, so this is not a test of it. 95% paired t-intervals.")
for judge, label in [("judge2", "second judge"), ("holdout", "registered judge"), ("reward", "training reward model")]:
    for which in ("early", "final"):
        a, b = [], []
        for set_name in ("ABC's setup, stage 1, seeds 1-7", "ABC's setup, new seeds 8-17"):
            a += list(over_seeds(set_name, "GazeDistrib", lambda r: outcomes(r, judge, 50)[which]))
            b += list(over_seeds(set_name, "shuffled gaze", lambda r: outcomes(r, judge, 50)[which]))
        res = paired(a, b, 0.95)
        print(f"   {label:<22} {which:<6} {res['mean']:+.3f} [{res['low']:+.3f}, {res['high']:+.3f}]  p {res['p']:.3f}  {res['positive']}/{res['n']} seeds positive")
