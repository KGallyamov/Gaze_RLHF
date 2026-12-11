"""
Read-out of the second judge's scores (judge2_score.py), as fixed before any answer was scored.
Nothing here changes the registered analysis (convergence.py); the registered judge's numbers are
recomputed on the same seeds for comparison.

    python experiments/analysis/judge2_analysis.py --runs_dir experiments/runs_7b --scores_dir experiments/judge2/gazedistrib \
        --arms rlhf gaze-softmax gaze_shuffled-softmax abc published --seeds 1 2 3 4 5 6 7 \
        --contrasts gaze-softmax:rlhf gaze-softmax:gaze_shuffled-softmax gaze_shuffled-softmax:rlhf abc:rlhf \
                    published:rlhf gaze-softmax:abc --out_json judge2_7b.json

Per run and judge: the mean score over the eval prompts at each eval, its gain over step 0, the
time-average of the gain over steps 0 to --early_until (trapezoid rule, as the primary outcome) and the
gain at the last step. Contrasts are paired by seed, with a t-interval at --level.
"""

import argparse
import json
import os

import numpy as np
from scipy import stats

JUDGES = {"judge2": "second judge", "holdout": "registered judge", "reward": "training reward model"}
NAMES = {
    "rlhf": "sparse", "gaze-softmax": "gaze", "gaze_shuffled-softmax": "shuffled", "abc": "ABC",
    "published": "published", "rm-plain": "plain RM", "rm-gaze": "gaze RM",
}
LENGTH_BINS = [0, 10, 20, 30, 45, 60, 80, 10**6]


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def n_words(text):
    return len(text.split())


def ends_sentence(text):
    text = text.rstrip()
    return bool(text) and text[-1] in ".!?\"')]"


def load_run(runs_dir, scores_dir, name):
    """None if the run or its second-judge scores are missing; else arrays over (eval, prompt)."""
    samples_path = os.path.join(runs_dir, name, "samples.jsonl")
    scores_path = os.path.join(scores_dir, name + ".jsonl")
    if not (os.path.isfile(samples_path) and os.path.isfile(scores_path)):
        return None
    samples, scores = read_rows(samples_path), read_rows(scores_path)
    if [(r["step"], len(r["samples"])) for r in samples] != [(r["step"], len(r["judge2"])) for r in scores]:
        raise SystemExit(f"{name}: the second judge's scores don't line up with the saved answers")
    return {
        "steps": np.array([r["step"] for r in samples]),
        "judge2": np.array([r["judge2"] for r in scores], dtype=float),
        "holdout": np.array([[s["holdout"] for s in r["samples"]] for r in samples], dtype=float),
        "reward": np.array([[s["reward"] for s in r["samples"]] for r in samples], dtype=float),
        "words": np.array([[n_words(s["response"]) for s in r["samples"]] for r in samples]),
        "ends": np.array([[ends_sentence(s["response"]) for s in r["samples"]] for r in samples]),
        "first": [(s["instruction"], s["response"]) for s in samples[0]["samples"]],
    }


def outcomes(run, judge, early_until):
    """Early gain, final gain and the gain at every eval, in score units and in step-0 standard deviations."""
    steps, means = run["steps"], run[judge].mean(axis=1)
    gain = means - means[0]
    if steps[0] != 0 or early_until not in steps:
        raise SystemExit(f"evals at {list(steps)}: step 0 and step {early_until} are needed")
    keep = steps <= early_until
    early = float(np.sum(np.diff(steps[keep]) * (gain[keep][:-1] + gain[keep][1:]) / 2) / early_until)
    sd0 = float(run[judge][0].std(ddof=1))
    return {"early": early, "final": float(gain[-1]), "gain": gain, "sd0": sd0, "start": float(means[0])}


def paired(a, b, level):
    """Mean of a - b with its t-interval; a, b: per-seed values in the same seed order."""
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    half = float(stats.t.ppf((1 + level) / 2, n - 1) * sd / np.sqrt(n))
    p = float(stats.ttest_1samp(diff, 0).pvalue) if sd > 0 else float("nan")
    return {"mean": mean, "low": mean - half, "high": mean + half, "p": p, "n": n, "positive": int((diff > 0).sum()),
            "per_seed": [float(d) for d in diff]}


def reading(result):
    if result["low"] > 0:
        return "interval above zero"
    if result["high"] < 0:
        return "interval below zero"
    return "interval includes zero"


def adjusted(runs, a, b, seeds, judge, early_until):
    """Per seed, least squares over all answers at steps 5..early_until of the score on an arm indicator
    (a = 1, b = 0), without and with the answer's length (log words) and whether it ends a sentence."""
    raw, adj = [], []
    for seed in seeds:
        rows, y = [], []
        for arm, flag in [(a, 1.0), (b, 0.0)]:
            run = runs[arm, seed]
            keep = (run["steps"] >= 5) & (run["steps"] <= early_until)
            words, ends, score = run["words"][keep].ravel(), run["ends"][keep].ravel(), run[judge][keep].ravel()
            rows.append(np.column_stack([np.ones(len(score)), np.full(len(score), flag), np.log(words + 1), ends.astype(float)]))
            y.append(score)
        X, y = np.vstack(rows), np.concatenate(y)
        raw.append(np.linalg.lstsq(X[:, :2], y, rcond=None)[0][1])
        adj.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
    return np.array(raw), np.array(adj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", required=True)
    parser.add_argument("--scores_dir", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--contrasts", nargs="+", required=True, help="A:B for arm A minus arm B")
    parser.add_argument("--beta", default="0.8")
    parser.add_argument("--early_until", type=int, default=50)
    parser.add_argument("--level", type=float, default=0.95)
    parser.add_argument("--out_json")
    args = parser.parse_args()
    contrasts = [tuple(c.split(":")) for c in args.contrasts]
    name = lambda arm: NAMES.get(arm, arm)  # noqa: E731

    runs, missing = {}, []
    for arm in args.arms:
        for seed in args.seeds:
            run = load_run(args.runs_dir, args.scores_dir, f"{arm}_b{args.beta}_s{seed}")
            if run is None:
                missing.append(f"{arm}_s{seed}")
            else:
                runs[arm, seed] = run
    print(f"== runs: {len(runs)} of {len(args.arms) * len(args.seeds)} have saved answers and second-judge scores")
    if missing:
        print("   missing: " + " ".join(missing))
    if not runs:
        raise SystemExit("nothing to analyse")
    steps = next(iter(runs.values()))["steps"]
    for key, run in runs.items():
        if list(run["steps"]) != list(steps):
            raise SystemExit(f"{key}: evals at other steps than the first run")
    first = next(iter(runs.values()))
    same_text = all(run["first"] == first["first"] for run in runs.values())
    same_score = all(np.array_equal(run["judge2"][0], first["judge2"][0]) for run in runs.values())
    spread = max(abs(run["judge2"][0].mean() - first["judge2"][0].mean()) for run in runs.values())
    print(f"   step 0: the same {len(first['first'])} answers in every run: {'yes' if same_text else 'NO'}; "
          f"the same second-judge scores for them: {'yes' if same_score else f'NO (means differ by up to {spread:.4f})'}")
    print(f"   evals at steps {' '.join(str(s) for s in steps)}; early gain = time-average of the gain over steps 0-{args.early_until}")

    result = {"level": args.level, "early_until": args.early_until, "arms": {}, "contrasts": {}, "agreement": {}, "length": {}}
    out = {(arm, seed, judge): outcomes(run, judge, args.early_until) for (arm, seed), run in runs.items() for judge in JUDGES}

    # ---------------------------------------------------------------- arms
    print("\n== each arm (mean over seeds, with the standard deviation over seeds)")
    for judge, label in JUDGES.items():
        sd0 = out[next(iter(runs)) + (judge,)]["sd0"]
        start = out[next(iter(runs)) + (judge,)]["start"]
        print(f"-- {label}: step-0 mean {start:.3f}, step-0 standard deviation over the answers {sd0:.3f}")
        print(f"   {'arm':<10} {'seeds':>5} {'early gain':>18} {'final gain':>18} {'early, in sd':>13} {'final, in sd':>13}")
        for arm in args.arms:
            seeds = [s for s in args.seeds if (arm, s) in runs]
            if not seeds:
                continue
            early = np.array([out[arm, s, judge]["early"] for s in seeds])
            final = np.array([out[arm, s, judge]["final"] for s in seeds])
            spread = (lambda v: v.std(ddof=1) if len(v) > 1 else float("nan"))
            print(f"   {name(arm):<10} {len(seeds):>5} {early.mean():>+9.3f} ± {spread(early):<6.3f} {final.mean():>+9.3f} ± {spread(final):<6.3f} "
                  f"{early.mean() / sd0:>+13.3f} {final.mean() / sd0:>+13.3f}")
            result["arms"].setdefault(arm, {})[judge] = {
                "seeds": seeds, "early": early.tolist(), "final": final.tolist(), "sd0": sd0, "start": start,
            }

    # ---------------------------------------------------------------- contrasts
    print(f"\n== contrasts, paired by seed, {100 * args.level:g}% t-intervals")
    for metric in ["early", "final"]:
        print(f"-- {metric} gain")
        for a, b in contrasts:
            seeds = [s for s in args.seeds if (a, s) in runs and (b, s) in runs]
            if len(seeds) < 2:
                print(f"   {name(a)} - {name(b)}: fewer than two seeds have both runs")
                continue
            for judge, label in JUDGES.items():
                r = paired([out[a, s, judge][metric] for s in seeds], [out[b, s, judge][metric] for s in seeds], args.level)
                sd0 = out[a, seeds[0], judge]["sd0"]
                print(f"   {name(a) + ' - ' + name(b):<20} {label:<22} {r['mean']:>+7.3f} [{r['low']:+.3f}, {r['high']:+.3f}]  p {r['p']:.4f}  "
                      f"{r['positive']}/{r['n']} seeds positive  in sd: {r['mean'] / sd0:+.3f}  ({reading(r)})")
                result["contrasts"][f"{a}:{b}:{metric}:{judge}"] = {**r, "seeds": seeds, "in_sd": r["mean"] / sd0, "reading": reading(r)}
            diffs = " ".join(f"{d:+.3f}" for d in result["contrasts"][f"{a}:{b}:{metric}:judge2"]["per_seed"])
            print(f"   {'':<20} second judge, per seed ({' '.join(str(s) for s in seeds)}): {diffs}")

    # ---------------------------------------------------------------- curves
    print("\n== second judge: mean gain over step 0 at each eval")
    print(f"   {'step':>5}" + "".join(f"{name(arm):>11}" for arm in args.arms))
    for i, step in enumerate(steps):
        cells = []
        for arm in args.arms:
            gains = [out[arm, s, "judge2"]["gain"][i] for s in args.seeds if (arm, s) in runs]
            cells.append(f"{np.mean(gains):>+11.3f}" if gains else f"{'-':>11}")
        print(f"   {step:>5}" + "".join(cells))
    result["curves"] = {
        arm: {"steps": steps.tolist(), "gain": np.mean([out[arm, s, "judge2"]["gain"] for s in args.seeds if (arm, s) in runs], axis=0).tolist()}
        for arm in args.arms if any((arm, s) in runs for s in args.seeds)
    }

    # ---------------------------------------------------------------- agreement between the judges
    print("\n== agreement (Spearman rank correlation over answers)")
    rho = lambda x, y: float(stats.spearmanr(x, y)[0])  # noqa: E731
    zero = {
        "judge2_vs_registered": rho(first["judge2"][0], first["holdout"][0]),
        "judge2_vs_training_rm": rho(first["judge2"][0], first["reward"][0]),
        "registered_vs_training_rm": rho(first["holdout"][0], first["reward"][0]),
    }
    print(f"   step 0 ({first['judge2'].shape[1]} answers of the untrained policy): second judge with the registered judge "
          f"{zero['judge2_vs_registered']:+.2f}, with the training reward model {zero['judge2_vs_training_rm']:+.2f}; "
          f"registered judge with the training reward model {zero['registered_vs_training_rm']:+.2f}")
    result["agreement"]["step0"] = zero
    print("   steps after 0, per run, mean over seeds:")
    print(f"   {'arm':<10} {'second~registered':>18} {'second~training RM':>19} {'registered~training RM':>23}")
    for arm in args.arms:
        rows = []
        for seed in args.seeds:
            if (arm, seed) in runs:
                run = runs[arm, seed]
                later = run["steps"] > 0
                rows.append([rho(run["judge2"][later].ravel(), run["holdout"][later].ravel()),
                             rho(run["judge2"][later].ravel(), run["reward"][later].ravel()),
                             rho(run["holdout"][later].ravel(), run["reward"][later].ravel())])
        if rows:
            mean = np.mean(rows, axis=0)
            print(f"   {name(arm):<10} {mean[0]:>+18.2f} {mean[1]:>+19.2f} {mean[2]:>+23.2f}")
            result["agreement"][arm] = mean.tolist()

    # ---------------------------------------------------------------- answer length
    print("\n== answer length")
    length0 = {judge: rho(first["words"][0], first[judge][0]) for judge in JUDGES}
    print("   step 0, correlation of the score with the number of words: " + ", ".join(f"{JUDGES[j]} {v:+.2f}" for j, v in length0.items()))
    result["length"]["step0_rho_words"] = length0
    for judge in ["judge2", "holdout"]:
        print(f"-- {JUDGES[judge]}: mean score by the answer's number of words, steps 5-{args.early_until}, all seeds pooled (share of the arm's answers)")
        print(f"   {'words':<8}" + "".join(f"{name(arm):>18}" for arm in args.arms))
        table = {}
        for low, high in zip(LENGTH_BINS, LENGTH_BINS[1:]):
            cells = []
            for arm in args.arms:
                words, score = [], []
                for seed in args.seeds:
                    if (arm, seed) in runs:
                        run = runs[arm, seed]
                        keep = (run["steps"] >= 5) & (run["steps"] <= args.early_until)
                        words.append(run["words"][keep].ravel())
                        score.append(run[judge][keep].ravel())
                if not words:
                    cells.append(f"{'-':>18}")
                    continue
                words, score = np.concatenate(words), np.concatenate(score)
                inside = (words >= low) & (words < high)
                cells.append(f"{score[inside].mean():>10.2f} ({100 * inside.mean():>3.0f}%)" if inside.sum() >= 20 else f"{'-':>10} ({100 * inside.mean():>3.0f}%)")
                table.setdefault(arm, []).append([low, float(score[inside].mean()) if inside.sum() >= 20 else None, float(inside.mean())])
            label = f"{low}-{high - 1}" if high < 10**6 else f"{low}+"
            print(f"   {label:<8}" + "".join(cells))
        result["length"][f"bins_{judge}"] = table
    print(f"-- contrasts over single answers (steps 5-{args.early_until}), without and with the answer's length and ending in the model; mean over seeds")
    for a, b in contrasts:
        seeds = [s for s in args.seeds if (a, s) in runs and (b, s) in runs]
        if len(seeds) < 2:
            continue
        for judge in ["judge2", "holdout"]:
            raw, adj = adjusted(runs, a, b, seeds, judge, args.early_until)
            print(f"   {name(a) + ' - ' + name(b):<20} {JUDGES[judge]:<17} unadjusted {raw.mean():>+7.3f}   adjusted {adj.mean():>+7.3f} "
                  f"(per seed {' '.join(f'{v:+.2f}' for v in adj)})")
            result["length"][f"adjusted:{a}:{b}:{judge}"] = {"unadjusted": raw.tolist(), "adjusted": adj.tolist(), "seeds": seeds}

    # ---------------------------------------------------------------- the reading fixed in advance
    print("\n== reading fixed before the scoring (early gain, second judge)")
    for a, b in contrasts:
        key = f"{a}:{b}:early:judge2"
        if key in result["contrasts"]:
            r = result["contrasts"][key]
            verdict = {"interval above zero": f"{name(a)} is ahead of {name(b)}", "interval below zero": f"{name(a)} is behind {name(b)}",
                       "interval includes zero": "no difference shown either way"}[r["reading"]]
            print(f"   {name(a)} - {name(b)}: {r['mean']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}], {r['n']} seeds: {verdict}")
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
