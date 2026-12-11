"""Independent read-out of the 7B stage-1 runs from the raw logs (does not import convergence.py).

    python experiments/analysis/readout_7b.py experiments/runs_7b experiments/analysis/out_7b/summary.json
"""
import json
import math
import os
import re
import sys

import numpy as np
from scipy import stats

RUNS = sys.argv[1]
ARMS = ["rlhf", "gaze-softmax", "gaze_shuffled-softmax", "abc", "published"]
SHORT = {"rlhf": "sparse", "gaze-softmax": "gaze", "gaze_shuffled-softmax": "shuffled", "abc": "ABC", "published": "published"}
SEEDS = list(range(8))
LEVEL = 0.9706


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trapezoid(steps, values, until):
    pts = [(s, v) for s, v in zip(steps, values) if s <= until]
    assert pts[-1][0] == until
    return sum((s2 - s1) * (v1 + v2) / 2 for (s1, v1), (s2, v2) in zip(pts, pts[1:])) / until


runs = {}
for arm in ARMS:
    for seed in SEEDS:
        d = os.path.join(RUNS, f"{arm}_b0.8_s{seed}")
        runs[arm, seed] = {
            "eval": rows(os.path.join(d, "eval.jsonl")),
            "metrics": rows(os.path.join(d, "metrics.jsonl")),
            "config": json.load(open(os.path.join(d, "config.json"))),
            "dir": d,
        }

steps = [e["step"] for e in runs["rlhf", 0]["eval"]]
out = {}
for key, run in runs.items():
    ev = run["eval"]
    assert [e["step"] for e in ev] == steps, key
    judge = [e["eval/holdout_mean"] - ev[0]["eval/holdout_mean"] for e in ev]
    rm = [e["eval/reward_mean"] - ev[0]["eval/reward_mean"] for e in ev]
    m = run["metrics"]
    assert [x["step"] for x in m] == list(range(1, 101)), key
    out[key] = {
        "early": trapezoid(steps, judge, 50), "auc": trapezoid(steps, judge, 100), "final": float(np.mean(judge[-2:])),
        "rm_early": trapezoid(steps, rm, 50), "rm_auc": trapezoid(steps, rm, 100), "rm_final": float(np.mean(rm[-2:])),
        "kl_last10": float(np.mean([x["objective/kl"] for x in m[-10:]])),
        "tokens_last10": float(np.mean([x["env/response_tokens_mean"] for x in m[-10:]])),
        "tokens_final_evals": float(np.mean([e["eval/response_tokens_mean"] for e in ev[-2:]])),
        "eos_final_evals": float(np.mean([e["eval/eos_fraction"] for e in ev[-2:]])),
        "tokens_early": trapezoid(steps, [e["eval/response_tokens_mean"] for e in ev], 50),
        "judge": judge, "rm": rm,
    }

print("== step 0 (must be the same in every run)")
print("hold-out:", sorted({r["eval"][0]["eval/holdout_mean"] for r in runs.values()}),
      "training RM:", sorted({r["eval"][0]["eval/reward_mean"] for r in runs.values()}),
      "tokens:", sorted({r["eval"][0]["eval/response_tokens_mean"] for r in runs.values()}),
      "EOS:", sorted({r["eval"][0]["eval/eos_fraction"] for r in runs.values()}),
      "hold-out sd over prompts:", sorted({round(r["eval"][0]["eval/holdout_std"], 4) for r in runs.values()}))
print("first training batch, reward by seed and arm (same seed = same prompts and first responses):")
for seed in SEEDS:
    print("  seed %d: " % seed + "  ".join("%s %.4f" % (SHORT[a], runs[a, seed]["metrics"][0]["env/reward_mean"]) for a in ARMS))


def table(title, metric, fmt="%+.3f"):
    print("\n== " + title)
    print("seed  " + "".join("%11s" % SHORT[a] for a in ARMS))
    for seed in SEEDS:
        print("%4d  " % seed + "".join("%11s" % (fmt % out[a, seed][metric]) for a in ARMS))
    print("mean  " + "".join("%11s" % (fmt % np.mean([out[a, s][metric] for s in SEEDS])) for a in ARMS))
    print("sd    " + "".join("%11s" % (fmt.replace("+", "") % np.std([out[a, s][metric] for s in SEEDS], ddof=1)) for a in ARMS))
    half = [stats.t.ppf((1 + LEVEL) / 2, 7) * np.std([out[a, s][metric] for s in SEEDS], ddof=1) / math.sqrt(8) for a in ARMS]
    print("97.06% half-width " + "".join("%9s" % (fmt.replace("+", "") % h) for h in half))


table("hold-out judge, early gain (time-average over steps 0-50)  [PRIMARY OUTCOME]", "early")
table("hold-out judge, AUC (time-average over steps 0-100)", "auc")
table("hold-out judge, final gain (mean of steps 90 and 100)", "final")
table("training RM on the evaluation prompts, early gain (steps 0-50)", "rm_early")
table("training RM on the evaluation prompts, AUC (steps 0-100)", "rm_auc")
table("training RM on the evaluation prompts, final gain (steps 90, 100)", "rm_final")
table("KL to the starting policy, mean of the last 10 PPO steps", "kl_last10", "%.1f")
table("answer length in the training batches, mean of the last 10 PPO steps (tokens)", "tokens_last10", "%.1f")
table("answer length on the evaluation prompts, mean of steps 90 and 100 (tokens)", "tokens_final_evals", "%.1f")
table("answer length on the evaluation prompts, time-average over steps 0-50 (tokens)", "tokens_early", "%.1f")
table("share of evaluation answers ending with EOS, mean of steps 90 and 100", "eos_final_evals", "%.3f")


def contrast(a, b, metric):
    d = np.array([out[a, s][metric] - out[b, s][metric] for s in SEEDS])
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = d.mean() / se
    p = 2 * stats.t.sf(abs(t), len(d) - 1)
    h = stats.t.ppf((1 + LEVEL) / 2, len(d) - 1) * se
    h95 = stats.t.ppf(0.975, len(d) - 1) * se
    wil = stats.wilcoxon(d).pvalue
    return d, d.mean(), d.mean() - h, d.mean() + h, p, h95, wil


PAIRS = [("gaze-softmax", "rlhf"), ("gaze-softmax", "gaze_shuffled-softmax"), ("abc", "rlhf"), ("published", "rlhf"),
         ("gaze_shuffled-softmax", "rlhf"), ("gaze-softmax", "abc"), ("gaze_shuffled-softmax", "abc"),
         ("gaze-softmax", "published"), ("gaze_shuffled-softmax", "published"), ("abc", "published")]
for metric, name in [("early", "hold-out early gain (PRIMARY)"), ("auc", "hold-out AUC"), ("final", "hold-out final gain"),
                     ("rm_early", "training RM early gain"), ("rm_auc", "training RM AUC"), ("rm_final", "training RM final gain"),
                     ("tokens_early", "answer length, time-average steps 0-50 (tokens)")]:
    print("\n== contrasts A - B, paired by seed: " + name)
    print("%-22s %8s %20s %9s %9s %12s  %s" % ("A - B", "mean", "97.06% interval", "p (t)", "p (Wilc.)", "seeds A>B", "per-seed differences, seeds 0-7"))
    for a, b in PAIRS:
        d, mean, low, high, p, h95, wil = contrast(a, b, metric)
        f = "%+.3f" if metric != "tokens_early" else "%+.1f"
        print("%-22s %8s %20s %9.5f %9.4f %12s  %s" % (SHORT[a] + " - " + SHORT[b], f % mean, "[" + f % low + ", " + f % high + "]", p, wil,
                                                    "%d of 8" % (d > 0).sum(), " ".join(f % x for x in d)))

print("\n== mean over the 8 seeds at each eval")
for title, key, gain, fmt in [("hold-out judge, gain over step 0", "eval/holdout_mean", True, "%+.3f"),
                              ("training RM on the evaluation prompts, gain over step 0", "eval/reward_mean", True, "%+.3f"),
                              ("answer length, tokens", "eval/response_tokens_mean", False, "%.1f"),
                              ("share of answers ending with EOS", "eval/eos_fraction", False, "%.3f"),
                              ("hold-out judge, sd over the 256 prompts", "eval/holdout_std", False, "%.3f")]:
    print("-- " + title + "   (mean, then min..max over seeds)")
    print("step " + "".join("%24s" % SHORT[a] for a in ARMS))
    for i, s in enumerate(steps):
        cells = []
        for a in ARMS:
            v = [runs[a, seed]["eval"][i][key] - (runs[a, seed]["eval"][0][key] if gain else 0) for seed in SEEDS]
            cells.append("%24s" % ((fmt + " (" + fmt + ".." + fmt + ")") % (np.mean(v), min(v), max(v))))
        print("%4d " % s + "".join(cells))

print("\n== training batches (16 prompts per step), mean over seeds of the mean over each block of 10 PPO steps")
for title, key, fmt in [("training RM's reward of the batch (what PPO maximises; the paper's 'training reward')", "env/reward_mean", "%.3f"),
                        ("hold-out judge on the same training batches", "env/holdout_mean", "%.3f"),
                        ("answer length, tokens", "env/response_tokens_mean", "%.1f"),
                        ("KL to the starting policy", "objective/kl", "%.2f"),
                        ("KL coefficient", "objective/kl_coef", "%.4f"),
                        ("sum of the per-token rewards (should equal the reward; 0.8 of it for published)", "env/token_reward_sum_mean", "%.3f")]:
    print("-- " + title)
    print("steps    " + "".join("%11s" % SHORT[a] for a in ARMS))
    for lo in range(0, 100, 10):
        print("%3d-%-3d  " % (lo + 1, lo + 10) + "".join(
            "%11s" % (fmt % np.mean([np.mean([m.get(key, float("nan")) for m in runs[a, s]["metrics"][lo:lo + 10]]) for s in SEEDS])) for a in ARMS))

print("\n== values that are not finite, anywhere in eval.jsonl / metrics.jsonl")
bad = [(k, f, r["step"], name) for k, run in runs.items() for f in ("eval", "metrics") for r in run[f] for name, v in r.items()
       if isinstance(v, float) and not math.isfinite(v)]
print(bad if bad else "none")

print("\n== steps to 80% / 90% of the sparse arm's final gain")
base_final = np.mean([out["rlhf", s]["final"] for s in SEEDS])
print("sparse arm's final gain (mean over seeds): %+.4f  -> thresholds: 80%% = %+.4f, 90%% = %+.4f" % (base_final, 0.8 * base_final, 0.9 * base_final))

print("\n== run inventory")
log = open(os.path.join(RUNS, "sweep.log"), encoding="utf-8").read().splitlines()
started, finished = {}, {}
for line in log:
    m = re.match(r"\[run(?: \(GPU \d+\))? (\d\d:\d\d:\d\d)\] (\S+):", line)
    if m:
        started[m.group(2)] = m.group(1)
    m = re.match(r"\[done(?: \(GPU \d+\))? (\d\d:\d\d:\d\d)\] (\S+)", line)
    if m:
        finished[m.group(2)] = m.group(1)


def minutes(a, b):
    ha, ma, sa = map(int, a.split(":")); hb, mb, sb = map(int, b.split(":"))
    return ((hb * 3600 + mb * 60 + sb) - (ha * 3600 + ma * 60 + sa)) % 86400 / 60


print("%-32s %9s %9s %5s %7s %7s %7s %8s %6s %5s %5s  %s" % ("run", "start", "end", "min", "s/step", "s/eval", "peak GB", "answers", "evals", "steps", "", "stdout.log: lines / problems"))
total = 0.0
for arm in ARMS:
    for seed in SEEDS:
        name = f"{arm}_b0.8_s{seed}"
        run = runs[arm, seed]
        m = run["metrics"]
        sec = np.mean([x["time/generate"] + x["time/reward"] + x["time/ppo_step"] for x in m])
        ev = np.mean([e["eval/time"] for e in run["eval"]])
        peak = max(x["memory/peak_gb"] for x in m)
        text = open(os.path.join(run["dir"], "stdout.log"), encoding="utf-8", errors="replace").read()
        problems = [w for w in ("Traceback", "Error", "error", "nan", "NaN", "CUDA out of memory", "Killed") if w in text]
        saved = [len(r["samples"]) for r in rows(os.path.join(run["dir"], "samples.jsonl"))]
        mins = minutes(started[name], finished[name])
        total += mins
        has_model = os.path.exists(os.path.join(run["dir"], "model"))
        print("%-32s %9s %9s %5.0f %7.1f %7.1f %7.1f %8s %6d %5d %5s  %d / %s" % (
            name, started[name], finished[name], mins, sec, ev, peak,
            "%d x%d" % (saved[0], len(saved)) if len(set(saved)) == 1 else str(saved), len(run["eval"]), len(m), "",
            len(text.splitlines()), problems or "none"))
print("GPU-hours of the 40 kept runs: %.1f" % (total / 60))

print("\n== configuration: keys whose value differs between runs")
keys = sorted(set().union(*(r["config"] for r in runs.values())))
for k in keys:
    values = {json.dumps(r["config"].get(k)) for r in runs.values()}
    if len(values) > 1:
        print("  %s: %s" % (k, sorted(values) if k not in ("run_name",) else "(one per run)"))
print("shared settings:", {k: runs["rlhf", 0]["config"][k] for k in keys if len({json.dumps(r["config"].get(k)) for r in runs.values()}) == 1})

if len(sys.argv) > 2:
    summary = json.load(open(sys.argv[2]))
    worst = 0.0
    for arm in ARMS:
        for r in summary["per_run"][arm]:
            mine = out[arm, r["seed"]]
            for theirs_key, mine_key in [("early", "early"), ("auc", "auc"), ("final", "final"), ("rm_early", "rm_early"), ("rm_auc", "rm_auc"), ("rm_final", "rm_final")]:
                if theirs_key in r:
                    worst = max(worst, abs(r[theirs_key] - mine[mine_key]))
    print("\n== against convergence.py's per-run values: largest difference %.2e; per-run keys there: %s" % (worst, sorted(summary["per_run"]["rlhf"][0])))
    for c in summary["contrasts"]:
        d, mean, low, high, p, h95, wil = contrast(c["a"], c["b"], "early")
        print("   %s - %s early: this script %+.6f [%+.6f, %+.6f] p %.6f | convergence.py %+.6f [%+.6f, %+.6f] p %.6f" % (
            SHORT[c["a"]], SHORT[c["b"]], mean, low, high, p, c["early"]["diff"], c["early"]["low"], c["early"]["high"], c["early"]["p"]))
