"""
Writes experiments/RESULTS.md: the results of the experiments as numbers, without interpretation.

    python experiments/analysis/make_results.py

Run from the repository root. Every number is computed here from the run logs (eval.jsonl,
metrics.jsonl), the saved answers (samples.jsonl) and the second judge's scores, and then compared
with the registered analysis (convergence.py's summary.json) and with the second judge's read-outs
(judge2_analysis.py --out_json). The script stops if a number differs.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge2_analysis import load_run, paired, read_rows  # noqa: E402

E = "experiments"
A = f"{E}/analysis"
OUT = f"{E}/RESULTS.md"

EXPERIMENTS = [
    {
        "id": "1", "title": "GazeDistrib in ABC's setup, seeds 0-7 (\"stage 1\")",
        "setup": [
            "Policy: `VMware/open-llama-7b-open-instruct` with LoRA adapters.",
            "Training reward model: `weqweasdas/hh_rlhf_rm_open_llama_3b`. PPO receives its raw score.",
            "Every arm uses the same reward model. The arms differ only in where the score is placed in the answer.",
            "40 runs: 5 arms, seeds 0-7. No run failed.",
        ],
        "arms": [
            ("rlhf", "Sparse", "The whole score is placed on the last token. This is the baseline."),
            ("gaze-softmax", "GazeDistrib", "0.8 of the score is spread over the answer by the softmax of the predicted reading time. 0.2 stays on the last token."),
            ("gaze_shuffled-softmax", "Shuffled gaze", "The same weights as GazeDistrib, in shuffled order within each answer."),
            ("abc", "ABC", "The score is spread by the reward model's own attention (Chan et al. 2024)."),
            ("published", "Published placement", "The placement that the paper's earlier public code computed. It is not a gaze method."),
        ],
        "dirs": {}, "default_dir": f"{E}/runs_7b", "seeds": list(range(8)),
        "scores": f"{E}/judge2/gazedistrib", "second_seeds": list(range(1, 8)),
        "contrasts": [("gaze-softmax", "rlhf"), ("gaze-softmax", "gaze_shuffled-softmax"), ("gaze_shuffled-softmax", "rlhf"),
                      ("abc", "rlhf"), ("published", "rlhf"), ("gaze-softmax", "abc")],
        "summary": f"{A}/out_7b/summary.json", "judge2_json": f"{A}/out_final/judge2_gazedistrib.json",
        "rm_units": "raw",
        "sets": [("registered", list(range(8))), ("training", list(range(8))), ("second", list(range(1, 8))),
                 ("registered", list(range(1, 8))), ("training", list(range(1, 8)))],
        "step_sets": [("registered", list(range(8))), ("second", list(range(1, 8))), ("training", list(range(8)))],
        "second_note": "The second judge scored seeds 1-7. Seed 0 of four arms saved only 4 of its 256 answers per eval, so it cannot be scored.",
    },
    {
        "id": "2", "title": "GazeDistrib against shuffled gaze in ABC's setup, new seeds 8-17",
        "setup": [
            "The same code, settings and reward model as experiment 1.",
            "20 runs: 2 arms, seeds 8-17. No run failed.",
        ],
        "arms": [
            ("gaze-softmax", "GazeDistrib", "As in experiment 1."),
            ("gaze_shuffled-softmax", "Shuffled gaze", "As in experiment 1."),
        ],
        "dirs": {}, "default_dir": f"{E}/runs_7b_ext", "seeds": list(range(8, 18)),
        "scores": f"{E}/judge2/gazedistrib_ext", "second_seeds": list(range(8, 18)),
        "contrasts": [("gaze-softmax", "gaze_shuffled-softmax")],
        "summary": None, "judge2_json": f"{A}/out_final/judge2_gazedistrib_ext.json",
        "rm_units": "raw",
        "sets": [("second", list(range(8, 18))), ("registered", list(range(8, 18))), ("training", list(range(8, 18)))],
        "step_sets": [("registered", list(range(8, 18))), ("second", list(range(8, 18))), ("training", list(range(8, 18)))],
        "second_note": "The second judge scored all ten seeds.",
    },
    {
        "id": "3", "title": "The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline, seeds 0-7",
        "setup": [
            "Policy: `VMware/open-llama-7b-open-instruct` with LoRA adapters, as in experiment 1.",
            "Training reward models: for each seed, one plain and one gaze reward model, trained by us on OASST1 (base `unsloth/mistral-7b-v0.3`, LoRA).",
            "PPO receives the standardised score: (score - m) / s, where m and s are the mean and the standard deviation of that reward model's scores for the 256 step-0 answers.",
            "24 runs: 3 arms, seeds 0-7. No run failed. The first two arms are the GazeRM experiment. The third arm was added later.",
        ],
        "arms": [
            ("rm-plain", "Plain RM, sparse", "Sparse reward from the seed's plain reward model. This is the baseline."),
            ("rm-gaze", "Gaze RM, sparse", "Sparse reward from the seed's gaze reward model. This is GazeRM."),
            ("rm-plain-gaze", "Plain RM, GazeDistrib", "The seed's plain reward model, with the score placed as GazeDistrib places it."),
        ],
        "dirs": {"rm-plain-gaze": f"{E}/runs_gazerm_shared"}, "default_dir": f"{E}/runs_gazerm", "seeds": list(range(8)),
        "scores": f"{E}/judge2/gazerm_three", "second_seeds": list(range(8)),
        "contrasts": [("rm-gaze", "rm-plain"), ("rm-plain-gaze", "rm-plain"), ("rm-gaze", "rm-plain-gaze")],
        "summary": f"{A}/out_gazerm_three/summary.json", "judge2_json": f"{A}/out_final/judge2_gazerm_three.json",
        "rm_units": "own_sd",
        "sets": [("registered", list(range(8))), ("second", list(range(8))), ("training", list(range(8)))],
        "step_sets": [("registered", list(range(8))), ("second", list(range(8))), ("training", list(range(8)))],
        "second_note": "The second judge scored all eight seeds.",
    },
    {
        "id": "0", "title": "Earlier, smaller experiment: TinyLlama-1.1B, seeds 0-2",
        "setup": [
            "Policy: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`. Training reward model: `Ray2333/gpt2-large-helpful-reward_model`, raw score.",
            "15 runs: 5 arms, seeds 0-2. Evals every 10 steps (11 evals). No second judge.",
            "In this experiment the arms did not all train on the same batches (Appendix C).",
        ],
        "arms": [
            ("rlhf", "Sparse", "The whole score on the last token."),
            ("gaze-softmax", "GazeDistrib, softmax", "Weights: softmax of the predicted reading time."),
            ("gaze_shuffled-softmax", "Shuffled gaze, softmax", "The same weights in shuffled order."),
            ("uniform", "Uniform", "The same weight on every token."),
            ("gaze-proportional", "GazeDistrib, proportional", "Weights: predicted reading time divided by its sum."),
        ],
        "dirs": {}, "default_dir": f"{E}/runs", "seeds": [0, 1, 2],
        "scores": None, "second_seeds": [],
        "contrasts": None,  # taken from the summary
        "summary": f"{A}/out/summary.json", "judge2_json": None,
        "rm_units": "raw",
        "sets": [("registered", [0, 1, 2]), ("training", [0, 1, 2])],
        "step_sets": [("registered", [0, 1, 2]), ("training", [0, 1, 2])],
        "second_note": "",
    },
]
SCORER = {"registered": "Registered judge", "second": "Second judge", "training": "Training reward model"}
OUTCOMES = [("early", "Early gain (steps 0-50)"), ("auc", "Whole-run average (steps 0-100)"),
            ("final", "Final gain (mean of steps 90 and 100)"), ("step100", "Gain at step 100")]
checks = {"n": 0, "largest": 0.0}


def check(mine, theirs, what, tol=1e-9):
    if theirs is None or (isinstance(theirs, float) and math.isnan(theirs)):
        return
    gap = abs(mine - theirs)
    checks["n"] += 1
    checks["largest"] = max(checks["largest"], gap)
    if gap > tol:
        raise SystemExit(f"{what}: computed {mine!r}, the earlier analysis has {theirs!r}")


# ---------------------------------------------------------------- loading
def load(exp):
    runs = {}
    for arm, _, _ in exp["arms"]:
        directory = exp["dirs"].get(arm, exp["default_dir"])
        for seed in exp["seeds"]:
            name = f"{arm}_b0.8_s{seed}"
            ev = read_rows(os.path.join(directory, name, "eval.jsonl"))
            tr = read_rows(os.path.join(directory, name, "metrics.jsonl"))
            run = {
                "name": name, "dir": directory,
                "steps": np.array([r["step"] for r in ev]),
                "registered_score": np.array([r["eval/holdout_mean"] for r in ev]),
                "training_score": np.array([r["eval/reward_mean"] for r in ev]),
                "tokens": np.array([r["eval/response_tokens_mean"] for r in ev]),
                "eos": np.array([r["eval/eos_fraction"] for r in ev]),
                "rm_sd0": ev[0].get("eval/reward_std"),
                "train": tr,
            }
            run["gain"] = {"registered": run["registered_score"] - run["registered_score"][0]}
            training = run["training_score"] - run["training_score"][0]
            run["gain"]["training"] = training / run["rm_sd0"] if exp["rm_units"] == "own_sd" else training
            if seed in exp["second_seeds"]:
                answers = load_run(directory, exp["scores"], name)
                if answers is None or answers["judge2"].shape[1] != 256:
                    raise SystemExit(f"{name}: the second judge's scores of all 256 answers are missing")
                if list(answers["steps"]) != list(run["steps"]):
                    raise SystemExit(f"{name}: answers and evals do not line up")
                check(float(answers["holdout"].mean(1)[-1]), float(run["registered_score"][-1]), f"{name}: saved answers against eval.jsonl", 1e-5)
                run["answers"] = answers
                run["second_score"] = answers["judge2"].mean(1)
                run["gain"]["second"] = run["second_score"] - run["second_score"][0]
            runs[arm, seed] = run
    return runs


def time_average(steps, gain, until):
    keep = steps <= until
    return float(np.sum(np.diff(steps[keep]) * (gain[keep][:-1] + gain[keep][1:]) / 2) / until)


def outcome(run, scorer, which):
    steps, gain = run["steps"], run["gain"][scorer]
    if which == "early":
        return time_average(steps, gain, 50)
    if which == "auc":
        return time_average(steps, gain, 100)
    if which == "final":
        return float(gain[-2:].mean())
    return float(gain[-1])


def t_interval(values, level=0.95):
    v = np.asarray(values, dtype=float)
    half = float(stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
    return float(v.mean()), half


# ---------------------------------------------------------------- formatting
def num(x, digits=3):
    return f"{x:+.{digits}f}"


def p_value(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def mean_pm(values):
    mean, half = t_interval(values)
    return f"{num(mean)} ± {half:.3f}"


def contrast_cell(res, with_p=True):
    text = f"{num(res['mean'])} [{num(res['low'])}, {num(res['high'])}]"
    if with_p:
        text += f", p {p_value(res['p'])}"
    text += f", {res['positive']}/{res['n']}"
    if res["low"] > 0 or res["high"] < 0:
        text += " *"
    return text


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines + [""]


def seeds_text(seeds):
    return f"seeds {seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else f"seed {seeds[0]}"


def label_of(exp, arm):
    return next(label for key, label, _ in exp["arms"] if key == arm)


def unit_of(exp, scorer, runs):
    first = runs[exp["arms"][0][0], (exp["second_seeds"] or exp["seeds"])[0]]
    if scorer == "registered":
        extra = f" The 256 step-0 answers have a mean of {first['registered_score'][0]:.3f}" + (
            f" and a standard deviation of {first['answers']['holdout'][0].std(ddof=1):.3f}." if "answers" in first else ".")
        return "Unit: the registered judge's score." + extra
    if scorer == "second":
        return (f"Unit: the second judge's score. The 256 step-0 answers have a mean of {first['second_score'][0]:.3f} "
                f"and a standard deviation of {first['answers']['judge2'][0].std(ddof=1):.3f}.")
    if exp["rm_units"] == "own_sd":
        return ("Unit: each run's gain by its own reward model, divided by the standard deviation of that model's scores for the "
                "256 step-0 answers. The arms have different reward models, so a contrast compares two such standardised gains.")
    extra = f" The 256 step-0 answers have a mean of {first['training_score'][0]:.3f}" + (
        f" and a standard deviation of {first['answers']['reward'][0].std(ddof=1):.3f}." if "answers" in first else ".")
    return "Unit: the training reward model's raw score." + extra


# ---------------------------------------------------------------- verification against the earlier analyses
def verify(exp, runs):
    if exp["summary"]:
        with open(exp["summary"], encoding="utf-8") as f:
            summary = json.load(f)
        level = summary["level"]
        for arm, _, _ in exp["arms"]:
            theirs = {row["seed"]: row for row in summary["per_run"][arm]}
            for seed in exp["seeds"]:
                run = runs[arm, seed]
                for key, scorer, which in [("early", "registered", "early"), ("auc", "registered", "auc"), ("final", "registered", "final"),
                                           ("rm_early", "training", "early"), ("rm_auc", "training", "auc"), ("rm_final", "training", "final")]:
                    check(outcome(run, scorer, which), theirs[seed].get(key), f"{run['name']} {key}")
                check(float(np.mean([r["objective/kl"] for r in run["train"]][-10:])), theirs[seed].get("final_kl"), f"{run['name']} final_kl")
                check(float(run["tokens"][-1]), theirs[seed].get("final_length"), f"{run['name']} final_length")
                check(float(run["eos"][-1]), theirs[seed].get("final_eos"), f"{run['name']} final_eos")
            for key, scorer, which in [("early", "registered", "early"), ("auc", "registered", "auc"), ("final", "registered", "final"),
                                       ("rm_early", "training", "early"), ("rm_auc", "training", "auc"), ("rm_final", "training", "final")]:
                if key in summary["arms"][arm]:
                    mean, half = t_interval([outcome(runs[arm, s], scorer, which) for s in exp["seeds"]], level)
                    check(mean, summary["arms"][arm][key]["mean"], f"{arm} {key} mean")
                    check(half, summary["arms"][arm][key]["half_width"], f"{arm} {key} half-width")
        for row in summary["contrasts"]:
            for key, scorer, which in [("early", "registered", "early"), ("auc", "registered", "auc"), ("final", "registered", "final"), ("rm_auc", "training", "auc")]:
                if key not in row:
                    continue
                seeds = row[key]["seeds"]
                res = paired([outcome(runs[row["a"], s], scorer, which) for s in seeds], [outcome(runs[row["b"], s], scorer, which) for s in seeds], level)
                for mine, theirs in [("mean", "diff"), ("low", "low"), ("high", "high"), ("p", "p")]:
                    check(res[mine], row[key][theirs], f"{row['a']} - {row['b']} {key} {theirs}")
    if exp["judge2_json"]:
        with open(exp["judge2_json"], encoding="utf-8") as f:
            readout = json.load(f)
        names = {"judge2": "second", "holdout": "registered", "reward": "training"}
        for arm, _, _ in exp["arms"]:
            for theirs, scorer in names.items():
                entry = readout["arms"][arm][theirs]
                for seed, early, final in zip(entry["seeds"], entry["early"], entry["final"]):
                    scale = runs[arm, seed]["rm_sd0"] if (scorer == "training" and exp["rm_units"] == "own_sd") else 1.0
                    check(outcome(runs[arm, seed], scorer, "early") * scale, early, f"{arm} s{seed} early by {scorer}", 1e-5)
                    check(outcome(runs[arm, seed], scorer, "step100") * scale, final, f"{arm} s{seed} step 100 by {scorer}", 1e-5)
        for key, theirs in readout["contrasts"].items():
            a, b, which, judge = key.split(":")
            if judge == "reward" and exp["rm_units"] == "own_sd":
                continue  # the read-out compares raw scores of different reward models there
            seeds = exp["second_seeds"]
            res = paired([outcome(runs[a, s], names[judge], "early" if which == "early" else "step100") for s in seeds],
                         [outcome(runs[b, s], names[judge], "early" if which == "early" else "step100") for s in seeds], 0.95)
            for field in ("mean", "low", "high", "p"):
                check(res[field], theirs[field], f"{key} {field}", 1e-5)
            check(res["positive"], theirs["positive"], f"{key} seeds positive")
        return readout
    return None


# ---------------------------------------------------------------- sections
def arms_and_contrasts(exp, runs, contrasts):
    out = []
    for scorer, seeds in exp["sets"]:
        out += [f"**{SCORER[scorer]}, {seeds_text(seeds)} ({len(seeds)} seeds per arm).** {unit_of(exp, scorer, runs)}", ""]
        rows = [[label] + [mean_pm([outcome(runs[arm, s], scorer, which) for s in seeds]) for which, _ in OUTCOMES] for arm, label, _ in exp["arms"]]
        out += table(["Arm"] + [name for _, name in OUTCOMES], rows)
        rows = []
        for a, b in contrasts:
            rows.append([f"{label_of(exp, a)} minus {label_of(exp, b)}"] + [
                contrast_cell(paired([outcome(runs[a, s], scorer, which) for s in seeds], [outcome(runs[b, s], scorer, which) for s in seeds], 0.95))
                for which, _ in OUTCOMES])
        out += table(["Contrast"] + [name for _, name in OUTCOMES], rows)
    return out


def registered_level(exp, runs, contrasts):
    """Stage 1 only: the contrasts at the level of its two-look rule."""
    with open(exp["summary"], encoding="utf-8") as f:
        level = json.load(f)["level"]
    if abs(level - 0.95) < 1e-9:
        return []
    out = [f"**The same contrasts at the level of the decision rule ({level:.2%} intervals), registered judge, {seeds_text(exp['seeds'])}.** "
           "The rule for this experiment has two possible looks, so it uses this level instead of 95%.", ""]
    rows = []
    for a, b in contrasts:
        cells = []
        for which in ("early", "auc", "final"):
            res = paired([outcome(runs[a, s], "registered", which) for s in exp["seeds"]], [outcome(runs[b, s], "registered", which) for s in exp["seeds"]], level)
            cells.append(contrast_cell(res, with_p=False))
        rows.append([f"{label_of(exp, a)} minus {label_of(exp, b)}"] + cells)
    return out + table(["Contrast", "Early gain", "Whole-run average", "Final gain"], rows)


def run_facts(exp, runs, summary):
    out = ["**Other quantities per arm** (mean over seeds ± half-width of the 95% interval).", ""]
    rows = []
    for arm, label, _ in exp["arms"]:
        seeds = exp["seeds"]
        kl = [float(np.mean([r["objective/kl"] for r in runs[arm, s]["train"]][-10:])) for s in seeds]
        tok = [float(runs[arm, s]["tokens"][-1]) for s in seeds]
        eos = [float(runs[arm, s]["eos"][-1]) for s in seeds]
        cells = [label, "%.1f ± %.1f" % t_interval(kl), "%.0f ± %.0f" % t_interval(tok), "%.2f ± %.2f" % t_interval(eos)]
        if summary:
            for key in ("steps_to_80", "steps_to_90"):
                entry = summary["arms"][arm][key]
                cells.append("not reached (0 of %d seeds)" % len(seeds) if not entry["n_reached"] else f"median {entry['median']:g} ({entry['n_reached']} of {len(seeds)} seeds)")
        rows.append(cells)
    header = ["Arm", "KL from the starting policy, mean of the last 10 steps", "Answer tokens at step 100", "Share of answers ending with EOS at step 100"]
    if summary:
        base = label_of(exp, summary["baseline_arm"])
        header += [f"Steps to 80% of the {base} arm's final gain", f"Steps to 90% of the {base} arm's final gain"]
        out[0] = out[0][:-1] + f" The {base} arm's final gain by the registered judge is {num(summary['baseline_final_validation'])}."
    return out + table(header, rows)


def answers_by_eval(exp, runs):
    steps = list(runs[exp["arms"][0][0], exp["seeds"][0]]["steps"])
    out = ["**The answers at each eval** (mean over seeds). Tokens and the share ending with EOS use every seed. "
           + ("Words and the share of finished answers use the seeds with all answers saved "
              f"({seeds_text(exp['second_seeds'])}). An answer is \"finished\" if it ends a sentence; an answer that is not was cut off at the 128-token limit in most cases." if exp["second_seeds"] else ""), ""]
    rows = []
    for arm, label, _ in exp["arms"]:
        rows.append([label, "tokens"] + ["%.0f" % np.mean([runs[arm, s]["tokens"][i] for s in exp["seeds"]]) for i in range(len(steps))])
        rows.append([label, "ends with EOS"] + ["%.0f%%" % (100 * np.mean([runs[arm, s]["eos"][i] for s in exp["seeds"]])) for i in range(len(steps))])
        if exp["second_seeds"]:
            rows.append([label, "words"] + ["%.0f" % np.mean([runs[arm, s]["answers"]["words"][i].mean() for s in exp["second_seeds"]]) for i in range(len(steps))])
            rows.append([label, "finished"] + ["%.0f%%" % (100 * np.mean([runs[arm, s]["answers"]["ends"][i].mean() for s in exp["second_seeds"]])) for i in range(len(steps))])
    return out + table(["Arm", "Quantity"] + [f"step {s}" for s in steps], rows)


def second_judge_extras(exp, runs, readout):
    out = []
    names = [arm for arm, _, _ in exp["arms"]]
    agreement = readout["agreement"]
    out += ["**Agreement between the scorers over single answers** (Spearman rank correlation). After step 0 it is computed per run and averaged over seeds.", ""]
    rows = [["Step 0 (256 answers, the same in every run)", "%+.2f" % agreement["step0"]["judge2_vs_registered"],
             "%+.2f" % agreement["step0"]["judge2_vs_training_rm"], "%+.2f" % agreement["step0"]["registered_vs_training_rm"]]]
    rows += [[f"{label_of(exp, arm)}, steps after 0"] + ["%+.2f" % v for v in agreement[arm]] for arm in names]
    out += table(["Answers", "Second judge with registered judge", "Second judge with training reward model", "Registered judge with training reward model"], rows)
    if exp["rm_units"] == "own_sd":
        out += ["In this experiment the step-0 row uses the reward model of the first run in the list (plain reward model, seed 0). "
                "The values for every seed's two reward models are in the table of reward models below.", ""]
    rho = readout["length"]["step0_rho_words"]
    out += [f"**Score and answer length.** At step 0, the rank correlation of the score with the number of words is "
            f"{rho['judge2']:+.2f} for the second judge, {rho['holdout']:+.2f} for the registered judge and {rho['reward']:+.2f} for the training reward model"
            + (" (plain reward model, seed 0)." if exp["rm_units"] == "own_sd" else "."), "",
            "Mean score by the answer's number of words, answers of steps 5-50, all scored seeds pooled. In brackets: the share of the arm's answers in that length group.", ""]
    edges = ["0-9", "10-19", "20-29", "30-44", "45-59", "60-79", "80 or more"]
    for key, judge in [("bins_judge2", "Second judge"), ("bins_holdout", "Registered judge")]:
        rows = [[edges[i]] + [f"{readout['length'][key][arm][i][1]:+.2f} ({readout['length'][key][arm][i][2]:.0%})" for arm in names] for i in range(len(edges))]
        out += table([f"{judge}: words"] + [label_of(exp, arm) for arm in names], rows)
    out += ["**Contrasts over single answers, without and with the answer's length and ending in the model.** For each seed, a least-squares fit over all answers "
            "of steps 5-50 gives the difference between the two arms. \"Adjusted\" adds the logarithm of the number of words and whether the answer ends a sentence to the fit. "
            "The table gives the mean over seeds and, in brackets, the number of seeds with a positive value.", ""]
    rows = []
    for a, b in exp["contrasts"]:
        cells = [f"{label_of(exp, a)} minus {label_of(exp, b)}"]
        for judge in ("judge2", "holdout"):
            entry = readout["length"][f"adjusted:{a}:{b}:{judge}"]
            for kind in ("unadjusted", "adjusted"):
                values = np.array(entry[kind])
                cells.append(f"{values.mean():+.3f} ({int((values > 0).sum())}/{len(values)})")
        rows.append(cells)
    out += table(["Contrast", "Second judge, unadjusted", "Second judge, adjusted", "Registered judge, unadjusted", "Registered judge, adjusted"], rows)
    out += ["Scores of finished and of cut-off answers, answers of steps 5-50, all scored seeds pooled.", ""]
    rows = []
    for arm in names:
        pick = lambda key: np.concatenate([runs[arm, s]["answers"][key][(runs[arm, s]["steps"] >= 5) & (runs[arm, s]["steps"] <= 50)].ravel() for s in exp["second_seeds"]])
        words, done, second, registered = pick("words"), pick("ends"), pick("judge2"), pick("holdout")
        rows.append([label_of(exp, arm), f"{words.mean():.1f}", f"{np.mean(words < 20):.0%}", f"{np.mean(words >= 80):.0%}", f"{done.mean():.0%}",
                     f"{second[done].mean():+.2f}", f"{second[~done].mean():+.2f}", f"{registered[done].mean():+.2f}", f"{registered[~done].mean():+.2f}"])
    out += table(["Arm", "Mean words", "Under 20 words", "80 words or more", "Finished", "Second judge: finished", "Second judge: cut off",
                  "Registered judge: finished", "Registered judge: cut off"], rows)
    return out


def per_step(exp, runs, contrasts):
    steps = list(runs[exp["arms"][0][0], exp["seeds"][0]]["steps"])
    out = [f"### Experiment {exp['id']}: {exp['title']}", ""]
    for scorer, seeds in exp["step_sets"]:
        out += [f"Mean gain over step 0 at each eval. {SCORER[scorer]}, {seeds_text(seeds)}.", ""]
        rows = [[label] + [num(np.mean([runs[arm, s]["gain"][scorer][i] for s in seeds])) for i in range(len(steps))] for arm, label, _ in exp["arms"]]
        out += table(["Arm"] + [f"step {s}" for s in steps], rows)
    for a, b in contrasts:
        out += [f"{label_of(exp, a)} minus {label_of(exp, b)}: difference in the gain at each eval, paired by seed. "
                "Each cell: mean, 95% interval, seeds with a positive difference. `*` marks an interval that excludes zero.", ""]
        rows = []
        for i, step in enumerate(steps):
            if step == 0:
                continue
            rows.append([f"{step}"] + [contrast_cell(paired([runs[a, s]["gain"][scorer][i] for s in seeds], [runs[b, s]["gain"][scorer][i] for s in seeds], 0.95), with_p=False)
                                       for scorer, seeds in exp["step_sets"]])
        out += table(["Step"] + [f"{SCORER[scorer]} ({seeds_text(seeds)})" for scorer, seeds in exp["step_sets"]], rows)
    return out


def per_seed(exp, runs):
    out = [f"### Experiment {exp['id']}: {exp['title']}", ""]
    for scorer, seeds in exp["step_sets"]:
        out += [f"{SCORER[scorer]}. One row per run.", ""]
        rows = [[label, seed] + [num(outcome(runs[arm, seed], scorer, which)) for which, _ in OUTCOMES] for arm, label, _ in exp["arms"] for seed in seeds]
        out += table(["Arm", "Seed"] + [name for _, name in OUTCOMES], rows)
    return out


def training_batches(exp, runs):
    windows = [(a, a + 9) for a in range(1, 100, 10)]
    reward_note = ("the standardised score that PPO received" if exp["rm_units"] == "own_sd" else "the reward model's raw score, which PPO received")
    out = [f"### Experiment {exp['id']}: {exp['title']}", "",
           f"Each PPO step trains on a batch of 16 prompts. The table gives means over blocks of 10 steps and over seeds. Reward: {reward_note}.", ""]
    rows = []
    for arm, label, _ in exp["arms"]:
        for key, name, fmt in [("env/reward_mean", "reward", "%+.2f"), ("env/response_tokens_mean", "answer tokens", "%.0f"), ("objective/kl", "KL from the starting policy", "%.1f")]:
            cells = []
            for a, b in windows:
                cells.append(fmt % np.mean([np.mean([r[key] for r in runs[arm, s]["train"] if a <= r["step"] <= b]) for s in exp["seeds"]]))
            rows.append([label, name] + cells)
    return out + table(["Arm", "Quantity"] + [f"steps {a}-{b}" for a, b in windows], rows)


def reward_models(exp, runs):
    out = []
    with open(f"{A}/out_gazerm/reward_models.md", encoding="utf-8") as f:
        text = f.read().strip().split("\n")
    out += ["**The 16 reward models.** The next lines are the unedited output of `rm_pairs.py`.", ""] + text[2:] + [""]
    out += ["**The reward models on the 256 step-0 answers** (the answers of the untrained policy, the same in every run). "
            "Spearman rank correlation of each reward model's score with the two judges, with the number of words in the answer, and with the other reward model of the seed. "
            "The last two columns give the standard deviation of the scores, which is the s of the standardisation.", ""]
    rows, columns = [], []
    for seed in exp["seeds"]:
        p, g = runs["rm-plain", seed]["answers"], runs["rm-gaze", seed]["answers"]
        rho = lambda x, y: float(stats.spearmanr(x, y)[0])
        values = [rho(p["reward"][0], p["holdout"][0]), rho(g["reward"][0], g["holdout"][0]), rho(p["reward"][0], p["judge2"][0]), rho(g["reward"][0], g["judge2"][0]),
                  rho(p["reward"][0], p["words"][0]), rho(g["reward"][0], g["words"][0]), rho(p["reward"][0], g["reward"][0])]
        columns.append(values)
        rows.append([seed] + ["%+.2f" % v for v in values] + ["%.2f" % p["reward"][0].std(ddof=1), "%.2f" % g["reward"][0].std(ddof=1)])
    rows.append(["mean"] + ["%+.2f" % v for v in np.mean(columns, axis=0)] + ["", ""])
    out += table(["Seed", "Plain RM with registered judge", "Gaze RM with registered judge", "Plain RM with second judge", "Gaze RM with second judge",
                  "Plain RM with number of words", "Gaze RM with number of words", "Plain RM with gaze RM", "Plain RM: s", "Gaze RM: s"], rows)
    out += ["Seeds whose gain at step 100 by their own reward model is above zero: "
            + "; ".join(f"{label}: {sum(outcome(runs[arm, s], 'training', 'step100') > 0 for s in exp['seeds'])} of {len(exp['seeds'])}" for arm, label, _ in exp["arms"]) + ".", ""]
    return out


def pooled(runs1, runs2):
    out = []
    rows = []
    for scorer in ("second", "registered", "training"):
        cells = [SCORER[scorer]]
        for which, _ in OUTCOMES:
            a = [outcome(runs1["gaze-softmax", s], scorer, which) for s in range(1, 8)] + [outcome(runs2["gaze-softmax", s], scorer, which) for s in range(8, 18)]
            b = [outcome(runs1["gaze_shuffled-softmax", s], scorer, which) for s in range(1, 8)] + [outcome(runs2["gaze_shuffled-softmax", s], scorer, which) for s in range(8, 18)]
            cells.append(contrast_cell(paired(a, b, 0.95)))
        rows.append(cells)
    out += table(["GazeDistrib minus shuffled gaze, 17 seeds"] + [name for _, name in OUTCOMES], rows)
    rows = []
    for scorer in ("registered", "training"):
        cells = [SCORER[scorer]]
        for which, _ in OUTCOMES:
            a = [outcome(runs1["gaze-softmax", s], scorer, which) for s in range(8)] + [outcome(runs2["gaze-softmax", s], scorer, which) for s in range(8, 18)]
            b = [outcome(runs1["gaze_shuffled-softmax", s], scorer, which) for s in range(8)] + [outcome(runs2["gaze_shuffled-softmax", s], scorer, which) for s in range(8, 18)]
            cells.append(contrast_cell(paired(a, b, 0.95)))
        rows.append(cells)
    out += ["The registered judge and the training reward model also scored seed 0. With seed 0 included (seeds 0-17, 18 seeds):", ""]
    out += table(["GazeDistrib minus shuffled gaze, 18 seeds"] + [name for _, name in OUTCOMES], rows)
    return out


def verbatim(path, first=None, last=None):
    with open(path, encoding="utf-8") as f:
        lines = f.read().rstrip("\n").split("\n")
    return ["```text"] + lines[first:last] + ["```", ""]


# ---------------------------------------------------------------- the document
def main():
    data, readouts, summaries, contrasts = {}, {}, {}, {}
    for exp in EXPERIMENTS:
        data[exp["id"]] = load(exp)
        readouts[exp["id"]] = verify(exp, data[exp["id"]])
        summaries[exp["id"]] = json.load(open(exp["summary"], encoding="utf-8")) if exp["summary"] else None
        contrasts[exp["id"]] = exp["contrasts"] or [(row["a"], row["b"]) for row in summaries[exp["id"]]["contrasts"]]
    by_id = {exp["id"]: exp for exp in EXPERIMENTS}
    get = lambda i, a, b, scorer, which, seeds, level=0.95: paired([outcome(data[i][a, s], scorer, which) for s in seeds],
                                                                    [outcome(data[i][b, s], scorer, which) for s in seeds], level)
    short = lambda res: f"{num(res['mean'])} [{num(res['low'])}, {num(res['high'])}]"

    doc = ["# Results of the gaze-RLHF experiments: the numbers", "",
           "This document lists the results of every experiment. It gives numbers and says how each number was computed. "
           "It does not interpret them.", "",
           "Paper: \"Enhancing RLHF with Human Gaze Modeling\" (arXiv 2507.09016). It proposes two methods. "
           "GazeDistrib spreads the reward model's score over the answer by predicted human reading time. "
           "GazeRM trains PPO against a reward model that reads predicted gaze features.", "",
           "## Contents", "",
           "- How to read the tables",
           "- Experiment 1. GazeDistrib in ABC's setup, seeds 0-7",
           "- Experiment 2. GazeDistrib against shuffled gaze, new seeds 8-17",
           "- Experiment 3. The GazeRM baseline: GazeRM, and GazeDistrib on the same baseline",
           "- Experiment 0. The earlier TinyLlama-1.1B experiment",
           "- What the rules fixed beforehand returned",
           "- Appendix A. Every eval step",
           "- Appendix B. Every run",
           "- Appendix C. The training batches",
           "- Appendix D. Descriptive read-outs of the saved answers",
           "- Appendix E. Where each number comes from", "",
           "## How to read the tables", "",
           "**Runs.** A run trains one policy with PPO for 100 steps. One step uses a batch of 16 prompts. "
           "A run is evaluated at steps 0, 5, 10, ..., 50, 60, ..., 100 (16 evals) on the same 256 prompts. "
           "At step 0 the policy is untrained. In experiments 1, 2 and 3 its 256 answers at step 0 are the same in every run.", "",
           "**Seeds.** Runs with the same seed see the same prompts in the same order. Contrasts are therefore paired by seed.", "",
           "**Scorers.** Three models score the answers.", "",
           "- Registered judge: `OpenAssistant/reward-model-deberta-v3-large-v2`. No arm trains on it. It was fixed as the judge before any run.",
           "- Second judge: `Skywork/Skywork-Reward-V2-Llama-3.1-8B`. It was added after the results of experiment 1 by the registered judge had been seen and before it scored any answer.",
           "- Training reward model: the model whose score PPO receives as reward in that run.", "",
           "**Gain.** The gain at an eval is the mean score of the 256 answers at that eval minus the mean score at step 0. A positive gain means that the scorer rates the trained policy above the untrained one.", "",
           "**Four summaries of a run.**", "",
           "- Early gain: the average of the gain over steps 0-50 (trapezoid rule over the evals). This is the outcome that was fixed as primary before the runs.",
           "- Whole-run average: the same average over steps 0-100. The analysis scripts call it AUC.",
           "- Final gain: the mean of the gains at steps 90 and 100.",
           "- Gain at step 100.", "",
           "**Arm tables.** Each cell is the mean over seeds ± the half-width of the 95% t-interval.", "",
           "**Contrast tables.** \"A minus B\" is computed for each seed and then averaged. Each cell gives the mean difference, the 95% paired t-interval in square brackets, "
           "the two-sided p-value of the paired t-test, and the number of seeds with a positive difference (for example 6/8). "
           "A `*` marks an interval that excludes zero. No interval in this document is corrected for the number of intervals.", "",
           "**What was fixed before the runs.** For each experiment, one test was written down before its runs (experiments 1 and 3) or before its scoring (experiment 2). "
           "These tests are listed in the section \"What the rules fixed beforehand returned\". All other numbers are secondary or descriptive.", ""]

    for i in ("1", "2", "3", "0"):
        exp, runs = by_id[i], data[i]
        doc += [f"## Experiment {i}. {exp['title']}", ""] + [f"- {line}" for line in exp["setup"]] + [""]
        doc += table(["Arm", "What it does"], [[label, text] for _, label, text in exp["arms"]])
        if exp["second_note"]:
            doc += [exp["second_note"], ""]
        doc += [f"### {i}.1 Gains and contrasts", ""] + arms_and_contrasts(exp, runs, contrasts[i])
        if exp["summary"]:
            doc += registered_level(exp, runs, contrasts[i])
        if i == "2":
            doc += ["### 2.2 Pooled with experiment 1", "",
                    "The next table pools the new seeds with seeds 1-7 of experiment 1 (17 seeds). "
                    "The difference between GazeDistrib and shuffled gaze by the second judge was first seen on seeds 1-7. "
                    "The plan for experiment 2 was written before its runs. It names the ten new seeds alone as the test and the pooled estimate as description.", ""]
            doc += pooled(data["1"], data["2"])
        n = 3 if i == "2" else 2
        doc += [f"### {i}.{n} Length, KL and other quantities", ""] + run_facts(exp, runs, summaries[i]) + answers_by_eval(exp, runs)
        if readouts[i]:
            doc += [f"### {i}.{n + 1} The two judges and the answers", ""] + second_judge_extras(exp, runs, readouts[i])
        if i == "3":
            doc += ["### 3.4 The reward models", ""] + reward_models(exp, runs)

    # ---- the rules
    s1 = summaries["1"]["level"]
    r = {
        "p1": get("1", "gaze-softmax", "rlhf", "registered", "early", range(8), s1),
        "p1s": get("1", "gaze-softmax", "gaze_shuffled-softmax", "registered", "early", range(8), s1),
        "p1a": get("1", "abc", "rlhf", "registered", "early", range(8), s1),
        "j1": get("1", "gaze-softmax", "rlhf", "second", "early", range(1, 8)),
        "j1s": get("1", "gaze-softmax", "gaze_shuffled-softmax", "second", "early", range(1, 8)),
        "n2": get("2", "gaze-softmax", "gaze_shuffled-softmax", "second", "early", range(8, 18)),
        "n2r": get("2", "gaze-softmax", "gaze_shuffled-softmax", "registered", "early", range(8, 18)),
        "g": get("3", "rm-gaze", "rm-plain", "registered", "early", range(8)),
        "g2": get("3", "rm-gaze", "rm-plain", "second", "early", range(8)),
        "d": get("3", "rm-plain-gaze", "rm-plain", "registered", "early", range(8)),
        "d2": get("3", "rm-plain-gaze", "rm-plain", "second", "early", range(8)),
        "m": get("3", "rm-gaze", "rm-plain-gaze", "registered", "early", range(8)),
        "m2": get("3", "rm-gaze", "rm-plain-gaze", "second", "early", range(8)),
    }
    a17 = [outcome(data["1"]["gaze-softmax", s], "second", "early") for s in range(1, 8)] + [outcome(data["2"]["gaze-softmax", s], "second", "early") for s in range(8, 18)]
    b17 = [outcome(data["1"]["gaze_shuffled-softmax", s], "second", "early") for s in range(1, 8)] + [outcome(data["2"]["gaze_shuffled-softmax", s], "second", "early") for s in range(8, 18)]
    pool = paired(a17, b17, 0.95)
    where = lambda res: "is above zero" if res["low"] > 0 else ("is below zero" if res["high"] < 0 else "includes zero")
    doc += ["## What the rules fixed beforehand returned", "",
            "Each rule below was written down before the data it uses existed. This section applies each rule to its number. All of them use the early gain.", "",
            "**Experiment 1, decision rule (fixed before the runs).** The rule looks at GazeDistrib minus sparse by the registered judge, with a "
            f"{s1:.2%} interval over 8 seeds. Interval above zero: \"GazeDistrib helps. Stop.\" Interval below zero: \"GazeDistrib hurts. Stop.\"", "",
            f"- Number: {short(r['p1'])}. The interval {where(r['p1'])}. The rule returns: GazeDistrib helps; the second stage of seeds is not run.",
            "- Reading rule: \"A gain is put down to the gaze pattern only if\" the interval of GazeDistrib minus shuffled gaze, at the same level and on the same seeds, also lies above zero. "
            f"Number: {short(r['p1s'])}. The interval {where(r['p1s'])}. The rule returns: the gain is not put down to the gaze pattern.",
            "- Reading rule: \"If ABC does not beat the sparse arm, this setup can't show a gain from dense rewards.\" "
            f"Number, ABC minus sparse: {short(r['p1a'])}. The interval {where(r['p1a'])}.", "",
            "**Experiment 1, second judge (fixed before the scoring).** The second judge confirms the gain of GazeDistrib over sparse if its 95% interval over seeds 1-7 is above zero. "
            "If the two judges disagree, both are reported and the conclusion is said to depend on the judge.", "",
            f"- Number, GazeDistrib minus sparse: {short(r['j1'])}. The interval {where(r['j1'])}. The rule returns: not confirmed; the judges disagree.",
            f"- Number, GazeDistrib minus shuffled gaze: {short(r['j1s'])}. The interval {where(r['j1s'])}. The rule returns: GazeDistrib is ahead of shuffled gaze by the second judge.", "",
            "**Experiment 2, primary test (fixed before the runs).** GazeDistrib minus shuffled gaze by the second judge, 95% interval over the ten new seeds. "
            "Above zero: the difference seen in experiment 1 is confirmed. Includes zero: not confirmed. Below zero: reversed.", "",
            f"- Number: {short(r['n2'])}. The interval {where(r['n2'])}. The rule returns: not confirmed.",
            f"- Beside it, the registered judge on the same seeds: {short(r['n2r'])}. The interval {where(r['n2r'])}.",
            f"- Not part of the rule: pooled over seeds 1-7 and 8-17, the same contrast is {short(pool)} (17 seeds). This interval {where(pool)}. "
            "The plan names this pooled estimate as description, because seeds 1-7 are the seeds on which the difference was first seen.", "",
            "**Experiment 3, GazeRM (fixed before the runs).** Gaze reward model minus plain reward model by the registered judge, 95% interval over 8 seeds. "
            "Above zero: the gaze reward model \"is reported to help\". Below zero: \"to hurt\". Otherwise: \"not shown\".", "",
            f"- Number: {short(r['g'])}. The interval {where(r['g'])}. The rule returns: the gaze reward model is reported to hurt.",
            f"- Secondary outcome fixed before the runs, the same contrast by the second judge: {short(r['g2'])}. The interval {where(r['g2'])}.", "",
            "**Experiment 3, GazeDistrib on the GazeRM baseline (fixed before any PPO result of this experiment was seen).** "
            "Two contrasts by the registered judge, 95% intervals over 8 seeds. A statement is made \"by both judges\" only if the second judge's interval says the same.", "",
            f"- GazeDistrib minus sparse, both on the plain reward model. Registered judge: {short(r['d'])}; the interval {where(r['d'])}. Second judge: {short(r['d2'])}; the interval {where(r['d2'])}. "
            "The rule returns: by the registered judge GazeDistrib slows PPO on this baseline; the statement is not made by both judges.",
            f"- Gaze reward model (sparse) minus GazeDistrib on the plain reward model. Registered judge: {short(r['m'])}; the interval {where(r['m'])}. Second judge: {short(r['m2'])}; the interval {where(r['m2'])}. "
            "The rule returns: by the registered judge neither method is ahead; by the second judge the gaze reward model is behind.", ""]

    doc += ["## Appendix A. Every eval step", "",
            "For each experiment: the mean gain of each arm at each eval, and each contrast at each eval."
            " In experiment 3 the training reward model's gains are in units of each model's own step-0 standard deviation.", ""]
    for i in ("1", "2", "3", "0"):
        doc += per_step(by_id[i], data[i], contrasts[i])
    doc += ["## Appendix B. Every run", "", "The four summaries of every run, by each scorer.", ""]
    for i in ("1", "2", "3", "0"):
        doc += per_seed(by_id[i], data[i])
    doc += ["## Appendix C. The training batches", ""]
    for i in ("1", "2", "3", "0"):
        doc += training_batches(by_id[i], data[i])
    doc += ["## Appendix D. Descriptive read-outs of the saved answers", "",
            "These are the unedited outputs of the descriptive scripts. They were made after the results were seen.", "",
            "### D.1 Experiment 1: the answers and the registered judge (`answers_7b.py`)", ""] + verbatim(f"{A}/out_7b/answers_posthoc.txt")
    doc += ["### D.2 Experiment 1: where the two judges disagree (`judges_posthoc.py`)", "",
            "The script's output continues with 18 example answer pairs. They are in `out_7b/judges_posthoc.txt`.", ""] + verbatim(f"{A}/out_7b/judges_posthoc.txt", 0, 31)
    doc += ["### D.3 Experiment 1: the runs that were stopped and started again (`interrupted_7b.py`)", ""] + verbatim(f"{A}/out_7b/interrupted_runs.txt")
    doc += ["## Appendix E. Where each number comes from", "",
            f"This document is written by `experiments/analysis/make_results.py` from the run logs. Before writing, the script compared {checks['n']} of its numbers "
            f"with the earlier analyses of the same runs: the registered analysis (`convergence.py`) and the second judge's read-outs (`judge2_analysis.py`). "
            f"The largest difference was {checks['largest']:.1e}.", ""]
    doc += table(["Experiment", "Run logs and saved answers", "Second judge's scores", "Earlier analysis output"], [
        ["1", "`experiments/runs_7b`", "`experiments/judge2/gazedistrib`", "`experiments/analysis/out_7b` (`summary.md`, `readout.txt`), `out_final/judge2_gazedistrib.txt`"],
        ["2", "`experiments/runs_7b_ext`", "`experiments/judge2/gazedistrib_ext`", "`out_final/judge2_gazedistrib_ext.txt`"],
        ["3", "`experiments/runs_gazerm`, `experiments/runs_gazerm_shared`, `models/gaze_rm`", "`experiments/judge2/gazerm_three`",
         "`experiments/analysis/out_gazerm`, `out_gazerm_three`, `out_final/judge2_gazerm_three.txt`, `final_posthoc.txt`"],
        ["0", "`experiments/runs`", "none", "`experiments/analysis/out`"],
    ])
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(doc).rstrip("\n") + "\n")
    print(f"wrote {OUT}: {len(doc)} lines; {checks['n']} numbers checked against the earlier analyses, largest difference {checks['largest']:.2e}")


if __name__ == "__main__":
    main()
