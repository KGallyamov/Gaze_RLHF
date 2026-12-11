"""Post-hoc look at the saved evaluation answers (runs that saved all 256 per eval).

    python experiments/analysis/answers_7b.py experiments/runs_7b
"""
import collections
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = sys.argv[1]
ARMS = ["rlhf", "gaze-softmax", "gaze_shuffled-softmax", "abc", "published"]
SHORT = {"rlhf": "sparse", "gaze-softmax": "gaze", "gaze_shuffled-softmax": "shuffled", "abc": "ABC", "published": "published"}
SEEDS = list(range(8))


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


data = {}  # (arm, seed) -> {step: [samples]}
for arm in ARMS:
    for seed in SEEDS:
        r = rows(os.path.join(RUNS, f"{arm}_b0.8_s{seed}", "samples.jsonl"))
        if len(r[0]["samples"]) == 256:
            data[arm, seed] = {x["step"]: x["samples"] for x in r}
print("runs with all 256 answers per eval:", {SHORT[a]: [s for s in SEEDS if (a, s) in data] for a in ARMS})
steps = sorted(next(iter(data.values())))


def words(s):
    return len(s["response"].split())


def ends_sentence(s):
    t = s["response"].rstrip()
    return bool(t) and t[-1] in ".!?\"')]"


# ---- step 0: the same 256 answers in every run
s0 = data["rlhf", 1][0]
for key in data:
    assert [x["response"] for x in data[key][0]] == [x["response"] for x in s0], key
w = np.array([words(x) for x in s0]); h = np.array([x["holdout"] for x in s0]); r = np.array([x["reward"] for x in s0])
e = np.array([ends_sentence(x) for x in s0])
print("\n== step 0 (untrained policy; identical answers in every run), 256 answers")
print("words: mean %.1f, median %.0f, min %d, max %d; ends with sentence punctuation: %.2f" % (w.mean(), np.median(w), w.min(), w.max(), e.mean()))
print("correlation with the number of words (Spearman): judge %+.2f (p %.1e), training RM %+.2f (p %.1e); judge vs training RM %+.2f" % (
    *stats.spearmanr(w, h), *stats.spearmanr(w, r), stats.spearmanr(h, r)[0]))
print("answers ending with sentence punctuation vs cut off: judge %.2f vs %.2f; training RM %.2f vs %.2f; words %.0f vs %.0f" % (
    h[e].mean(), h[~e].mean(), r[e].mean(), r[~e].mean(), w[e].mean(), w[~e].mean()))
edges = [0, 20, 40, 60, 80, 200]
print("by length at step 0:  words        n   judge  training RM")
for lo, hi in zip(edges, edges[1:]):
    m = (w >= lo) & (w < hi)
    print("                    %3d-%-3d  %6d  %6.2f  %6.2f" % (lo, hi - 1, m.sum(), h[m].mean() if m.any() else float("nan"), r[m].mean() if m.any() else float("nan")))

# ---- per arm and step: what the answers look like
print("\n== per arm, pooled over the seeds that saved all answers")
for step in [5, 10, 20, 30, 50, 100]:
    print("-- step %d" % step)
    print("%-10s %6s %7s %7s %9s %9s %9s %10s %12s  %s" % ("arm", "seeds", "words", "judge", "train RM", "rho(j,w)", "rho(r,w)", "ends sent.", "unique/256", "most common opening (4 words): share"))
    for arm in ARMS:
        seeds = [s for s in SEEDS if (arm, s) in data]
        allw, allh, allr, alle, uniq, opens, rj, rr = [], [], [], [], [], collections.Counter(), [], []
        for s in seeds:
            sm = data[arm, s][step]
            ww = np.array([words(x) for x in sm]); hh = np.array([x["holdout"] for x in sm]); rrw = np.array([x["reward"] for x in sm])
            allw += list(ww); allh += list(hh); allr += list(rrw); alle += [ends_sentence(x) for x in sm]
            uniq.append(len({x["response"].strip() for x in sm}))
            opens.update(" ".join(x["response"].split()[:4]).lower() for x in sm)
            if ww.std() > 0:
                rj.append(stats.spearmanr(ww, hh)[0]); rr.append(stats.spearmanr(ww, rrw)[0])
        top, n = opens.most_common(1)[0]
        print("%-10s %6d %7.1f %7.2f %9.2f %9.2f %9.2f %10.2f %12.0f  %r: %.2f" % (
            SHORT[arm], len(seeds), np.mean(allw), np.mean(allh), np.mean(allr), np.mean(rj), np.mean(rr), np.mean(alle), np.mean(uniq), top, n / len(allw)))

# ---- judge score at matched length: sparse vs the dense arms
print("\n== judge score by answer length, pooled over steps 5-50 and seeds 1-7 (same prompts in every run)")
bins = [0, 10, 20, 30, 45, 60, 80, 200]
print("%-10s" % "words" + "".join("%22s" % SHORT[a] for a in ARMS))
pooled = {}
for arm in ARMS:
    ws, hs, rs = [], [], []
    for s in range(1, 8):
        for step in steps:
            if 5 <= step <= 50:
                sm = data[arm, s][step]
                ws += [words(x) for x in sm]; hs += [x["holdout"] for x in sm]; rs += [x["reward"] for x in sm]
    pooled[arm] = (np.array(ws), np.array(hs), np.array(rs))
for lo, hi in zip(bins, bins[1:]):
    cells = []
    for arm in ARMS:
        ws, hs, rs = pooled[arm]
        m = (ws >= lo) & (ws < hi)
        cells.append("%22s" % ("%.2f (n=%d, %2.0f%%)" % (hs[m].mean(), m.sum(), 100 * m.mean()) if m.sum() >= 20 else "- (n=%d)" % m.sum()))
    print("%3d-%-6d" % (lo, hi - 1) + "".join(cells))
print("same table for the training RM's score")
for lo, hi in zip(bins, bins[1:]):
    cells = []
    for arm in ARMS:
        ws, hs, rs = pooled[arm]
        m = (ws >= lo) & (ws < hi)
        cells.append("%22s" % ("%.2f" % rs[m].mean() if m.sum() >= 20 else "-"))
    print("%3d-%-6d" % (lo, hi - 1) + "".join(cells))

# ---- early gain recomputed per prompt, seeds 1-7: paired by prompt as well as by seed
print("\n== the primary outcome on seeds 1-7 only (the seeds with all answers), from the saved answers")
def early_from_samples(arm, seed, key="holdout"):
    vals = np.array([[x[key] for x in data[arm, seed][step]] for step in steps])  # evals x prompts
    gain = vals - vals[0]
    pts = [(s, g) for s, g in zip(steps, gain) if s <= 50]
    return sum((s2 - s1) * (g1 + g2) / 2 for (s1, g1), (s2, g2) in zip(pts, pts[1:])) / 50  # per prompt
for a, b in [("gaze-softmax", "rlhf"), ("gaze-softmax", "gaze_shuffled-softmax"), ("abc", "rlhf"), ("gaze_shuffled-softmax", "rlhf")]:
    per_seed = np.array([(early_from_samples(a, s) - early_from_samples(b, s)).mean() for s in range(1, 8)])
    per_prompt = np.mean([early_from_samples(a, s) - early_from_samples(b, s) for s in range(1, 8)], axis=0)  # mean over seeds, per prompt
    t = stats.ttest_1samp(per_seed, 0)
    print("%-20s mean over 7 seeds %+.3f (per seed: %s); prompts where A is ahead on average over seeds: %d of 256" % (
        SHORT[a] + " - " + SHORT[b], per_seed.mean(), " ".join("%+.2f" % x for x in per_seed), (per_prompt > 0).sum()))

# ---- length-adjusted contrast: within each seed and eval, regress judge score on words (log) and arm
print("\n== judge score, gaze/shuffled/ABC against sparse, with and without the answer's length in the model")
print("   per seed: OLS over all answers at steps 5-50 of judge score on [arm indicator] and on [arm indicator, log(words+1), ends-with-sentence]")
for a in ["gaze-softmax", "gaze_shuffled-softmax", "abc", "published"]:
    raw, adj = [], []
    for s in range(1, 8):
        X, y = [], []
        for arm, flag in [(a, 1.0), ("rlhf", 0.0)]:
            for step in steps:
                if 5 <= step <= 50:
                    for x in data[arm, s][step]:
                        X.append([1.0, flag, np.log(words(x) + 1), float(ends_sentence(x))]); y.append(x["holdout"])
        X, y = np.array(X), np.array(y)
        raw.append(np.linalg.lstsq(X[:, :2], y, rcond=None)[0][1])
        adj.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
    raw, adj = np.array(raw), np.array(adj)
    print("   %-9s - sparse: unadjusted %+.3f (sd over seeds %.3f); adjusted for length and ending %+.3f (sd %.3f; per seed %s)" % (
        SHORT[a], raw.mean(), raw.std(ddof=1), adj.mean(), adj.std(ddof=1), " ".join("%+.2f" % v for v in adj)))
a = "gaze-softmax"
raw, adj = [], []
for s in range(1, 8):
    X, y = [], []
    for arm, flag in [(a, 1.0), ("gaze_shuffled-softmax", 0.0)]:
        for step in steps:
            if 5 <= step <= 50:
                for x in data[arm, s][step]:
                    X.append([1.0, flag, np.log(words(x) + 1), float(ends_sentence(x))]); y.append(x["holdout"])
    X, y = np.array(X), np.array(y)
    raw.append(np.linalg.lstsq(X[:, :2], y, rcond=None)[0][1]); adj.append(np.linalg.lstsq(X, y, rcond=None)[0][1])
print("   gaze      - shuffled: unadjusted %+.3f; adjusted %+.3f (per seed %s)" % (np.mean(raw), np.mean(adj), " ".join("%+.2f" % v for v in adj)))
