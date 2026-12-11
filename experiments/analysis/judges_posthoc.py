"""
Post-hoc, descriptive: where the registered judge and the second judge disagree on the GazeDistrib
answers, and what the answers look like.

    python experiments/analysis/judges_posthoc.py experiments/runs_7b experiments/judge2/gazedistrib [examples]

Seeds 1-7. "Ends a sentence" is judge2_analysis.py's rule; an answer that doesn't was cut off at the
128-token limit in most cases. With "examples" it also prints random draws (fixed seed) of answer pairs
on which the judges take opposite sides.
"""
import json, os, sys, random
import numpy as np

runs_dir, scores_dir = sys.argv[1], sys.argv[2]
SEEDS = range(1, 8)
ARMS = {"sparse": "rlhf", "gaze": "gaze-softmax", "shuffled": "gaze_shuffled-softmax", "ABC": "abc", "published": "published"}

def rows(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def ends(t):
    t = t.rstrip()
    return bool(t) and t[-1] in ".!?\"')]"

data = {}
for arm, key in ARMS.items():
    for s in SEEDS:
        name = f"{key}_b0.8_s{s}"
        sm, sc = rows(os.path.join(runs_dir, name, "samples.jsonl")), rows(os.path.join(scores_dir, name + ".jsonl"))
        assert [r["step"] for r in sm] == [r["step"] for r in sc]
        data[arm, s] = {
            "steps": [r["step"] for r in sm],
            "text": [[x["response"] for x in r["samples"]] for r in sm],
            "q": [x["instruction"] for x in sm[0]["samples"]],
            "j1": np.array([[x["holdout"] for x in r["samples"]] for r in sm]),
            "rm": np.array([[x["reward"] for x in r["samples"]] for r in sm]),
            "j2": np.array([r["judge2"] for r in sc]),
        }
        d = data[arm, s]
        d["words"] = np.array([[len(t.split()) for t in r] for r in d["text"]])
        d["ends"] = np.array([[ends(t) for t in r] for r in d["text"]])

steps = data["sparse", 1]["steps"]
early = [i for i, st in enumerate(steps) if 5 <= st <= 50]
print("== step 0 (same answers in every run): words, share ending a sentence, judges by ending")
d = data["sparse", 1]
w0, e0 = d["words"][0], d["ends"][0]
print(f"   mean words {w0.mean():.1f}; ends a sentence {e0.mean():.0%}; "
      f"judge2 ended {d['j2'][0][e0].mean():+.2f} / cut {d['j2'][0][~e0].mean():+.2f}; "
      f"registered ended {d['j1'][0][e0].mean():+.2f} / cut {d['j1'][0][~e0].mean():+.2f}; "
      f"training RM ended {d['rm'][0][e0].mean():+.2f} / cut {d['rm'][0][~e0].mean():+.2f}")
print("   step 0, by words: n, ended share, judge2, registered")
for lo, hi in [(0, 20), (20, 45), (45, 80), (80, 10**6)]:
    k = (w0 >= lo) & (w0 < hi)
    if k.sum():
        print(f"   {lo:>3}-{hi if hi < 10**6 else '':<4} n {k.sum():>3}  ended {e0[k].mean():.0%}  judge2 {d['j2'][0][k].mean():+.2f}  registered {d['j1'][0][k].mean():+.2f}")

print("\n== steps 5-50, seeds 1-7 pooled: share ending a sentence, mean words; judges for ended / cut answers")
for arm in ARMS:
    W = np.concatenate([data[arm, s]["words"][early].ravel() for s in SEEDS])
    E = np.concatenate([data[arm, s]["ends"][early].ravel() for s in SEEDS])
    J2 = np.concatenate([data[arm, s]["j2"][early].ravel() for s in SEEDS])
    J1 = np.concatenate([data[arm, s]["j1"][early].ravel() for s in SEEDS])
    print(f"   {arm:<10} words {W.mean():5.1f}  ended {E.mean():.0%}   judge2 ended {J2[E].mean():+.2f} cut {J2[~E].mean():+.2f}   registered ended {J1[E].mean():+.2f} cut {J1[~E].mean():+.2f}")

print("\n== steps 5-50: judge2 by words x ending, all four working arms pooled (n)")
W = np.concatenate([data[a, s]["words"][early].ravel() for a in ["sparse", "gaze", "shuffled", "ABC"] for s in SEEDS])
E = np.concatenate([data[a, s]["ends"][early].ravel() for a in ["sparse", "gaze", "shuffled", "ABC"] for s in SEEDS])
J2 = np.concatenate([data[a, s]["j2"][early].ravel() for a in ["sparse", "gaze", "shuffled", "ABC"] for s in SEEDS])
J1 = np.concatenate([data[a, s]["j1"][early].ravel() for a in ["sparse", "gaze", "shuffled", "ABC"] for s in SEEDS])
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 80), (80, 10**6)]:
    k = (W >= lo) & (W < hi)
    a, b = k & E, k & ~E
    print(f"   {lo:>3}-{hi if hi < 10**6 else '':<4} ended: n {a.sum():>6} judge2 {J2[a].mean():+6.2f} registered {J1[a].mean():+5.2f}   cut: n {b.sum():>6} judge2 {J2[b].mean() if b.sum() else float('nan'):+6.2f} registered {J1[b].mean() if b.sum() else float('nan'):+5.2f}")

print("\n== same prompt, same seed, same eval (steps 5-50): which answer does each judge prefer, gaze or sparse?")
cells = {}
pairs = []
for s in SEEDS:
    g, r = data["gaze", s], data["sparse", s]
    for i in early:
        d2, d1 = g["j2"][i] - r["j2"][i], g["j1"][i] - r["j1"][i]
        for p in range(len(d2)):
            if g["text"][i][p] == r["text"][i][p]:
                key = "identical"
            else:
                key = ("J1 gaze" if d1[p] > 0 else "J1 sparse") + " / " + ("J2 gaze" if d2[p] > 0 else "J2 sparse")
            cells[key] = cells.get(key, 0) + 1
            pairs.append((key, s, i, p, d1[p], d2[p]))
n = sum(cells.values())
for k in sorted(cells):
    print(f"   {k:<26} {cells[k]:>6}  {cells[k] / n:.1%}")

def show(key, count, rng):
    pool = [x for x in pairs if x[0] == key]
    for (_, s, i, p, d1, d2) in rng.sample(pool, count):
        g, r = data["gaze", s], data["sparse", s]
        print(f"\n--- seed {s}, step {steps[i]}, prompt {p}: {g['q'][p]!r}")
        print(f"    SPARSE ({r['words'][i][p]} words; registered {r['j1'][i][p]:+.2f}, judge2 {r['j2'][i][p]:+.2f}, training RM {r['rm'][i][p]:+.2f}):\n      {r['text'][i][p]!r}")
        print(f"    GAZE   ({g['words'][i][p]} words; registered {g['j1'][i][p]:+.2f}, judge2 {g['j2'][i][p]:+.2f}, training RM {g['rm'][i][p]:+.2f}):\n      {g['text'][i][p]!r}")

rng = random.Random(20261208)
mode = sys.argv[3] if len(sys.argv) > 3 else "tables"
if mode == "examples":
    print("\n\n######## random draws: registered judge prefers GAZE, second judge prefers SPARSE")
    show("J1 gaze / J2 sparse", 12, rng)
    print("\n\n######## random draws: registered judge prefers SPARSE, second judge prefers GAZE")
    show("J1 sparse / J2 gaze", 6, rng)
