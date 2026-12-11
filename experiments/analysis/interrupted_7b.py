"""The four runs that were stopped for the logging change, against their reruns (same seed and settings).

    python experiments/analysis/interrupted_7b.py experiments/runs_7b_before_restart experiments/runs_7b
"""
import json, os, sys
old_dir, new_dir = sys.argv[1], sys.argv[2]
def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []
for name in ["published_b0.8_s0", "rlhf_b0.8_s1", "gaze-softmax_b0.8_s1", "gaze_shuffled-softmax_b0.8_s1"]:
    oe, ne = rows(os.path.join(old_dir, name, "eval.jsonl")), rows(os.path.join(new_dir, name, "eval.jsonl"))
    om, nm = rows(os.path.join(old_dir, name, "metrics.jsonl")), rows(os.path.join(new_dir, name, "metrics.jsonl"))
    oc, nc = json.load(open(os.path.join(old_dir, name, "config.json"))), json.load(open(os.path.join(new_dir, name, "config.json")))
    print("%s: stopped after %d PPO steps and %d evals; config differs in %s" % (name, len(om), len(oe), sorted(k for k in nc if oc.get(k) != nc[k])))
    same = 0
    for a, b in zip(om, nm):
        if a["env/reward_mean"] == b["env/reward_mean"]: same += 1
        else: break
    print("   training-batch reward identical for the first %d steps; first differing step: %s" % (
        same, "none" if same == len(om) else "step %d (%.4f stopped run, %.4f rerun)" % (om[same]["step"], om[same]["env/reward_mean"], nm[same]["env/reward_mean"])))
    print("   eval step: hold-out gain stopped run / rerun | training RM gain stopped / rerun | tokens stopped / rerun")
    for a, b in zip(oe, ne):
        print("   %4d: %+.3f / %+.3f | %+.3f / %+.3f | %.0f / %.0f" % (
            a["step"], a["eval/holdout_mean"] - oe[0]["eval/holdout_mean"], b["eval/holdout_mean"] - ne[0]["eval/holdout_mean"],
            a["eval/reward_mean"] - oe[0]["eval/reward_mean"], b["eval/reward_mean"] - ne[0]["eval/reward_mean"],
            a["eval/response_tokens_mean"], b["eval/response_tokens_mean"]))
