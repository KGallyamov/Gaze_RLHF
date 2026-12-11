"""
Checks convergence.py against runs whose curves are known in closed form, with every expected number
worked out independently (by hand or with scipy's own tests). Run from the repo root:

    python experiments/analysis/test_convergence.py        (or: pytest experiments/analysis)
"""

import contextlib
import csv
import io
import json
import os
import sys
import tempfile

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convergence as cv  # noqa: E402

STEP0 = 0.5  # raw hold-out score of the untrained policy in the synthetic runs
DENSE = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
CONFIG = {
    "method": "rlhf", "gaze_scheme": "softmax", "beta": 0.8, "seed": 0, "max_steps": 100,
    "policy_model": "policy", "reward_model": "rm", "holdout_model": "judge", "n_eval_prompts": 256,
    "eval_every": 10, "eval_dense_every": 5, "eval_dense_until": 50, "l_rate": 1.41e-5,
}
METHODS = {
    "rlhf": {"method": "rlhf"},
    "gaze-softmax": {"method": "gaze"},
    "gaze_shuffled-softmax": {"method": "gaze_shuffled"},
    "published": {"method": "published"},
    # the GazeRM experiment's arms, each seed with its own reward models, and GazeDistrib on its baseline
    "rm-plain": {"method": "rlhf", "reward_arm": "plain", "reward_normalise": "step0"},
    "rm-gaze": {"method": "rlhf", "reward_arm": "gaze", "reward_normalise": "step0"},
    "rm-plain-gaze": {"method": "gaze", "reward_arm": "plain-gaze", "reward_normalise": "step0"},
}


def ramp(plateau_step):
    """Gain that rises linearly to 1 at `plateau_step` and stays there."""
    return lambda step: min(step, plateau_step) / plateau_step


def slow_scale(seed):
    return 1 + 0.1 * seed


def fast_scale(seed):
    return 1 + 0.1 * seed + 0.05 * (-1) ** seed


def write_run(root, arm, seed, gain, scale=1.0, step0=STEP0, **overrides):
    config = {**CONFIG, **METHODS[arm], "seed": seed, "run_name": f"{arm}_b0.8_s{seed}", **overrides}
    run_dir = os.path.join(root, config["run_name"])
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f)
    with open(os.path.join(run_dir, "eval.jsonl"), "w") as f:
        for step in cv.expected_eval_steps({**cv.ADDED_LATER, **config}):
            value = step0 + (scale * gain(step) if step else 0.0)
            row = {
                "step": step, "eval/holdout_mean": value, "eval/reward_mean": 2 * value,
                "eval/response_tokens_mean": 100.0, "eval/eos_fraction": 0.5,
            }
            if config.get("reward_arm"):
                row["eval/reward_std"] = 2.0  # standardised rewards log the reward model's spread
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(run_dir, "metrics.jsonl"), "w") as f:
        for step in range(1, config["max_steps"] + 1):
            row = {
                "step": step, "env/holdout_mean": step0 + scale * gain(step - 1),
                "env/response_tokens_mean": 100.0, "objective/kl": 1.0,
                "tokens/queries_len_mean": 30.0 + (seed * 7 + step) % 11,  # same batches for a seed
            }
            f.write(json.dumps(row) + "\n")
    return run_dir


def write_sweep(root, seeds=range(8)):
    for seed in seeds:
        write_run(root, "rlhf", seed, ramp(50), slow_scale(seed))
        write_run(root, "gaze-softmax", seed, ramp(25), fast_scale(seed))


def run(root, *flags):
    out_dir = os.path.join(root, "_out")
    args = cv.build_parser().parse_args(["--runs_dir", root, "--out_dir", out_dir, *flags])
    with contextlib.redirect_stdout(io.StringIO()):
        return cv.main(args), out_dir


def refused(root, *flags):
    try:
        run(root, *flags)
    except SystemExit as error:
        return str(error)
    raise AssertionError("the runs were summarised although they should have been refused")


def close(a, b, tolerance=1e-9):
    return abs(a - b) <= tolerance


def test_time_average_known_values():
    slow = [ramp(50)(step) for step in DENSE]
    fast = [ramp(25)(step) for step in DENSE]
    # areas by hand: a triangle up to the plateau, then a rectangle
    assert close(cv.time_average(DENSE, slow, 50), 0.5)
    assert close(cv.time_average(DENSE, slow, 100), (25 + 50) / 100)
    assert close(cv.time_average(DENSE, fast, 50), (12.5 + 25) / 50)
    assert close(cv.time_average(DENSE, fast, 100), (12.5 + 75) / 100)


def test_time_average_does_not_depend_on_eval_density():
    sparse = list(range(0, 101, 10))
    curve = lambda step: ramp(50)(step) ** 1 + 0.3 * ramp(20)(step)  # linear between multiples of 10
    dense_value = cv.time_average(DENSE, [curve(s) for s in DENSE], 100)
    sparse_value = cv.time_average(sparse, [curve(s) for s in sparse], 100)
    assert close(dense_value, sparse_value)
    # a plain mean over evals, as the script used before, moves with the eval schedule
    plain_dense = np.mean([curve(s) for s in DENSE[1:]])
    plain_sparse = np.mean([curve(s) for s in sparse[1:]])
    assert abs(plain_dense - plain_sparse) > 0.05


def test_time_average_needs_an_eval_at_the_window_end():
    try:
        cv.time_average(DENSE, [0.0] * len(DENSE), 55)
    except ValueError:
        return
    raise AssertionError("step 55 has no eval, so the window can't end there")


def test_eval_schedule_matches_the_training_script():
    scripts = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts")
    with open(os.path.join(scripts, "rlhf_gaze.py"), encoding="utf-8") as f:
        source = f.read()
    start = source.index("def is_eval_step")
    namespace = {}
    exec(source[start : source.index("\n\n\n", start)], namespace)  # the function alone: no torch import
    for max_steps, every, dense_every, dense_until in [(100, 10, 5, 50), (100, 10, 0, 0), (4, 2, 1, 2), (7, 3, 2, 5)]:
        config = {"max_steps": max_steps, "eval_every": every, "eval_dense_every": dense_every, "eval_dense_until": dense_until}
        from_script = [0] + [
            step for step in range(1, max_steps + 1)
            if namespace["is_eval_step"](step, max_steps, every, dense_every, dense_until)
        ]
        assert cv.expected_eval_steps(config) == from_script
    assert cv.expected_eval_steps({**CONFIG}) == DENSE


def test_summary_matches_independent_computation():
    for flags, level in [((), 0.95), (("--two_stage",), 1 - 0.0294)]:
        with tempfile.TemporaryDirectory() as root:
            write_sweep(root)
            summary, _ = run(root, *flags)
        seeds = np.arange(8)
        slow, fast = slow_scale(seeds), np.array([fast_scale(s) for s in seeds])
        expected = {
            "rlhf": {"early": 0.5 * slow, "auc": 0.75 * slow, "final": slow},
            "gaze-softmax": {"early": 0.75 * fast, "auc": 0.875 * fast, "final": fast},
        }
        for arm, metrics in expected.items():
            assert summary["arms"][arm]["seeds"] == list(range(8))
            for key, values in metrics.items():
                low, high = stats.t.interval(level, len(values) - 1, loc=values.mean(), scale=stats.sem(values))
                got = summary["arms"][arm][key]
                assert close(got["mean"], values.mean()), (arm, key)
                assert close(got["half_width"], (high - low) / 2), (arm, key)
            # the training RM's score is twice the hold-out score in the synthetic runs
            assert close(summary["arms"][arm]["rm_auc"]["mean"], 2 * metrics["auc"].mean())
        contrast = summary["contrasts"][0]
        assert (contrast["a"], contrast["b"]) == ("gaze-softmax", "rlhf")
        for key in ["early", "auc", "final"]:
            a, b = expected["gaze-softmax"][key], expected["rlhf"][key]
            test = stats.ttest_rel(a, b)
            interval = test.confidence_interval(level)
            got = contrast[key]
            assert got["n_pairs"] == 8 and got["seeds"] == list(range(8))
            assert close(got["diff"], (a - b).mean()), key
            assert close(got["low"], interval.low) and close(got["high"], interval.high), key
            assert close(got["p"], test.pvalue), key
        assert close(summary["primary"]["diff"], contrast["early"]["diff"])
        assert close(summary["initial_heldout"], STEP0)


def test_pairs_follow_the_seed_not_the_folder_order():
    # with 16 seeds the folders sort as s0, s1, s10, s11, ...: pairing by position would be wrong
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root, range(16))
        write_run(root, "published", 3, ramp(50), 2.0)  # an arm with one seed must not break anything
        summary, _ = run(root, "--two_stage")
    seeds = np.arange(16)
    a = 0.75 * np.array([fast_scale(s) for s in seeds])
    b = 0.5 * slow_scale(seeds)
    test = stats.ttest_rel(a, b)
    got = summary["primary"]
    assert got["seeds"] == list(range(16)) and got["n_pairs"] == 16
    assert close(got["diff"], (a - b).mean()) and close(got["p"], test.pvalue)
    assert close(got["low"], test.confidence_interval(1 - 0.0294).low)
    assert [row["seed"] for row in summary["per_run"]["rlhf"]] == list(range(16))
    assert "second look" in got["decision"]
    assert all((c["a"], c["b"]) != ("published", "rlhf") for c in summary["contrasts"])  # one pair only


def test_contrast_uses_the_seeds_both_arms_have():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        os.rename(os.path.join(root, "rlhf_b0.8_s5"), os.path.join(root, "_elsewhere"))
        os.remove(os.path.join(root, "_elsewhere", "config.json"))
        summary, _ = run(root)
    assert summary["primary"]["seeds"] == [0, 1, 2, 3, 4, 6, 7]
    assert any("different seeds" in warning for warning in summary["warnings"])


def test_tables_and_figure_show_the_same_numbers():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        summary, out_dir = run(root)
        with open(os.path.join(out_dir, "curves.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(out_dir, "curves_per_seed.csv"), encoding="utf-8") as f:
            seed_rows = list(csv.DictReader(f))
        runs, _, _ = cv.load_runs(root)
        by_arm, _ = cv.analyse(runs, cv.build_parser().parse_args(["--runs_dir", root]))
        figure = cv.plot_heldout(by_arm, runs[0]["eval_steps"], 0.95, 50)
        lines = {line.get_label().split(" (n=")[0]: line for line in figure.axes[0].get_lines()}
        for name in ["heldout_validation.png", "heldout_vs_baseline.png", "contrasts.png", "summary.md"]:
            assert os.path.getsize(os.path.join(out_dir, name)) > 0
    seeds = np.arange(8)
    for arm, label, plateau, scales in [
        ("rlhf", "Sparse (baseline)", 50, slow_scale(seeds)),
        ("gaze-softmax", "GazeDistrib, softmax", 25, np.array([fast_scale(s) for s in seeds])),
    ]:
        arm_rows = [row for row in rows if row["arm"] == arm]
        assert [int(row["step"]) for row in arm_rows] == DENSE
        for i, row in enumerate(arm_rows):
            values = scales * ramp(plateau)(DENSE[i])
            half = stats.t.ppf(0.975, 7) * values.std(ddof=1) / np.sqrt(8)
            assert close(float(row["mean"]), values.mean()) and int(row["n_seeds"]) == 8
            assert close(float(row["ci_low"]), values.mean() - half)
            assert close(float(row["ci_high"]), values.mean() + half)
        # the plotted line is the table, point for point
        assert list(lines[label].get_xdata()) == DENSE
        assert np.allclose(lines[label].get_ydata(), [float(row["mean"]) for row in arm_rows], atol=1e-12)
        # and the per-seed table holds every run's own curve
        mine = [row for row in seed_rows if row["arm"] == arm and row["seed"] == "3"]
        assert [int(row["step"]) for row in mine] == DENSE
        assert np.allclose(
            [float(row["validation_score"]) for row in mine], [scales[3] * ramp(plateau)(s) for s in DENSE]
        )
        assert all(os.path.basename(row["run_dir"]) == f"{arm}_b0.8_s3" for row in mine)
    assert len(seed_rows) == 2 * 8 * len(DENSE)


def test_steps_to_a_fraction_of_the_baseline():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        summary, _ = run(root)
    final = slow_scale(np.arange(8)).mean()  # 1.35, the baseline's mean final gain
    assert close(summary["baseline_final_validation"], final)
    threshold = 0.8 * final  # 1.08
    by_hand = []
    for seed in range(8):
        reached = [step for step in DENSE[1:-1] if slow_scale(seed) * ramp(50)(step) >= threshold]
        by_hand.append(reached[0] if reached else np.inf)
    # seeds 0 (plateau 1.0) never gets to 1.08; seed 7 (plateau 1.7) is there from step 35
    assert by_hand[0] == np.inf and by_hand[7] == 35
    got = summary["arms"]["rlhf"]["steps_to_80"]
    assert got["n_reached"] == sum(np.isfinite(by_hand)) == 7
    assert close(got["median"], np.median(by_hand))
    for row, expected in zip(summary["per_run"]["rlhf"], by_hand):
        assert (np.isnan(row["steps_to_80"]) and expected == np.inf) or row["steps_to_80"] == expected


def test_refuses_two_runs_of_one_arm_and_seed():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        write_run(root, "rlhf", 3, ramp(50), run_name="rlhf_again")
        assert "two runs of arm rlhf seed 3" in refused(root)
        assert "two runs of arm rlhf seed 3" in refused(root, "--force")


def test_refuses_runs_from_another_experiment():
    for key, value in [("policy_model", "another-policy"), ("reward_model", "another-rm"), ("max_steps", 200),
                       ("eval_dense_every", 0), ("l_rate", 1e-5), ("n_eval_prompts", 128)]:
        with tempfile.TemporaryDirectory() as root:
            write_sweep(root)
            write_run(root, "gaze_shuffled-softmax", 0, ramp(50), **{key: value})
            assert f"runs differ in `{key}`" in refused(root), key
            if key in cv.SCHEDULE_KEYS:  # different evals: no way to average, forced or not
                assert f"runs differ in `{key}`" in refused(root, "--force"), key
            else:
                summary, _ = run(root, "--force")
                assert any(f"runs differ in `{key}`" in warning for warning in summary["warnings"]), key


def test_refuses_a_run_restarted_into_its_folder():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        path = os.path.join(root, "rlhf_b0.8_s2", "eval.jsonl")
        with open(path) as f:
            rows = f.read()
        with open(path, "w") as f:
            f.write(rows + rows)  # a second attempt appended to the first
        assert "rlhf_b0.8_s2" in refused(root)


def test_refuses_runs_with_different_starting_scores():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        write_run(root, "gaze_shuffled-softmax", 0, ramp(50), step0=STEP0 + 0.01)
        assert "step-0 hold-out score differs" in refused(root)


def test_leaves_out_unfinished_runs_and_says_so():
    with tempfile.TemporaryDirectory() as root:
        write_sweep(root)
        unfinished = write_run(root, "gaze_shuffled-softmax", 0, ramp(50))
        for name, keep in [("eval.jsonl", 6), ("metrics.jsonl", 27)]:
            with open(os.path.join(unfinished, name)) as f:
                rows = f.readlines()
            with open(os.path.join(unfinished, name), "w") as f:
                f.writelines(rows[:keep])
        summary, out_dir = run(root)
        with open(os.path.join(out_dir, "summary.md"), encoding="utf-8") as f:
            text = f.read()
    assert summary["unfinished"] == [unfinished]
    assert "gaze_shuffled-softmax" not in summary["arms"]
    assert "Left out, unfinished: gaze_shuffled-softmax_b0.8_s0" in text


def test_gazedistrib_on_the_gazerm_baseline():
    """rm-plain-gaze trains on its seed's plain reward model and is paired with both GazeRM arms."""
    def write_three(root, gazedistrib_rm="plain"):
        for seed in range(8):
            write_run(root, "rm-plain", seed, ramp(50), slow_scale(seed), reward_model=f"models/gaze_rm/plain_s{seed}")
            write_run(root, "rm-gaze", seed, ramp(40), slow_scale(seed), reward_model=f"models/gaze_rm/gaze_s{seed}")
            write_run(root, "rm-plain-gaze", seed, ramp(25), fast_scale(seed),
                      reward_model=f"models/gaze_rm/{gazedistrib_rm}_s{seed}")

    with tempfile.TemporaryDirectory() as root:
        write_three(root)
        summary, out_dir = run(root, "--primary", "rm-plain-gaze", "rm-plain", "--baseline_arm", "rm-plain")
        with open(os.path.join(out_dir, "summary.md"), encoding="utf-8") as f:
            text = f.read()
    seeds = np.arange(8)
    slow, fast = slow_scale(seeds), np.array([fast_scale(s) for s in seeds])
    early = {"rm-plain": 0.5 * slow, "rm-gaze": 0.6 * slow, "rm-plain-gaze": 0.75 * fast}
    contrasts = {(c["a"], c["b"]): c for c in summary["contrasts"]}
    assert set(contrasts) == {("rm-gaze", "rm-plain"), ("rm-plain-gaze", "rm-plain"), ("rm-gaze", "rm-plain-gaze")}
    for (a, b), contrast in contrasts.items():
        test = stats.ttest_rel(early[a], early[b])
        got = contrast["early"]
        assert got["n_pairs"] == 8 and close(got["diff"], (early[a] - early[b]).mean()), (a, b)
        assert close(got["low"], test.confidence_interval(0.95).low) and close(got["p"], test.pvalue), (a, b)
    assert (summary["primary"]["a"], summary["primary"]["b"]) == ("rm-plain-gaze", "rm-plain")
    assert close(summary["primary"]["diff"], (early["rm-plain-gaze"] - early["rm-plain"]).mean())
    assert summary["warnings"] == [] and summary["own_reward_models"]
    assert "GazeDistrib on the plain reward model − Plain reward model" in text
    # the gain on the training reward model is in units of that model's step-0 spread (2.0 in these runs)
    assert close(summary["arms"]["rm-plain-gaze"]["rm_early"]["mean"], 2 * early["rm-plain-gaze"].mean() / 2.0)

    with tempfile.TemporaryDirectory() as root:
        write_three(root, gazedistrib_rm="gaze")
        assert "arm rm-plain-gaze seed 0 needs `plain_s0`" in refused(root)


def test_two_stage_rule():
    def decision(diff, low, high, n):
        return cv.two_stage_decision({"diff": diff, "low": low, "high": high, "n_pairs": n}, 8, 16)

    assert "SUPPORTED" in decision(0.2, 0.05, 0.35, 8) and "not needed" in decision(0.2, 0.05, 0.35, 8)
    assert "BEHIND" in decision(-0.2, -0.35, -0.05, 8)
    assert "FUTILITY" in decision(-0.01, -0.2, 0.18, 8) and "FUTILITY" in decision(0.0, -0.2, 0.2, 8)
    assert "seeds 8-15" in decision(0.05, -0.1, 0.2, 8)
    assert decision(0.2, 0.05, 0.35, 16).startswith("second look (final): SUPPORTED")
    assert "NOT SUPPORTED" in decision(0.05, -0.1, 0.2, 16)
    assert "NOT SUPPORTED" in decision(-0.2, -0.35, -0.05, 16)
    assert "no decision" in decision(0.2, 0.05, 0.35, 12)


def test_two_stage_false_positive_rate():
    """Under no true difference, how often does the rule end in "supported" (or "behind")?"""
    rng = np.random.default_rng(0)
    n_sim, alpha = 400_000, 0.0294
    first, second = rng.standard_normal((n_sim, 8)), rng.standard_normal((n_sim, 8))
    both = np.concatenate([first, second], axis=1)
    t1 = first.mean(1) / (first.std(1, ddof=1) / np.sqrt(8))
    t2 = both.mean(1) / (both.std(1, ddof=1) / np.sqrt(16))
    c1, c2 = stats.t.ppf(1 - alpha / 2, 7), stats.t.ppf(1 - alpha / 2, 15)
    goes_on = (t1 > 0) & (t1 <= c1)  # positive but inconclusive: the only case with a second stage
    supported = (t1 > c1) | (goes_on & (t2 > c2))
    behind = (t1 < -c1) | (goes_on & (t2 < -c2))
    print(
        f"  no true effect: 'supported' in {supported.mean():.4f} of experiments, 'behind' in "
        f"{behind.mean():.4f}; second stage run in {goes_on.mean():.3f}"
    )
    assert supported.mean() < 0.027 and supported.mean() + behind.mean() < 0.05
    assert abs(cv.POCOCK_TWO_LOOKS - (1 - alpha)) < 1e-12


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
