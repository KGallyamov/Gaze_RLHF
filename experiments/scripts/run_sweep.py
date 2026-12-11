"""
Run every arm of the GazeDistrib comparison for several seeds.

Runs are ordered seed by seed (all arms for seed 0, then seed 1, ...) so that stopping early still
leaves balanced arms. Finished runs are skipped and unfinished ones restarted, so the sweep can
simply be launched again after an interruption. Extra arguments are passed to rlhf_gaze.py.

By default the runs go one at a time. With --gpus, one run per listed GPU goes at once, each GPU
taking the next run in the same order when it is free ("all" uses every GPU nvidia-smi lists).
--per_gpu 2 runs two at once on every GPU, when its memory and speed allow.

Example:
    python experiments/scripts/run_sweep.py --seeds 0 1 2 -- --max_steps 100 \
        --gaze_model_path models/gaze_predictor/model.pth
"""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

ARMS = {
    "rlhf": ["--method", "rlhf"],
    "gaze-softmax": ["--method", "gaze", "--gaze_scheme", "softmax"],
    "gaze_shuffled-softmax": ["--method", "gaze_shuffled", "--gaze_scheme", "softmax"],
    "uniform": ["--method", "uniform"],
    "gaze-proportional": ["--method", "gaze", "--gaze_scheme", "proportional"],
    # needs a "raft" reward model with the policy's tokenizer, so it isn't in the default sweep
    "abc": ["--method", "abc"],
    # the paper's earlier public gaze code, replicated; needs the Mistral tokenizer, so not in the default sweep
    "published": ["--method", "published"],
    # the GazeRM experiment: the sparse reward, from a reward model trained with or without gaze
    # features. Every seed has its own matched pair, <rm_dir>/plain_s<seed> and <rm_dir>/gaze_s<seed>
    # (experiments/scripts/train_gaze_rm.py)
    "rm-plain": ["--method", "rlhf", "--reward_format", "gazerm", "--reward_normalise", "step0",
                 "--reward_arm", "plain", "--reward_model", "{rm_dir}/plain_s{seed}"],
    "rm-gaze": ["--method", "rlhf", "--reward_format", "gazerm", "--reward_normalise", "step0",
                "--reward_arm", "gaze", "--reward_model", "{rm_dir}/gaze_s{seed}"],
    # GazeDistrib on the GazeRM experiment's baseline: the seed's plain reward model and its standardised
    # score as in rm-plain, placed by predicted gaze instead of on the last token
    "rm-plain-gaze": ["--method", "gaze", "--gaze_scheme", "softmax", "--reward_format", "gazerm",
                      "--reward_normalise", "step0", "--reward_arm", "plain-gaze",
                      "--reward_model", "{rm_dir}/plain_s{seed}"],
}
DEFAULT_ARMS = [arm for arm in ARMS if arm not in ("abc", "published") and not arm.startswith("rm-")]


def is_complete(run_dir, needs_model=False):
    config_path = os.path.join(run_dir, "config.json")
    eval_path = os.path.join(run_dir, "eval.jsonl")
    if not (os.path.exists(config_path) and os.path.exists(eval_path)):
        return False
    with open(config_path) as f:
        max_steps = json.load(f)["max_steps"]
    with open(eval_path) as f:
        lines = [line for line in f if line.strip()]
    if not lines or json.loads(lines[-1])["step"] < max_steps:
        return False
    return not needs_model or os.path.exists(os.path.join(run_dir, "model", "adapter_config.json"))


def visible_gpus():
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return [g for g in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()]
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arms", type=str, nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--output_dir", type=str, default="experiments/runs")
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--rm_dir", type=str, default="models/gaze_rm",
                        help="where the rm-plain / rm-gaze arms find their reward models")
    parser.add_argument("--gpus", type=str, nargs="+", default=None,
                        help='GPU ids to run on at once, one run per GPU, or "all"')
    parser.add_argument("--per_gpu", type=int, default=1, help="runs at once on each GPU")
    parser.add_argument("--stagger", type=float, default=30.0,
                        help="seconds between the first runs on each GPU, so the models don't all load at once")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]
    unknown = [arm for arm in args.arms if arm not in ARMS]
    if unknown:
        parser.error(f"unknown arms {unknown}; choose from {list(ARMS)}")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlhf_gaze.py")
    needs_model = "--save_model" in extra
    os.makedirs(args.output_dir, exist_ok=True)

    def run_one(seed, arm, gpu=None):
        run_name = f"{arm}_b{args.beta}_s{seed}"
        run_dir = os.path.join(args.output_dir, run_name)
        where = "" if gpu is None else f" (GPU {gpu})"
        if is_complete(run_dir, needs_model):
            print(f"[skip] {run_name} is complete", flush=True)
            return "skipped"
        if os.path.exists(run_dir):
            print(f"[restart] removing unfinished {run_dir}", flush=True)
            shutil.rmtree(run_dir)
        os.makedirs(run_dir)
        command = [
            sys.executable, script, *[a.format(rm_dir=args.rm_dir, seed=seed) for a in ARMS[arm]],
            "--seed", str(seed), "--beta", str(args.beta),
            "--output_dir", args.output_dir, "--run_name", run_name, *extra,
        ]
        env = None if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        print(f"[run{where} {time.strftime('%H:%M:%S')}] {run_name}: {' '.join(command)}", flush=True)
        with open(os.path.join(run_dir, "stdout.log"), "w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        ok = result.returncode == 0 and is_complete(run_dir, needs_model)
        status = "done" if ok else f"FAILED ({result.returncode})"
        print(f"[{status}{where} {time.strftime('%H:%M:%S')}] {run_name}", flush=True)
        return "done" if ok else "failed"

    order = [(seed, arm) for seed in args.seeds for arm in args.arms]
    results = {}
    if args.gpus is None:
        for seed, arm in order:
            results[(seed, arm)] = run_one(seed, arm)
    else:
        gpus = visible_gpus() if args.gpus == ["all"] else args.gpus
        print(f"{len(order)} runs on GPUs {gpus}, {args.per_gpu} at once on each", flush=True)
        # every GPU gets its first run before any GPU gets a second one
        gpus = gpus * args.per_gpu
        tasks = queue.Queue()
        for task in order:
            tasks.put(task)

        def worker(index, gpu):
            time.sleep(index * args.stagger)
            while True:
                try:
                    seed, arm = tasks.get_nowait()
                except queue.Empty:
                    return
                try:
                    results[(seed, arm)] = run_one(seed, arm, gpu)
                except Exception as error:  # keep the GPU busy with the remaining runs
                    print(f"[error (GPU {gpu})] {arm} seed {seed}: {error!r}", flush=True)
                    results[(seed, arm)] = "failed"

        threads = [threading.Thread(target=worker, args=(i, gpu)) for i, gpu in enumerate(gpus)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    failed = [f"{arm} seed {seed}" for (seed, arm), status in results.items() if status == "failed"]
    counts = {status: list(results.values()).count(status) for status in ["done", "skipped", "failed"]}
    print(f"[sweep finished {time.strftime('%H:%M:%S')}] {counts}", flush=True)
    if failed:
        print("failed runs (launch the sweep again to retry them): " + ", ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
