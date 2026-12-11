"""
Train the reward models of the GazeRM experiment: for every seed, one model per mode (a matched pair
is the "plain" and the "gaze" model of one seed). One training per GPU at a time; finished models are
skipped and unfinished ones restarted, so it can simply be launched again. Extra arguments go to
train_gaze_rm.py.

    python experiments/scripts/run_rm_training.py --seeds 0 1 2 --rm_dir models/gaze_rm --gpus all -- \
        --base_model unsloth/mistral-7b-v0.3 --gaze_model_path models/gaze_predictor/model.pth
    python experiments/scripts/run_rm_training.py --seeds 0 1 2 --rm_dir models/gaze_rm --status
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_sweep import visible_gpus  # noqa: E402


def read_metrics(model_dir):
    try:
        with open(os.path.join(model_dir, "metrics.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def is_complete(model_dir, shortened):
    """A finished training with everything GazeRewardModel.load needs. `shortened`: smoke runs count too."""
    metrics = read_metrics(model_dir)
    files = ["model.json", "head.pt", os.path.join("adapter", "adapter_model.safetensors")]
    return (
        metrics is not None
        and (metrics["complete"] or shortened)
        and all(os.path.exists(os.path.join(model_dir, name)) for name in files)
    )


def last_line(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f if line.strip()]
        return lines[-1][:110] if lines else "(empty log)"
    except OSError:
        return "(not started)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--modes", type=str, nargs="+", default=["plain", "gaze"])
    parser.add_argument("--rm_dir", type=str, default="models/gaze_rm")
    parser.add_argument("--gpus", type=str, nargs="+", default=None, help='GPU ids, or "all"; default: one at a time')
    parser.add_argument("--stagger", type=float, default=20.0)
    parser.add_argument("--status", action="store_true", help="only list where every model stands")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]
    shortened = "--max_steps" in extra
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_gaze_rm.py")
    # seed by seed, so that stopping early leaves whole pairs
    order = [(seed, mode) for seed in args.seeds for mode in args.modes]

    if args.status:
        done = 0
        for seed, mode in order:
            model_dir = os.path.join(args.rm_dir, f"{mode}_s{seed}")
            metrics = read_metrics(model_dir)
            if metrics is not None:
                done += 1
                text = (
                    f"done in {metrics['train_seconds'] / 3600:.2f} h, test accuracy {metrics['test']['accuracy']:.4f}"
                    + ("" if metrics["complete"] else " (SHORTENED RUN)")
                )
            else:
                text = last_line(os.path.join(model_dir, "stdout.log"))
            print(f"{mode}_s{seed:<3} {text}")
        print(f"{done} of {len(order)} reward models trained")
        return

    os.makedirs(args.rm_dir, exist_ok=True)

    def run_one(seed, mode, gpu=None):
        name = f"{mode}_s{seed}"
        model_dir = os.path.join(args.rm_dir, name)
        where = "" if gpu is None else f" (GPU {gpu})"
        if is_complete(model_dir, shortened):
            print(f"[skip] {name} is trained", flush=True)
            return "skipped"
        if os.path.exists(model_dir):
            print(f"[restart] removing unfinished {model_dir}", flush=True)
            shutil.rmtree(model_dir)
        os.makedirs(model_dir)
        command = [sys.executable, "-u", script, "--mode", mode, "--seed", str(seed), "--output_dir", model_dir, *extra]
        env = None if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        print(f"[train{where} {time.strftime('%H:%M:%S')}] {name}: {' '.join(command)}", flush=True)
        with open(os.path.join(model_dir, "stdout.log"), "w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        ok = result.returncode == 0 and is_complete(model_dir, shortened)
        print(f"[{'done' if ok else f'FAILED ({result.returncode})'}{where} {time.strftime('%H:%M:%S')}] {name}", flush=True)
        return "done" if ok else "failed"

    results = {}
    if args.gpus is None:
        for seed, mode in order:
            results[(seed, mode)] = run_one(seed, mode)
    else:
        gpus = visible_gpus() if args.gpus == ["all"] else args.gpus
        print(f"{len(order)} reward models on GPUs {gpus}, one at a time on each", flush=True)
        tasks = queue.Queue()
        for task in order:
            tasks.put(task)

        def worker(index, gpu):
            time.sleep(index * args.stagger)
            while True:
                try:
                    seed, mode = tasks.get_nowait()
                except queue.Empty:
                    return
                try:
                    results[(seed, mode)] = run_one(seed, mode, gpu)
                except Exception as error:
                    print(f"[error (GPU {gpu})] {mode} seed {seed}: {error!r}", flush=True)
                    results[(seed, mode)] = "failed"

        threads = [threading.Thread(target=worker, args=(i, gpu)) for i, gpu in enumerate(gpus)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    failed = [f"{mode} seed {seed}" for (seed, mode), status in results.items() if status == "failed"]
    counts = {status: list(results.values()).count(status) for status in ["done", "skipped", "failed"]}
    print(f"[training finished {time.strftime('%H:%M:%S')}] {counts}", flush=True)
    if failed:
        print("failed (launch again to retry): " + ", ".join(failed), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
