"""
Checks abcrl/gaze/published.py against the code the paper's earlier public script called: eyetrackpy's
FixationsPredictor_2 and the lines

    fixations, ... = FP_model._compute_mapped_fixations(response.unsqueeze(0))
    human_attention_map = softmax(fixations.squeeze()[-len(response):, 0])
    reward[:len(human_attention_map)] += total * beta * human_attention_map

Both sides get the same gaze weights and the same decoding of the response ids, so this verifies the
gaze-model call, the first-sub-token mask, the sliding window and the placement. Needs eyetrackpy and
tokenizeraligner. CPU is enough:

    python experiments/scripts/check_published_placement.py \
        --gaze_model_path models/gaze_predictor/model.pth --rm_tokenizer unsloth/mistral-7b-v0.3
"""

import argparse
import glob
import json
import os
import tempfile

import torch
from transformers import AutoTokenizer

from abcrl.gaze import GazePredictor
from abcrl.gaze.published import PublishedPlacement


def main(args):
    from eyetrackpy.data_generator.fixations_predictor_trained_2.fixations_predictor_model_2 import (
        FixationsPredictor_2,
    )

    policy_tokenizer = AutoTokenizer.from_pretrained(args.policy_tokenizer, use_fast=False)
    placement = PublishedPlacement(GazePredictor(args.gaze_model_path, device="cpu"), args.rm_tokenizer)

    class Decoder:
        """Stands in for the fast Mistral tokenizer inside eyetrackpy: same decoding as the port."""

        def decode(self, ids, skip_special_tokens=True):
            return placement.sentence(ids.tolist())

    # eyetrackpy loads the weights without map_location, so hand it a CPU copy
    with tempfile.TemporaryDirectory() as tmp:
        cpu_copy = os.path.join(tmp, "model.pth")
        torch.save(torch.load(args.gaze_model_path, map_location="cpu", weights_only=True), cpu_copy)
        original = FixationsPredictor_2(model_path=cpu_copy, modelTokenizer=Decoder(), remap=False)

    texts = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "samples.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                texts += [s["response"] for s in json.loads(line)["samples"]]
    texts = [t for t in texts if len(t.split()) > 3][: args.n_responses]
    # a few very long responses, so the sliding window above 512 gaze-model tokens is exercised
    texts += [" ".join(texts[i : i + 6]) for i in range(0, min(len(texts), 36), 6)]
    assert texts, f"no sample responses under {args.runs_dir}"

    worst, windows, shares = 0.0, 0, []
    for text in texts:
        response = torch.tensor(policy_tokenizer.encode(text, add_special_tokens=False))
        fixations = original._compute_mapped_fixations(response.unsqueeze(0))[0]
        fixations = fixations.squeeze(0).detach()
        windows += int(fixations.shape[0] > 512)
        expected_map = torch.softmax(fixations[-len(response) :, 0], dim=0)
        expected = torch.zeros(len(response))
        expected[: len(expected_map)] += expected_map
        ours = placement.weights(response.tolist())
        worst = max(worst, (ours - expected).abs().max().item())
        shares.append(ours.max().item())
    print(f"{len(texts)} responses, {windows} needed the sliding window")
    print(f"largest difference between the port and eyetrackpy: {worst:.2e}")
    print(f"mean share of the top token: {sum(shares) / len(shares):.2f}")
    assert worst < 1e-4, "the port does not match eyetrackpy"
    assert windows > 0, "no response exercised the sliding window"
    print("OK: the port reproduces the published computation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaze_model_path", type=str, required=True)
    parser.add_argument("--rm_tokenizer", type=str, default="unsloth/mistral-7b-v0.3")
    parser.add_argument("--policy_tokenizer", type=str, default="VMware/open-llama-7b-open-instruct")
    parser.add_argument("--runs_dir", type=str, default="experiments/runs")
    parser.add_argument("--n_responses", type=int, default=120)
    main(parser.parse_args())
