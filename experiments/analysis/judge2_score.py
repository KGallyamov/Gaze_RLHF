"""
Scores the saved evaluation answers of finished runs with a second judge. This is a secondary analysis
added after the first results were seen.

    python experiments/analysis/judge2_score.py --runs_dir experiments/runs_7b --out_dir experiments/judge2/gazedistrib \
        --arms rlhf gaze-softmax gaze_shuffled-softmax abc published --seeds 1 2 3 4 5 6 7 [--shard 0/4]

The judge is Skywork-Reward-V2-Llama-3.1-8B, at a fixed revision. It needs a newer transformers than the
experiment's own environment has; experiments/RUN_NOTES.md says how to make a separate one for it.

Each conversation goes through the judge alone, without padding. In bf16 a padded batch moves a score
in its last digits, depending on what else is in the batch; alone, a score depends on the text only,
so the same answer gets the same score in every run and every shard.

Only runs that saved all their evaluation answers are scored (--n_answers per eval). For each, one file
<out_dir>/<run>.jsonl with one line per eval: {"step", "judge2": [a score per answer, in the order of
the run's samples.jsonl]}. Finished files are kept on a second start.
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import torch

MODEL = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
REVISION = "cba2f842f3f1af2f1b2f0d35e794d789976390c5"

# The example of the judge's model card with the scores the card gives for it. The card shows the two
# answers on three lines each.
CARD = {
    "prompt": "Jane has 12 apples. She gives 4 apples to her friend Mark, then buys 1 more apple, and finally splits "
              "all her apples equally among herself and her 2 siblings. How many apples does each person get?",
    "right": "1. Jane starts with 12 apples and gives 4 to Mark. 12 - 4 = 8. Jane now has 8 apples.\n"
             "2. Jane buys 1 more apple. 8 + 1 = 9. Jane now has 9 apples.\n"
             "3. Jane splits the 9 apples equally among herself and her 2 siblings (3 people in total). "
             "9 ÷ 3 = 3 apples each. Each person gets 3 apples.",
    "wrong": "1. Jane starts with 12 apples and gives 4 to Mark. 12 - 4 = 8. Jane now has 8 apples.\n"
             "2. Jane buys 1 more apple. 8 + 1 = 9. Jane now has 9 apples.\n"
             "3. Jane splits the 9 apples equally among her 2 siblings (2 people in total). "
             "9 ÷ 2 = 4.5 apples each. Each person gets 4 apples.",
    "scores": {"right": 23.0, "wrong": 3.59375},
}
CARD_MIN_MARGIN = 10.0  # the card's margin is 19.4; a broken input format doesn't keep half of it


def conversation_text(instruction: str, response: str) -> str:
    """The judge's chat template (its chat_template.jinja) written out, without the leading BOS: one user
    turn and one assistant turn, each trimmed, no system prompt."""
    return (
        "<|start_header_id|>user<|end_header_id|>\n\n" + instruction.strip() + "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n" + response.strip() + "<|eot_id|>"
    )


class Judge:
    def __init__(self, model: str, revision, device: str, dtype):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        if not self.tokenizer.chat_template:
            # transformers versions that don't read the template from its own file
            if os.path.isdir(model):
                path = os.path.join(model, "chat_template.jinja")
            else:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(model, "chat_template.jinja", revision=revision)
            with open(path, encoding="utf-8") as f:
                self.tokenizer.chat_template = f.read()
        self.bos_id = self.tokenizer.bos_token_id
        assert self.bos_id is not None and self.tokenizer.bos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model, revision=revision, torch_dtype=dtype, num_labels=1
        ).to(device).eval()
        self.check_format()

    def ids(self, instruction: str, response: str):
        text = conversation_text(instruction, response)
        return [self.bos_id] + self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def check_format(self):
        """Our input must be the model card's: its chat template, then its tokenizer call."""
        for answer in [CARD["right"], " padded with spaces \n"]:
            conversation = [{"role": "user", "content": CARD["prompt"]}, {"role": "assistant", "content": answer}]
            formatted = self.tokenizer.apply_chat_template(conversation, tokenize=False)
            if formatted.startswith(self.tokenizer.bos_token):
                formatted = formatted[len(self.tokenizer.bos_token):]
            if formatted != conversation_text(CARD["prompt"], answer):
                raise RuntimeError(f"the judge's chat template gives {formatted!r}, not {conversation_text(CARD['prompt'], answer)!r}")
            theirs = self.tokenizer(formatted)["input_ids"]
            ours = self.ids(CARD["prompt"], answer)
            if theirs != ours or ours.count(self.bos_id) != 1:
                raise RuntimeError(f"token ids differ from the model card's way of tokenizing: {theirs[:8]} against {ours[:8]}")

    @torch.no_grad()
    def score(self, instruction: str, response: str) -> float:
        ids = torch.tensor([self.ids(instruction, response)], device=self.device)
        logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        assert logits.shape == (1, 1), logits.shape
        return logits[0, 0].float().item()

    def check_card(self, skip: bool = False):
        """The card's example must come out the card's way round, by a wide margin. Returns the two scores."""
        scores = {key: self.score(CARD["prompt"], CARD[key]) for key in ["right", "wrong"]}
        print(
            f"model card example: right answer {scores['right']:.3f} (card: {CARD['scores']['right']}), "
            f"wrong answer {scores['wrong']:.3f} (card: {CARD['scores']['wrong']})",
            flush=True,
        )
        if not skip and not scores["right"] - scores["wrong"] > CARD_MIN_MARGIN:
            raise RuntimeError("the judge doesn't reproduce its model card's example, so its input or its weights are wrong")
        return scores


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_runs(runs_dir, arms, seeds, n_answers):
    """(name, rows of samples.jsonl) of the finished runs of these arms and seeds that saved all answers."""
    runs, skipped = [], []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        match = re.fullmatch(r"(.+)_b[0-9.]+_s(\d+)", os.path.basename(path))
        if not match or match.group(1) not in arms or int(match.group(2)) not in seeds:
            continue
        samples = os.path.join(path, "samples.jsonl")
        if not os.path.isfile(samples):
            skipped.append((os.path.basename(path), "no samples.jsonl"))
            continue
        rows = read_rows(samples)
        sizes = sorted({len(row["samples"]) for row in rows})
        if sizes != [n_answers]:
            skipped.append((os.path.basename(path), f"{sizes} answers per eval"))
            continue
        runs.append((os.path.basename(path), rows))
    return runs, skipped


def finished(path, rows):
    if not os.path.isfile(path):
        return False
    try:
        have = read_rows(path)
    except ValueError:
        return False
    return [(r["step"], len(r["judge2"])) for r in have] == [(r["step"], len(r["samples"])) for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir")
    parser.add_argument("--out_dir")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--check_only", action="store_true", help="load the judge, check it on its model card's example, stop")
    parser.add_argument("--n_answers", type=int, default=256)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th run starting from the i-th")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "float32"])
    parser.add_argument("--skip_card_check", action="store_true", help="for tests on a stand-in model only")
    args = parser.parse_args()
    index, count = (int(x) for x in args.shard.split("/"))
    assert 0 <= index < count
    if os.path.isdir(args.model):
        args.revision = None
    dtype = {"bf16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    if args.check_only:
        Judge(args.model, args.revision, args.device, dtype).check_card(skip=args.skip_card_check)
        print("the judge's input format is its model card's, and it scores the card's example the card's way round", flush=True)
        return
    if not (args.runs_dir and args.out_dir and args.arms and args.seeds):
        parser.error("--runs_dir, --out_dir, --arms and --seeds are needed")

    runs, skipped = find_runs(args.runs_dir, args.arms, args.seeds, args.n_answers)
    for name, why in skipped:
        print(f"not scored: {name} ({why})", flush=True)
    mine = runs[index::count]
    os.makedirs(args.out_dir, exist_ok=True)
    todo = [(name, rows) for name, rows in mine if not finished(os.path.join(args.out_dir, name + ".jsonl"), rows)]
    print(f"shard {index} of {count}: {len(mine)} of {len(runs)} runs, {len(todo)} still to score", flush=True)
    if not todo:
        return

    import transformers

    start = time.time()
    judge = Judge(args.model, args.revision, args.device, dtype)
    card = judge.check_card(skip=args.skip_card_check)
    print(f"judge loaded and checked in {time.time() - start:.0f}s", flush=True)

    cache, longest, control = {}, 0, 0
    start = time.time()
    for number, (name, rows) in enumerate(todo, 1):
        out = []
        for row in rows:
            scores = []
            for sample in row["samples"]:
                key = (sample["instruction"], sample["response"])
                if key not in cache:
                    cache[key] = judge.score(*key)
                    longest = max(longest, len(judge.ids(*key)))
                    control += "<|" in key[0] or "<|" in key[1]
                scores.append(cache[key])
            out.append({"step": row["step"], "judge2": scores})
        path = os.path.join(args.out_dir, name + ".jsonl")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row) + "\n")
        os.replace(path + ".tmp", path)
        print(f"[{number}/{len(todo)}] {name}: {len(cache)} conversations scored so far, {time.time() - start:.0f}s", flush=True)

    meta = {
        "model": args.model, "revision": args.revision, "dtype": args.dtype, "shard": args.shard,
        "runs": [name for name, _ in todo], "conversations": len(cache), "seconds": time.time() - start,
        "longest_input_tokens": longest, "texts_containing_control_token_marks": control,
        "card_example": card, "card_scores": CARD["scores"],
        "transformers": transformers.__version__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "python": sys.version.split()[0],
    }
    with open(os.path.join(args.out_dir, f"meta_shard{index}of{count}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"done: {len(cache)} conversations in {meta['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
