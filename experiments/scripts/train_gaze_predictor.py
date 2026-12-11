"""
Retrain the gaze predictor used by GazeRM and GazeDistrib (eyetrackpy `model_2`).

The released weights are no longer downloadable, but the model is the TorontoCL CMCL-2021 system
(Li & Rudzicz, 2021) and its data is public:
    git clone https://github.com/SPOClab-ca/cmcl-shared-task
Recipe from their scripts/run_roberta.py: RoBERTa-base, AdamW lr 5e-5, batch 16, 100 epochs of
task-adaptive training on Provo, then 150 epochs on train.csv scored on valid.csv (--mode dev) or
120 epochs on train_and_valid.csv (--mode final, the submission setting).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import transformers

from abcrl.gaze.predictor import FEATURE_NAMES, RobertaRegressionModel


def load_sentences(path, tokenizer):
    # keep_default_na=False keeps the word "None" as text
    df = pd.read_csv(path, keep_default_na=False)
    sentences = []
    for _, rows in df.groupby("sentence_id", sort=True):
        words = rows.word.tolist()
        words[-1] = words[-1].replace("<EOS>", "")
        encoding = tokenizer(words, is_split_into_words=True, truncation=True, max_length=512)
        labels = -torch.ones(len(encoding["input_ids"]), len(FEATURE_NAMES))
        targets = torch.tensor(rows[FEATURE_NAMES].to_numpy(), dtype=torch.float)
        seen = set()
        for position, word in enumerate(encoding.word_ids()):
            if word is not None and word not in seen:
                seen.add(word)
                labels[position] = targets[word]
        sentences.append(
            {
                "input_ids": torch.tensor(encoding["input_ids"]),
                "labels": labels,
                "targets": targets,
                "scored_words": sorted(seen),
            }
        )
    return sentences


def collate(batch, pad_token_id):
    length = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), length), pad_token_id)
    attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
    labels = -torch.ones((len(batch), length, len(FEATURE_NAMES)))
    for i, item in enumerate(batch):
        n = len(item["input_ids"])
        input_ids[i, :n] = item["input_ids"]
        attention_mask[i, :n] = 1
        labels[i, :n] = item["labels"]
    return input_ids, attention_mask, labels


def train(model, sentences, epochs, lr, batch_size, pad_token_id, device, log_every=10):
    loader = torch.utils.data.DataLoader(
        sentences,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, pad_token_id),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    mse = torch.nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        losses = []
        for input_ids, attention_mask, labels in loader:
            input_ids, attention_mask, labels = (
                input_ids.to(device),
                attention_mask.to(device),
                labels.to(device),
            )
            predictions = model(input_ids, attention_mask)
            # as in TorontoCL: a position is scored when its labels sum to >= 0 (Provo has small
            # negative values after standardisation); other positions are pinned to -1
            scored = (labels.sum(-1, keepdim=True) >= 0).expand_as(predictions)
            predictions = torch.where(scored, predictions, torch.full_like(predictions, -1.0))
            loss = mse(predictions, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if (epoch + 1) % log_every == 0 or epoch + 1 == epochs:
            print(f"epoch {epoch + 1}/{epochs}  loss {np.mean(losses):.4f}", flush=True)


@torch.no_grad()
def evaluate(model, sentences, pad_token_id, device):
    model.eval()
    errors = []
    for item in sentences:
        input_ids, attention_mask, labels = collate([item], pad_token_id)
        predictions = model(input_ids.to(device), attention_mask.to(device))[0].cpu()
        scored = labels[0].sum(-1) != -len(FEATURE_NAMES)
        predicted = predictions[scored].clamp(min=0)
        truth = item["targets"][item["scored_words"]]
        errors.append((predicted - truth).abs())
    model.train()
    mae = torch.cat(errors).mean(0)
    return dict(zip(FEATURE_NAMES, mae.tolist())) | {"overall": mae.mean().item()}


def main(args):
    transformers.set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = transformers.RobertaTokenizerFast.from_pretrained(
        "roberta-base", add_prefix_space=True
    )
    data = os.path.join(args.data_dir, "data")
    if args.mode == "dev":
        train_set = load_sentences(os.path.join(data, "training_data", "train.csv"), tokenizer)
        valid_set = load_sentences(os.path.join(data, "training_data", "valid.csv"), tokenizer)
    else:
        train_set = load_sentences(
            os.path.join(data, "training_data", "train_and_valid.csv"), tokenizer
        )
        valid_set = None
    epochs = args.epochs or (150 if args.mode == "dev" else 120)

    model = RobertaRegressionModel("roberta-base").to(device)
    if args.provo_epochs > 0:
        provo = load_sentences(os.path.join(data, "provo.csv"), tokenizer)
        print(f"Provo: {len(provo)} texts, {args.provo_epochs} epochs")
        train(model, provo, args.provo_epochs, args.lr, args.batch_size, tokenizer.pad_token_id, device)
    print(f"CMCL ({args.mode}): {len(train_set)} sentences, {epochs} epochs")
    train(model, train_set, epochs, args.lr, args.batch_size, tokenizer.pad_token_id, device)

    results = {"mode": args.mode, "seed": args.seed, "epochs": epochs, "provo_epochs": args.provo_epochs}
    if valid_set is not None:
        results["valid_mae"] = evaluate(model, valid_set, tokenizer.pad_token_id, device)
        # reference point: predict the per-feature training median for every word
        medians = torch.cat([s["targets"] for s in train_set]).median(0).values
        truth = torch.cat([s["targets"][s["scored_words"]] for s in valid_set])
        baseline = (truth - medians).abs().mean(0)
        results["median_baseline_mae"] = dict(zip(FEATURE_NAMES, baseline.tolist())) | {
            "overall": baseline.mean().item()
        }
    print(json.dumps(results, indent=2))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(model.state_dict(), args.out)
    with open(os.path.splitext(args.out)[0] + "_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="clone of SPOClab-ca/cmcl-shared-task")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--mode", type=str, default="final", choices=["dev", "final"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--provo_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=12345)
    main(parser.parse_args())
