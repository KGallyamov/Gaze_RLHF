"""
Preference pairs and input encoding for the reward models of the GazeRM experiment.

The pairs follow the recipe of López-Cardona et al. (2025, "Seeing Eye to AI") and their code
(github.com/Telefonica-Scientific-Research/gaze_reward): English, non-deleted OASST1 messages; for every
prompter message with at least two ranked replies, one pair made of the best and the worst reply, with
only that prompter message as the question. Two things differ from their code:

    - Their code sorts the replies by OASST1's `rank` and calls the LAST one "chosen". `rank` 0 is the
      reply the annotators preferred, so every pair was labelled backwards. Here the chosen reply is
      the one with the lowest rank number.
    - Their code groups replies by the question's text, which merges unrelated conversations that
      happen to contain the same message ("Thanks!"). Here replies are grouped by their parent message.
"""

import re
from typing import Dict, List

import numpy as np

DATASET = "OpenAssistant/oasst1"
SPLIT_SEED = 42  # the train / validation split is the same for every reward model
VALIDATION_SHARE = 0.15


def pairs_from_messages(messages) -> List[Dict]:
    """`messages`: a DataFrame with OASST1's columns. Returns the pairs, sorted by the question's message id."""
    messages = messages[(messages["lang"] == "en") & (messages["deleted"] == False)]  # noqa: E712
    questions = messages[messages["role"] == "prompter"].set_index("message_id")["text"].to_dict()
    replies = messages[(messages["role"] == "assistant") & messages["rank"].notna()]
    pairs = []
    for parent_id, group in replies.groupby("parent_id", sort=True):
        if parent_id not in questions or group["rank"].nunique() < 2:
            continue
        # ties in rank are broken by message id, so the pair doesn't depend on the row order
        group = group.sort_values(["rank", "message_id"])
        best, worst = group.iloc[0], group.iloc[-1]
        pairs.append(
            {
                "id": parent_id,
                "question": questions[parent_id],
                "chosen": best["text"],
                "rejected": worst["text"],
                "chosen_rank": float(best["rank"]),
                "rejected_rank": float(worst["rank"]),
            }
        )
    return pairs


def load_pairs() -> Dict[str, List[Dict]]:
    """
    "train" and "validation" come from OASST1's train split (85% / 15%, fixed), "test" is OASST1's own
    validation split, as in the original code.
    """
    from datasets import load_dataset

    data = load_dataset(DATASET)
    pairs = pairs_from_messages(data["train"].to_pandas())
    order = np.random.RandomState(SPLIT_SEED).permutation(len(pairs))
    n_validation = int(round(VALIDATION_SHARE * len(pairs)))
    return {
        "train": [pairs[i] for i in sorted(order[n_validation:])],
        "validation": [pairs[i] for i in sorted(order[:n_validation])],
        "test": pairs_from_messages(data["validation"].to_pandas()),
    }


class Encoder:
    """
    Turns (question, answer) into the reward model's input, Mistral's instruction format:

        <s> [INST] question [/INST] answer </s>

    built from token ids, so that a question or answer containing the text "[INST]" or "</s>" can't
    forge a control token. Inputs longer than `max_tokens` keep the end of the question (at most half
    of the budget) and the start of the answer.
    """

    def __init__(self, tokenizer, max_tokens: int = 1350):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.bos, self.eos = tokenizer.bos_token_id, tokenizer.eos_token_id
        self.inst, self.inst_end = (tokenizer.convert_tokens_to_ids(t) for t in ["[INST]", "[/INST]"])
        control = [self.bos, self.eos, self.inst, self.inst_end]
        if None in control or tokenizer.unk_token_id in control or len(set(control)) != 4:
            raise ValueError(f"the tokenizer lacks Mistral's control tokens (got ids {control})")
        self.control = set(control)

    def _text_ids(self, text: str) -> List[int]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [i for i in ids if i not in self.control]

    def encode(self, question: str, answer: str) -> Dict:
        q, a = self._text_ids(question), self._text_ids(answer)
        budget = self.max_tokens - 4
        if len(q) + len(a) > budget:
            q = q[len(q) - min(len(q), budget // 2):]
            a = a[: budget - len(q)]
        return {
            "input_ids": [self.bos, self.inst] + q + [self.inst_end] + a + [self.eos],
            # what a reader sees: the text of both parts, without the control tokens
            "text": self.tokenizer.decode(q, skip_special_tokens=True)
            + "\n"
            + self.tokenizer.decode(a, skip_special_tokens=True),
        }


def words(text: str) -> List[str]:
    """Whitespace-separated words, the unit the gaze predictor was trained on."""
    return re.findall(r"\S+", text)
