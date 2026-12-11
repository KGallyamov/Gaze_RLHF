"""
The reward placement that the paper's earlier public code computed for `--method gaze` with the LLaMa
policy (its experiments/scripts/rlhf_openllama.py), kept as a labelled arm for comparison. It differs
from Eq. 1 of the paper:

    1. the policy's response ids are decoded with the reward model's Mistral tokenizer, which has a
       different vocabulary, so the gaze model reads unrelated text;
    2. that text is tokenized for the gaze model (RoBERTa); predictions are kept at the first
       sub-token of each word and set to zero elsewhere (eyetrackpy's FixationsPredictor_2);
    3. softmax over feature 0 (nFix) of the last len(response) RoBERTa positions;
    4. `reward[:len(weights)] += score * beta * weights`, with nothing reserved for the last token,
       so a response's rewards sum to beta * score.

Two things are emulated rather than identical:
    - the gaze model's original weights are not available, so the retrained model stands in for them;
    - the original loaded the fast Mistral tokenizer, whose decode drops every token flagged as
      special (ids 0-770 in Mistral v0.3: unk, bos, eos and the control tokens). Here the slow
      tokenizer decodes the ids that remain after dropping those.
`experiments/scripts/check_published_placement.py` compares steps 2-4 with eyetrackpy itself.
"""

import re
from typing import List, Sequence

import torch
from transformers import AutoTokenizer

from .predictor import FEATURE_NAMES, GazePredictor

NFIX = FEATURE_NAMES.index("nFix")
MAX_LENGTH = 512  # eyetrackpy's sliding window for longer inputs
OVERLAP = 50


def first_token_of_word(word_ids: Sequence) -> List[bool]:
    """tokenizeraligner's `search_first_token_word` for one sequence."""
    mask = [word_ids[0] is not None]
    for j in range(1, len(word_ids)):
        if word_ids[j - 1] is None:
            mask.append(True)
        elif word_ids[j] is None:
            mask.append(False)
        else:
            mask.append(word_ids[j] > word_ids[j - 1])
    return mask


class PublishedPlacement:
    """
    Args:
        gaze_predictor: supplies the gaze model and its RoBERTa tokenizer.
        rm_tokenizer: name or path of the Mistral-7B-v0.3 tokenizer the earlier code decoded with.
    """

    def __init__(self, gaze_predictor: GazePredictor, rm_tokenizer: str):
        self.model = gaze_predictor.model
        self.fix_tokenizer = gaze_predictor.tokenizer
        self.device = gaze_predictor.device
        self.rm_tokenizer = AutoTokenizer.from_pretrained(rm_tokenizer, use_fast=False)
        self.special_ids = {
            index for index, token in self.rm_tokenizer.added_tokens_decoder.items() if token.special
        }
        if len(self.special_ids) < 3:
            raise ValueError(f"{rm_tokenizer} lists no special tokens; is it the Mistral-7B-v0.3 tokenizer?")

    def sentence(self, response_ids: Sequence[int]) -> str:
        """The text the gaze model was given: the policy's ids read as reward-model ids."""
        kept = [int(i) for i in response_ids if int(i) not in self.special_ids]
        text = self.rm_tokenizer.decode(kept, skip_special_tokens=True)
        return re.sub(r"(user|assistant)\r?\n", "", text).strip()

    @torch.no_grad()
    def fixations(self, sentence: str) -> torch.Tensor:
        """(RoBERTa length, 5) predictions, zero wherever a token doesn't start a word."""
        encoding = self.fix_tokenizer(
            [sentence], padding=True, add_special_tokens=True, return_tensors="pt"
        )
        first = torch.tensor(first_token_of_word(encoding.word_ids(0)))
        ids = encoding["input_ids"].to(self.device)
        attention = encoding["attention_mask"].to(self.device)
        length = ids.shape[1]

        chunks, start = [], 0
        while True:
            end = min(start + MAX_LENGTH, length)
            out = self.model(ids[:, start:end], attention[:, start:end])[0].float().cpu()
            out[~first[start:end]] = 0
            chunks.append(out)
            if end == length:
                break
            start = end - OVERLAP
        combined = chunks[0]
        for current in chunks[1:]:
            overlap_start = combined.shape[0] - OVERLAP
            for j in range(min(OVERLAP, current.shape[0])):
                alpha = (j + 1) / (OVERLAP + 1)
                combined[overlap_start + j] = (1 - alpha) * combined[overlap_start + j] + alpha * current[j]
            combined = torch.cat((combined, current[OVERLAP:]), dim=0)
        return combined

    def weights(self, response_ids: Sequence[int]) -> torch.Tensor:
        """Weights over the response tokens that sum to one; zero beyond the gaze model's length."""
        n = len(response_ids)
        fixations = self.fixations(self.sentence(response_ids))
        weights = torch.softmax(fixations[-n:, NFIX], dim=0)
        out = torch.zeros(n)
        out[: len(weights)] = weights
        return out
