"""
Token-level human gaze prediction for redistributing sequence rewards (GazeDistrib).

The predictor is the TorontoCL CMCL-2021 model (Li & Rudzicz, 2021), which eyetrackpy ships as
`FixationsPredictor_2`: RoBERTa-base with a linear head that predicts, at the first sub-token of each
word, the five CMCL eye-tracking features (nFix, FFD, GPT, TRT, fixProp) on their 0-100 scale.
Parameter names match eyetrackpy's `model.pth`, so the original weights load unchanged.
"""

import re
from typing import List, Sequence, Tuple

import torch
import transformers

FEATURE_NAMES = ["nFix", "FFD", "GPT", "TRT", "fixProp"]
TRT = FEATURE_NAMES.index("TRT")


class RobertaRegressionModel(torch.nn.Module):
    def __init__(self, model_name: str = "roberta-base"):
        super().__init__()
        self.roberta = transformers.RobertaModel.from_pretrained(model_name)
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(self.roberta.config.hidden_size, len(FEATURE_NAMES))
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.roberta(input_ids, attention_mask=attention_mask).last_hidden_state
        return self.decoder(hidden)


def get_token_char_spans(tokenizer, token_ids: Sequence[int]) -> List[Tuple[int, int]]:
    """Character span of every token inside `tokenizer.decode(token_ids, skip_special_tokens=True)`."""
    spans = []
    start = 0
    for index in range(1, len(token_ids) + 1):
        end = max(
            start, len(tokenizer.decode(token_ids[:index], skip_special_tokens=True))
        )
        spans.append((start, end))
        start = end
    return spans


class GazePredictor:
    """
    Args:
        model_path: eyetrackpy/TorontoCL-format state dict (see experiments/scripts/train_gaze_predictor.py).
        segmentation: "whitespace" scores whitespace-separated words with punctuation attached, as in the
            CMCL training data. "roberta" scores RoBERTa pre-tokenizer words, as eyetrackpy does, which
            also asks for predictions at punctuation positions the model was never trained on.
    """

    def __init__(
        self,
        model_path: str,
        model_name: str = "roberta-base",
        segmentation: str = "whitespace",
        device: str = None,
        max_length: int = 512,
    ):
        assert segmentation in ["whitespace", "roberta"]
        self.segmentation = segmentation
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = transformers.RobertaTokenizerFast.from_pretrained(
            model_name, add_prefix_space=True
        )
        self.model = RobertaRegressionModel(model_name)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        # checkpoints from older transformers versions also store this buffer
        state.pop("roberta.embeddings.position_ids", None)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def word_features(
        self, texts: Sequence[str]
    ) -> List[Tuple[List[Tuple[int, int]], torch.Tensor]]:
        """For each text: the character spans of its words and a (n_words, 5) tensor of predictions."""
        if self.segmentation == "whitespace":
            spans = [[m.span() for m in re.finditer(r"\S+", text)] for text in texts]
            encoding = self.tokenizer(
                [[text[s:e] for s, e in text_spans] for text, text_spans in zip(texts, spans)],
                is_split_into_words=True,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
        else:
            encoding = self.tokenizer(
                list(texts),
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            spans = []
            for i in range(len(texts)):
                text_spans = {}
                for word, (s, e) in zip(encoding.word_ids(i), encoding["offset_mapping"][i].tolist()):
                    if word is not None:
                        text_spans[word] = (text_spans.get(word, (s, e))[0], e)
                spans.append([text_spans[w] for w in sorted(text_spans)])

        predictions = self.model(
            encoding["input_ids"].to(self.device),
            encoding["attention_mask"].to(self.device),
        ).float().cpu()

        out = []
        for i, text_spans in enumerate(spans):
            features = torch.zeros(len(text_spans), len(FEATURE_NAMES))
            seen = set()
            for position, word in enumerate(encoding.word_ids(i)):
                if word is not None and word not in seen:
                    seen.add(word)
                    features[word] = predictions[i, position]
            # TorontoCL clips negative predictions to zero at inference
            out.append((text_spans, features.clamp(min=0)))
        return out

    def token_features(
        self, texts: Sequence[str], tokenizer, token_ids: Sequence[Sequence[int]]
    ) -> List[torch.Tensor]:
        """
        Gaze features per policy token, shape (len(token_ids[i]), 5) for each text.

        `texts[i]` must equal `tokenizer.decode(token_ids[i], skip_special_tokens=True)`. Each word's
        prediction is spread evenly over its characters, and a token receives the sum over its own
        characters, so a word split into several tokens shares its value between them and special
        tokens such as EOS receive zero.
        """
        out = []
        for text, ids, (spans, features) in zip(texts, token_ids, self.word_features(texts)):
            char_features = torch.zeros(len(text), len(FEATURE_NAMES))
            for (s, e), word_features in zip(spans, features):
                if e > s:
                    char_features[s:e] += word_features / (e - s)
            out.append(
                torch.stack(
                    [char_features[s:e].sum(0) for s, e in get_token_char_spans(tokenizer, list(ids))]
                )
            )
        return out


def gaze_distribution(
    token_trt: torch.Tensor, scheme: str = "softmax", temperature: float = 1.0
) -> torch.Tensor:
    """
    Turn per-token TRT into weights that sum to one.

    "softmax" is Eq. 1 of the paper (temperature 1 on the raw 0-100-scale TRT).
    "proportional" weights tokens by their share of the total predicted reading time.
    """
    if scheme == "softmax":
        return torch.softmax(token_trt / temperature, dim=0)
    if scheme == "proportional":
        total = token_trt.sum()
        if total <= 0:
            return torch.full_like(token_trt, 1.0 / len(token_trt))
        return token_trt / total
    raise ValueError(f"Unknown gaze scheme {scheme}")
