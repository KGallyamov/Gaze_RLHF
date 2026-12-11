"""
The reward models of the GazeRM experiment: a decoder with LoRA adapters and a linear score head, with
or without predicted gaze features in front of the text (GazeConcat of López-Cardona et al., 2025).

    plain      <s> [INST] question [/INST] answer </s>
    gaze       <eye/> g_1 ... g_n </eye> <s> [INST] question [/INST] answer </s>
    shuffled   as "gaze", with each text's feature rows in a fixed random order (control)

g_i is the projection of the five predicted gaze features of the text's i-th word. The score is read at
the last token. Differences from the original code (Telefonica-Scientific-Research/gaze_reward):

    - the projector, its LayerNorm and the two boundary embeddings are trained (in the original code
      they keep their initial values);
    - the score is read at each sequence's own last token, and padding goes after the whole sequence,
      so a text's score doesn't depend on what else is in the batch;
    - one gaze vector per word, where the original has one per RoBERTa sub-token with zeros at every
      sub-token that doesn't start a word;
    - bf16 weights instead of 4-bit quantisation, with the trained parameters kept in float32;
    - loading fails loudly: every saved tensor must find its place, every trained number must be the
      one that was saved, and the loaded model must reproduce scores recorded when it was saved.
"""

import hashlib
import json
import os
import zlib
from typing import Dict, List, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from abcrl.gaze.predictor import FEATURE_NAMES, GazePredictor
from abcrl.gaze_rm.data import Encoder, words

MODES = ["plain", "gaze", "shuffled"]
LORA_TARGETS = ["q_proj", "v_proj"]
# Largest difference allowed between a reference example's score when the model was saved and after it
# was loaded. Both are computed by `reference_scores`, the same way on the same inputs, and then they
# agree exactly on one kind of GPU. In bf16 arithmetic, inputs that differ in the last digit already
# move a score by a few hundredths.
REFERENCE_TOLERANCE = 0.05


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class WordGaze:
    """
    Predicted gaze features for every whitespace-separated word of a text, shape (n_words, 5).

    The predictor reads at most 512 RoBERTa tokens at once, so longer texts go through it in
    consecutive pieces of whole words. (It was trained on single sentences, so it has no use for
    context beyond a piece.)
    """

    def __init__(self, predictor: GazePredictor, piece_tokens: int = 480, batch_size: int = 32, cache_size: int = 40000):
        assert predictor.segmentation == "whitespace"
        self.predictor = predictor
        self.piece_tokens = piece_tokens
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.cache: Dict[str, torch.Tensor] = {}

    def _pieces(self, text_words: List[str]) -> List[List[str]]:
        encoding = self.predictor.tokenizer(text_words, is_split_into_words=True, add_special_tokens=False)
        counts = [0] * len(text_words)
        for word in encoding.word_ids():
            counts[word] += 1
        pieces, size = [[]], 0
        for word, count in zip(text_words, counts):
            if pieces[-1] and size + count > self.piece_tokens:
                pieces.append([])
                size = 0
            pieces[-1].append(word)
            size += count
        return pieces

    def __call__(self, texts: Sequence[str]) -> List[torch.Tensor]:
        todo = [text for text in dict.fromkeys(texts) if text not in self.cache]
        if len(self.cache) + len(todo) > self.cache_size:
            self.cache = {}
            todo = list(dict.fromkeys(texts))
        pieces, owner = [], []
        for text in todo:
            text_words = words(text)
            if not text_words:
                self.cache[text] = torch.zeros(0, len(FEATURE_NAMES))
                continue
            for piece in self._pieces(text_words):
                pieces.append(" ".join(piece))
                owner.append(text)
        features: Dict[str, List[torch.Tensor]] = {}
        for i in range(0, len(pieces), self.batch_size):
            batch = pieces[i : i + self.batch_size]
            for text, piece, (spans, values) in zip(owner[i:], batch, self.predictor.word_features(batch)):
                assert len(values) == len(words(piece))
                features.setdefault(text, []).append(values)
        for text, parts in features.items():
            self.cache[text] = torch.cat(parts)
            assert len(self.cache[text]) == len(words(text))
        return [self.cache[text] for text in texts]


def shuffled_rows(features: torch.Tensor, text: str) -> torch.Tensor:
    """The same rows in an order fixed by the text, so a text always gets the same shuffle."""
    generator = torch.Generator().manual_seed(zlib.crc32(text.encode("utf-8")))
    return features[torch.randperm(len(features), generator=generator)]


class GazeRewardModel(nn.Module):
    def __init__(self, backbone, tokenizer, mode: str, gaze_predictor: GazePredictor = None,
                 fp_dropout=(0.1, 0.3), max_tokens: int = 1350):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.encoder = Encoder(tokenizer, max_tokens)
        hidden = backbone.config.hidden_size
        std = getattr(backbone.config, "initializer_range", 0.02)
        # the head first, so that a plain and a gaze model built from the same seed share it
        self.score = nn.Linear(hidden, 1, bias=False)
        nn.init.normal_(self.score.weight, std=std)
        if mode != "plain":
            if gaze_predictor is None:
                raise ValueError(f"mode {mode!r} needs a gaze predictor")
            self.projector = nn.Sequential(
                nn.Linear(len(FEATURE_NAMES), 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(p=fp_dropout[0]),
                nn.Linear(128, hidden),
                nn.Dropout(p=fp_dropout[1]),
            )
            self.norm = nn.LayerNorm(hidden)
            self.boundary = nn.Parameter(torch.randn(2, hidden) * std)
            # kept out of the module tree: the predictor is a fixed feature extractor, not part of the model
            self._word_gaze = [WordGaze(gaze_predictor)]

    # ------------------------------------------------------------------ forward
    @property
    def device(self):
        return self.score.weight.device

    def _autocast(self):
        half = self.backbone.get_input_embeddings().weight.dtype == torch.bfloat16
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=half)

    def gaze_features(self, texts: Sequence[str]) -> List[torch.Tensor]:
        features = self._word_gaze[0](texts)
        if self.mode == "shuffled":
            features = [shuffled_rows(f, text) for f, text in zip(features, texts)]
        return features

    def input_length(self, encoded: Dict) -> int:
        """Positions this input takes in the backbone: its tokens and, with gaze, a vector per word and two boundaries."""
        extra = 0 if self.mode == "plain" else len(words(encoded["text"])) + 2
        return len(encoded["input_ids"]) + extra

    def inputs(self, encoded: Sequence[Dict]):
        """Embeddings (batch, length, hidden) and attention mask for encoded (question, answer) inputs."""
        embedding = self.backbone.get_input_embeddings()
        rows = [embedding(torch.tensor(e["input_ids"], device=self.device)) for e in encoded]
        if self.mode != "plain":
            features = self.gaze_features([e["text"] for e in encoded])
            padded = pad_sequence(features, batch_first=True).to(self.device)
            with torch.autocast(self.device.type, enabled=False):
                projected = self.norm(self.projector(padded.float()))
            projected = projected.to(rows[0].dtype)
            boundary = self.boundary.to(rows[0].dtype)
            rows = [
                torch.cat([boundary[:1], projected[i, : len(f)], boundary[1:], row])
                for i, (f, row) in enumerate(zip(features, rows))
            ]
        lengths = torch.tensor([len(row) for row in rows], device=self.device)
        mask = (torch.arange(int(lengths.max()), device=self.device)[None] < lengths[:, None]).long()
        return pad_sequence(rows, batch_first=True), mask, lengths

    def forward_encoded(self, encoded: Sequence[Dict]) -> torch.Tensor:
        embeds, mask, lengths = self.inputs(encoded)
        with self._autocast():
            hidden = self.backbone(inputs_embeds=embeds, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(lengths), device=self.device), lengths - 1]
        with torch.autocast(self.device.type, enabled=False):
            return self.score(last.float()).squeeze(-1)

    def forward(self, questions: Sequence[str], answers: Sequence[str]) -> torch.Tensor:
        return self.forward_encoded([self.encoder.encode(q, a) for q, a in zip(questions, answers)])

    @torch.no_grad()
    def score_texts(self, questions: Sequence[str], answers: Sequence[str], batch_size: int = 16) -> torch.Tensor:
        """One score per (question, answer), on the CPU. The model must be in eval mode."""
        assert not self.training
        scores = [
            self(questions[i : i + batch_size], answers[i : i + batch_size]).float().cpu()
            for i in range(0, len(answers), batch_size)
        ]
        return torch.cat(scores) if scores else torch.zeros(0)

    @torch.no_grad()
    def reference_scores(self, reference: List[Dict]) -> torch.Tensor:
        """
        Scores of the reference examples, computed the same way at every call: the examples together in
        one batch, with gaze features computed for these texts in one go and not taken from the cache.

        The cache matters. A text's gaze features differ in the last digits with the other texts the
        predictor read alongside it, and bf16 arithmetic turns that into a few hundredths of a score.
        After training, the cache holds features computed during the evaluation, in other batches.
        """
        questions, answers = [r["question"] for r in reference], [r["answer"] for r in reference]
        word_gaze = getattr(self, "_word_gaze", None)
        if word_gaze is None:
            return self.score_texts(questions, answers)
        kept, word_gaze[0].cache = word_gaze[0].cache, {}
        try:
            return self.score_texts(questions, answers)
        finally:
            word_gaze[0].cache = kept

    # ------------------------------------------------------------------ build, save, load
    def head_state(self) -> Dict[str, torch.Tensor]:
        """Everything this module adds to the backbone: the score head and, with gaze, its projector."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def trained_sha256(self) -> str:
        """A fingerprint of every trained number, the adapters and `head_state`, as they sit in this model."""
        digest = hashlib.sha256()
        state = self.state_dict()
        names = sorted(k for k in state if "lora_" in k or not k.startswith("backbone."))
        for name in names:
            tensor = state[name].detach().cpu()
            digest.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}\n".encode("utf-8"))
            # numpy has no bf16; float32 holds every bf16 value exactly
            digest.update(tensor.float().contiguous().numpy().tobytes())
        return digest.hexdigest()

    @staticmethod
    def _backbone(base_model: str, dtype, lora: Dict):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        base = AutoModel.from_pretrained(base_model, torch_dtype=dtype)
        backbone = get_peft_model(
            base,
            LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                       target_modules=LORA_TARGETS, bias="none"),
        )
        # PEFT casts the adapters to the base's dtype; bf16 can't hold updates of the size the
        # optimiser makes, so the trained parameters stay in float32 and only the arithmetic is bf16
        for name, parameter in backbone.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.float()
        return backbone

    @classmethod
    def create(cls, base_model: str, mode: str, device, dtype=torch.bfloat16, tokenizer: str = None,
               gaze_model_path: str = None, lora=None, fp_dropout=(0.1, 0.3), max_tokens: int = 1350):
        """A new model to train. Call after seeding: the adapters and the head are initialised first, so
        models of different modes built from the same seed start from the same adapters and head."""
        from transformers import AutoTokenizer

        lora = lora or {"r": 8, "alpha": 32, "dropout": 0.1}
        # the fast tokenizer file of Mistral-7B-v0.3 doesn't load in the tokenizers version this code runs on
        tok = AutoTokenizer.from_pretrained(tokenizer or base_model, use_fast=False)
        backbone = cls._backbone(base_model, dtype, lora)
        model = cls(backbone, tok, mode, None if mode == "plain" else _Deferred(), fp_dropout, max_tokens)
        if mode != "plain":
            # loaded last: building the predictor draws random numbers
            model._word_gaze = [WordGaze(GazePredictor(gaze_model_path, segmentation="whitespace", device=str(device)))]
        model.settings = {
            "base_model": base_model, "mode": mode, "lora": lora, "fp_dropout": list(fp_dropout),
            "max_tokens": max_tokens,
            "gaze_model_sha256": None if mode == "plain" else sha256(gaze_model_path),
        }
        return model.to(device)

    def save(self, path: str, reference: List[Dict]):
        """
        `reference`: a few {"question", "answer"} examples. Their scores are stored, and `load` refuses
        a model that doesn't reproduce them. A fingerprint of the trained numbers is stored as well.
        """
        os.makedirs(path, exist_ok=True)
        was_training = self.training
        self.eval()
        scores = self.reference_scores(reference)
        # for the record: how far the same scores move when the gaze features come from the cache
        # (computed alongside other texts). Zero for a plain model.
        cached = self.score_texts([r["question"] for r in reference], [r["answer"] for r in reference])
        self.train(was_training)
        self.reference_gap_with_cached_gaze = (cached - scores).abs().max().item() if reference else 0.0
        self.backbone.save_pretrained(os.path.join(path, "adapter"))
        torch.save(self.head_state(), os.path.join(path, "head.pt"))
        self.tokenizer.save_pretrained(os.path.join(path, "tokenizer"))
        with open(os.path.join(path, "model.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    **self.settings,
                    "trained_sha256": self.trained_sha256(),
                    "reference_gap_with_cached_gaze": self.reference_gap_with_cached_gaze,
                    "reference": [{**r, "score": s} for r, s in zip(reference, scores.tolist())],
                },
                f, indent=1,
            )

    @classmethod
    def load(cls, path: str, device, dtype=torch.bfloat16, gaze_model_path: str = None, base_model: str = None):
        """The saved model in eval mode with nothing trainable. Raises if anything fails to load."""
        from peft import LoraConfig, get_peft_model
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        with open(os.path.join(path, "model.json"), encoding="utf-8") as f:
            settings = json.load(f)
        reference = settings.pop("reference")
        settings.pop("reference_gap_with_cached_gaze", None)
        trained_sha256 = settings.pop("trained_sha256", None)
        if trained_sha256 is None:
            raise RuntimeError(f"{path} was saved by an earlier version of this code (no fingerprint of its weights): train it again")
        mode = settings["mode"]
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"), use_fast=False)
        base = AutoModel.from_pretrained(base_model or settings["base_model"], torch_dtype=dtype)
        adapter_dir = os.path.join(path, "adapter")
        backbone = get_peft_model(base, LoraConfig.from_pretrained(adapter_dir))
        for name, parameter in backbone.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.float()
        saved = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
        result = set_peft_model_state_dict(backbone, saved)
        n_lora = sum("lora_" in name for name, _ in backbone.named_parameters())
        missing = [k for k in result.missing_keys if "lora_" in k]
        if missing or result.unexpected_keys or len(saved) != n_lora:
            raise RuntimeError(
                f"{adapter_dir}: adapter didn't load cleanly ({len(saved)} saved tensors for {n_lora} adapter "
                f"parameters, missing {missing[:3]}, unexpected {list(result.unexpected_keys)[:3]})"
            )
        predictor = None
        if mode != "plain":
            if gaze_model_path is None:
                raise ValueError(f"{path} is a {mode!r} reward model: pass the gaze predictor it was trained with")
            if sha256(gaze_model_path) != settings["gaze_model_sha256"]:
                raise RuntimeError(f"{gaze_model_path} is not the gaze predictor {path} was trained with")
            predictor = GazePredictor(gaze_model_path, segmentation="whitespace", device=str(device))
        model = cls(backbone, tokenizer, mode, predictor, settings["fp_dropout"], settings["max_tokens"])
        head = torch.load(os.path.join(path, "head.pt"), map_location="cpu", weights_only=True)
        expected = {k for k in model.state_dict() if not k.startswith("backbone.")}
        if set(head) != expected:
            raise RuntimeError(f"{path}/head.pt holds {sorted(head)}, the model needs {sorted(expected)}")
        model.load_state_dict(head, strict=False)
        model.settings = settings
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if model.trained_sha256() != trained_sha256:
            raise RuntimeError(f"{path}: the trained weights in the loaded model are not the ones that were saved")
        scores = model.reference_scores(reference).tolist()
        gap = max(abs(s - r["score"]) for s, r in zip(scores, reference))
        if not gap < REFERENCE_TOLERANCE:
            pairs = ", ".join(f"{r['score']:+.4f} / {s:+.4f}" for s, r in zip(scores, reference))
            raise RuntimeError(
                f"{path}: the loaded model scores its reference examples differently from when it was saved "
                f"(largest gap {gap:.4f}; saved / loaded: {pairs}). The trained weights are the saved ones, "
                f"so the difference is in the base model, the tokenizer, the gaze predictor or the hardware"
            )
        model.reference_gap = gap
        return model


class _Deferred:
    """Stands in for the gaze predictor until the trainable parts are initialised."""

    segmentation = "whitespace"


class GazeRMScorer:
    """The interface rlhf_gaze.py expects of a reward model (see abcrl.reward_modelling.RewardModel)."""

    input_format = "gazerm"

    def __init__(self, path: str, device, gaze_model_path: str = None, dtype=torch.bfloat16, base_model: str = None):
        self.model = GazeRewardModel.load(path, device, dtype, gaze_model_path, base_model)
        self.tokenizer = self.model.tokenizer
        self.device = device

    def score(self, instructions, responses, batch_size=16, response_ids=None):
        assert response_ids is None
        return self.model.score_texts(list(instructions), list(responses), batch_size)
