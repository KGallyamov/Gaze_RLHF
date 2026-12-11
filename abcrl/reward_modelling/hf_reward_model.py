import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BatchEncoding


class RewardModel:
    """
    Sequence-classification reward model scoring (instruction, response) pairs.

    input_format:
        "hh"    one string in Anthropic HH format, as Ray2333/gpt2-large-helpful-reward_model expects
        "pair"  tokenizer(instruction, response), as OpenAssistant/reward-model-deberta-v3-large-v2 expects
        "raft"  "###Human: {instruction} ###Assistant: {response}", as weqweasdas/hh_rlhf_rm_open_llama_3b
                (the RM used by ABC, Chan et al. 2024) expects. The response is tokenized on its own, so a
                policy with the same tokenizer can pass its response token ids instead of the text.
    """

    def __init__(self, name, input_format, device, dtype=torch.float32, max_length=1024):
        assert input_format in ["hh", "pair", "raft"]
        # open-llama's auto-converted fast tokenizer is unreliable, so "raft" RMs keep the slow one
        self.tokenizer = AutoTokenizer.from_pretrained(name, use_fast=input_format != "raft")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        model_kwargs = {"torch_dtype": dtype}
        if input_format == "raft":
            # ABC reads attention weights, which SDPA doesn't return; plain scoring uses the same kernel
            model_kwargs["attn_implementation"] = "eager"
        self.model = AutoModelForSequenceClassification.from_pretrained(name, **model_kwargs)
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.to(device).eval()
        self.input_format = input_format
        self.device = device
        self.max_length = min(max_length, self.tokenizer.model_max_length)

    def score(self, instructions, responses, batch_size=16, response_ids=None):
        """One score per response. response_ids ("raft" only): the responses as reward-model token ids."""
        return torch.cat(
            [scores for scores, _ in self._run(instructions, responses, batch_size, response_ids, False)]
        )

    def score_with_attention(self, instructions, responses, batch_size=4, response_ids=None):
        """
        Scores, plus for each response the last layer's attention (mean over heads) from the token the
        score is read at to every response token: ABC's redistribution weights, unnormalised.
        """
        scores, attention = [], []
        for batch_scores, batch_attention in self._run(
            instructions, responses, batch_size, response_ids, True
        ):
            scores.append(batch_scores)
            attention += batch_attention
        return torch.cat(scores), attention

    @torch.no_grad()
    def _run(self, instructions, responses, batch_size, response_ids, with_attention):
        assert self.input_format == "raft" or (response_ids is None and not with_attention)
        for i in range(0, len(responses), batch_size):
            questions = instructions[i : i + batch_size]
            answers = responses[i : i + batch_size]
            n_response = None
            if self.input_format == "raft":
                answer_ids = None if response_ids is None else response_ids[i : i + batch_size]
                inputs, n_response = self._encode_raft(questions, answers, answer_ids)
            else:
                kwargs = dict(
                    return_tensors="pt", padding=True, truncation=True, max_length=self.max_length
                )
                if self.input_format == "hh":
                    texts = [f"\n\nHuman: {q}\n\nAssistant: {a}" for q, a in zip(questions, answers)]
                    inputs = self.tokenizer(texts, **kwargs)
                else:
                    inputs = self.tokenizer(questions, answers, **kwargs)
            out = self.model(**inputs.to(self.device), output_attentions=with_attention)
            batch_attention = []
            if with_attention:
                # the score is read at the last non-padding token (right padding)
                lengths = inputs["attention_mask"].sum(1).tolist()
                for row, (length, n) in enumerate(zip(lengths, n_response)):
                    weights = out.attentions[-1][row, :, length - 1, length - n : length].mean(0)
                    batch_attention.append(weights.float().cpu())
            yield out.logits[:, 0].float().cpu(), batch_attention

    def _encode_raft(self, questions, answers, answer_ids):
        sequences, n_response = [], []
        for j, question in enumerate(questions):
            prefix = self.tokenizer(f"###Human: {question} ###Assistant:")["input_ids"]
            if answer_ids is None:
                ids = self.tokenizer(answers[j], add_special_tokens=False)["input_ids"]
            else:
                ids = list(answer_ids[j])
            # over-long inputs lose the start of the prompt, never the response
            sequences.append((prefix + ids)[-self.max_length :])
            n_response.append(min(len(ids), self.max_length))
        width = max(len(s) for s in sequences)
        pad = self.tokenizer.pad_token_id
        return (
            BatchEncoding(
                {
                    "input_ids": torch.tensor([s + [pad] * (width - len(s)) for s in sequences]),
                    "attention_mask": torch.tensor(
                        [[1] * len(s) + [0] * (width - len(s)) for s in sequences]
                    ),
                }
            ),
            n_response,
        )
