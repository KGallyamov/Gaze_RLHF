from datasets import load_dataset
from transformers import LlamaTokenizer, AutoTokenizer
import torch.utils.data as data
from trl import PPOConfig


def build_openai_dataset(
    config: PPOConfig,
    max_length: int = 256,
) -> data.Dataset:
    ds = load_dataset("OpenAssistant/oasst1", split="train")
    ds = ds.filter(
        lambda x: x["role"] == "prompter"
        and x["parent_id"] is None
        and x["lang"] == "en"
        and not x["deleted"],
        batched=False,
    )
    try:
        tokenizer = LlamaTokenizer.from_pretrained(config.model_name, use_fast=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)

    def tokenize(sample):
        instruction = sample["text"].strip()
        input_ids = tokenizer.encode(
            f"Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:"
        )
        return {
            "input_ids": input_ids,
            "query": tokenizer.decode(input_ids),
            "instruction": instruction,
        }

    ds = ds.map(tokenize, batched=False, remove_columns=ds.column_names)
    ds = ds.filter(lambda x: len(x["input_ids"]) < max_length, batched=False)
    ds.set_format(type="torch")
    return ds
