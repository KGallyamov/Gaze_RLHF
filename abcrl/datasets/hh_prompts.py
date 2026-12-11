import re

from datasets import load_dataset
from huggingface_hub import hf_hub_download

ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task. Write a response that appropriately "
    "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:"
)


def load_hh_split(data_dir: str = "helpful-base", split: str = "train"):
    """Anthropic HH-RLHF from its raw jsonl file, which also works offline (HF_HUB_OFFLINE=1) once cached."""
    path = hf_hub_download(
        "Anthropic/hh-rlhf", f"{data_dir}/{split}.jsonl.gz", repo_type="dataset"
    )
    return load_dataset("json", data_files=path, split="train")


def build_hh_prompts(
    tokenizer,
    split: str = "train",
    prompt_format: str = "chat",
    max_length: int = 256,
    data_dir: str = "helpful-base",
):
    """
    Single-turn Anthropic HH-RLHF prompts for RL.

    Args:
        tokenizer: the policy tokenizer.
        prompt_format: "alpaca" is the open-llama-7b-open-instruct format used in the paper,
            "chat" applies the tokenizer's chat template.
        max_length: prompts with this many policy tokens or more are dropped.

    Returns a dataset with `input_ids` (unpadded), `query` and `instruction` columns.
    """
    ds = load_hh_split(data_dir, split)
    ds = ds.filter(lambda x: x["chosen"].count("Human:") == 1, batched=False)

    def tokenize(sample):
        match = re.search(r"\s*Human:\s*(.*?)\s*Assistant:\s*", sample["chosen"], re.DOTALL)
        instruction = match.group(1).strip()
        if prompt_format == "alpaca":
            prompt = ALPACA_TEMPLATE.format(instruction=instruction)
        else:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False,
                add_generation_prompt=True,
            )
        add_bos = tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token)
        input_ids = tokenizer.encode(prompt, add_special_tokens=add_bos)
        return {
            "input_ids": input_ids,
            "query": tokenizer.decode(input_ids),
            "instruction": instruction,
        }

    ds = ds.map(tokenize, batched=False, remove_columns=ds.column_names)
    ds = ds.filter(lambda x: len(x["input_ids"]) < max_length, batched=False)
    ds.set_format(type="torch")
    return ds
