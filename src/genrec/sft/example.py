"""Next-item prediction as a causal-LM example: history of SIDs -> next SID.

Reproduces `SidSFTDataset.pre` (upstream data.py:421-466) token for token. The prompt text is
upstream's (Apache-2.0).
"""

from __future__ import annotations

from typing import Protocol, TypedDict

IGNORE_INDEX = -100  # CrossEntropyLoss ignore_index; the Seq2Seq collator pads labels with it

# Exact upstream strings (data.py:422-427, :80-83, :415). Whitespace matters: the trie key at
# decode time = last 3 prompt tokens (LogitProcessor.py:53); a changed prompt breaks decoding.
INSTRUCTION = (
    "Below is an instruction that describes a task, "
    "paired with an input that provides further context. "
    "Write a response that appropriately completes the request. \n\n"
    "### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"
)


class TokenizerLike(Protocol):
    eos_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


class Example(TypedDict):
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


def format_prompt(history_sids: list[str]) -> str:
    """The text the model reads (instruction + user input + response header)."""
    history = ", ".join(history_sids)
    user_input = (
        f"The user has interacted with items {history} in chronological order. "
        "Can you predict the next possible item that the user may expect?"
    )
    return INSTRUCTION + f"### User Input: \n{user_input}\n\n### Response:\n"


def encode_example(
    prompt: str, target: str, tokenizer: TokenizerLike, max_len: int = 512
) -> Example:
    """Encode one (prompt, target) text pair as a training example.

    Prompt labels are -100, so only the target, its newline and eos are trained. Sequences longer
    than `max_len` lose tokens on the left, which keeps the target.
    """
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(target + "\n", add_special_tokens=False)
    assert tokenizer.eos_token_id is not None
    target_ids = target_ids + [tokenizer.eos_token_id]
    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + target_ids
    return Example(
        input_ids=input_ids[-max_len:],
        attention_mask=attention_mask[-max_len:],
        labels=labels[-max_len:],
    )


def build_example(
    history_sids: list[str], target_sid: str, tokenizer: TokenizerLike, max_len: int = 512
) -> Example:
    """Build one next-item example (task 1).

    `history_sids` is oldest first, e.g. ['<a_1><b_2><c_3>', ...]; `target_sid` is the next item,
    e.g. '<a_4><b_5><c_6>'.
    """
    prompt = format_prompt(history_sids)
    return encode_example(prompt, target_sid, tokenizer, max_len)
