"""The three upstream SFT tasks as (prompt, target) text pairs.

Task 1 history of SIDs -> next SID      upstream data.py:397-466 (SidSFTDataset)
Task 2 title <-> SID, no user           upstream data.py:678-786 (SidItemFeatDataset)
Task 3 history of SIDs -> next title    upstream data.py:1126-1331 (FusionSeqRecDataset)
Prompt strings are exact upstream text (Apache-2.0, AkaliKong/MiniOneRec 5f4f733).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

PREAMBLE = (
    "Below is an instruction that describes a task, "
    "paired with an input that provides further context. "
    "Write a response that appropriately completes the request. \n\n"
)
INSTRUCTION_ALIGNMENT = "Answer the question about item identification."
INSTRUCTION_NEXT_TITLE = (
    "Can you recommend the next item for the user based on their interaction history?"
)

Pair = tuple[str, str]


def render(instruction: str, user_input: str) -> str:
    """Wrap an instruction and a user input in the prompt template shared by all tasks."""
    return (
        f"{PREAMBLE}### Instruction:\n{instruction}\n\n"
        f"### User Input: \n{user_input}\n\n### Response:\n"
    )


def sid_to_title_prompt(sid: str) -> str:
    """Prompt of task 2, direction SID -> title."""
    return render(INSTRUCTION_ALIGNMENT, f'What is the title of item "{sid}"?')


def title_to_sid_prompt(title: str) -> str:
    """Prompt of task 2, direction title -> SID."""
    return render(INSTRUCTION_ALIGNMENT, f"Which item has the title: {title}?")


def next_title_prompt(history_sids: Sequence[str]) -> str:
    """Prompt of task 3."""
    history = ", ".join(history_sids)
    return render(
        INSTRUCTION_NEXT_TITLE,
        f"The user has sequentially interacted with items {history}. "
        "Can you recommend the next item for him? Tell me the title of the item",
    )


def item_maps(
    index: Mapping[str, Sequence[str]], items: Mapping[str, Mapping[str, Any]]
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (sid2title, title2sid), visiting items in index order; a later item overwrites."""
    sid2title: dict[str, str] = {}
    title2sid: dict[str, str] = {}
    for item_id, tokens in index.items():
        if item_id not in items:
            continue
        sid = "".join(tokens)
        title = items[item_id]["title"]
        sid2title[sid] = title
        title2sid[title] = sid
    return sid2title, title2sid


def alignment_pairs(sid2title: Mapping[str, str], title2sid: Mapping[str, str]) -> list[Pair]:
    """Task 2 pairs: every SID -> title first, then every title -> SID."""
    to_title = [(sid_to_title_prompt(sid), title) for sid, title in sid2title.items()]
    to_sid = [(title_to_sid_prompt(title), sid) for title, sid in title2sid.items()]
    return to_title + to_sid


def next_title_pair(
    history_sids: Sequence[str], target_sid: str, sid2title: Mapping[str, str]
) -> Pair:
    """Task 3 pair; a target SID without a title is its own target text."""
    target = sid2title.get(target_sid, target_sid)
    return next_title_prompt(history_sids), target
