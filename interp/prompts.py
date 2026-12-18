"""Indirect-object-identification (IOI) prompt set, after Wang et al. 2022.

Clean prompt:     "When Mary and John went to the store, John gave a drink to"   -> answer " Mary" (IO)
Corrupted prompt: "When Mary and John went to the store, Mary gave a drink to"   -> answer " John"

Only the second subject mention (S2) differs, so clean and corrupted prompts have identical length and every other
token in the same place. The metric is the logit difference logit(IO) - logit(S) at the final position, using the
*clean* IO and S for both runs (so it is positive on clean and negative on corrupted prompts when the model works).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

# {A} = indirect object (answer), {B} = subject (mentioned twice). ABBA order; BABA is made by swapping the
# first two names (see build_prompts), so the answer is not always the first name.
TEMPLATES: list[str] = [
    "When {A} and {B} went to the store, {B} gave a drink to",
    "When {A} and {B} went to the park, {B} gave a ball to",
    "After {A} and {B} went to the office, {B} gave a book to",
    "Then, {A} and {B} had a long argument. Afterwards {B} said to",
    "While {A} and {B} were working at the school, {B} handed a key to",
]

NAMES: list[str] = [
    "Mary", "John", "Tom", "James", "Paul", "Mark", "David", "Michael", "Sarah", "Anna", "Lisa", "Emma",
    "Kate", "Jack", "Peter", "George", "Alice", "Laura", "Daniel", "Steve", "Robert", "Linda", "Susan", "Brian",
    "Kevin", "Jason", "Amy", "Ryan", "Adam", "Chris", "Eric", "Frank", "Henry", "Grace", "Rachel", "Sam",
]


@dataclass
class IOIPrompt:
    template: int
    io: str
    s: str
    clean: str
    corrupt: str
    order: str  # "ABBA" (IO first) or "BABA" (S first)


@dataclass
class IOIBatch:
    """Tokenised prompts that share one template and name order, so they share one length and token layout."""
    template: int
    order: str
    prompts: list[IOIPrompt]
    clean_tokens: "object"            # torch.LongTensor [batch, pos]
    corrupt_tokens: "object"
    io_ids: "object"                   # torch.LongTensor [batch]
    s_ids: "object"
    positions: dict[str, "object"] = field(default_factory=dict)  # role -> LongTensor [batch] (IO, S1, S2, END)


def single_token_names(names: Sequence[str], n_tokens: Callable[[str], int]) -> list[str]:
    """Keep names that are one token when preceded by a space (as they appear mid-sentence)."""
    return [n for n in names if n_tokens(" " + n) == 1]


def build_prompts(names: Sequence[str], n_per_template: int, seed: int = 0,
                  templates: Sequence[str] = TEMPLATES) -> list[IOIPrompt]:
    """Sample `n_per_template` (IO, S) pairs per template; half ABBA, half BABA order."""
    if len(names) < 2:
        raise ValueError("need at least two names")
    rng = random.Random(seed)
    out: list[IOIPrompt] = []
    for t, tpl in enumerate(templates):
        for i in range(n_per_template):
            io, s = rng.sample(list(names), 2)
            order = "ABBA" if i % 2 == 0 else "BABA"
            first, second = (io, s) if order == "ABBA" else (s, io)
            clean = tpl.replace("{A}", first, 1).replace("{B}", second, 1).replace("{B}", s)
            # corrupted: the second subject mention becomes the IO name, which flips the correct answer
            corrupt = tpl.replace("{A}", first, 1).replace("{B}", second, 1).replace("{B}", io)
            out.append(IOIPrompt(t, io, s, clean, corrupt, order))
    return out


def tokenize(model, prompts: list[IOIPrompt]) -> list[IOIBatch]:
    """Group prompts by (template, name order) and tokenise with a TransformerLens model.
    Within a group every role (IO, S1, S2, END) sits at the same position, so per-position patching is meaningful."""
    import torch

    batches = []
    for t, order in sorted({(p.template, p.order) for p in prompts}):
        ps = [p for p in prompts if p.template == t and p.order == order]
        clean = model.to_tokens([p.clean for p in ps])
        corrupt = model.to_tokens([p.corrupt for p in ps])
        if clean.shape != corrupt.shape:
            raise ValueError(f"template {t}: clean/corrupt token lengths differ")
        io = torch.tensor([model.to_single_token(" " + p.io) for p in ps])
        s = torch.tensor([model.to_single_token(" " + p.s) for p in ps])
        pos = {"IO": [], "S1": [], "S2": []}
        for b in range(len(ps)):
            row = clean[b].tolist()
            io_pos = [i for i, x in enumerate(row) if x == io[b].item()]
            s_pos = [i for i, x in enumerate(row) if x == s[b].item()]
            if len(io_pos) != 1 or len(s_pos) != 2:
                raise ValueError(f"unexpected name positions in: {ps[b].clean!r}")
            pos["IO"].append(io_pos[0]); pos["S1"].append(s_pos[0]); pos["S2"].append(s_pos[1])
        positions = {k: torch.tensor(v) for k, v in pos.items()}
        positions["END"] = torch.full((len(ps),), clean.shape[1] - 1)
        batches.append(IOIBatch(t, order, ps, clean, corrupt, io, s, positions))
    return batches
