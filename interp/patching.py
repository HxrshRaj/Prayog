"""Activation patching, logit lens, head ablation and attention summaries for TransformerLens models.

All functions take a TransformerLens model with HookedTransformer-style hook names (a TransformerBridge in
compatibility mode, see interp/model.py) and plain tensors, so they run unchanged on a tiny randomly initialised
model in the tests and on Pythia-70M in `run_interp.py`.
"""
from __future__ import annotations

from typing import Iterable

import torch


def logit_diff(logits: torch.Tensor, io: torch.Tensor, s: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """logit(IO) - logit(S) at the last position. logits: [batch, pos, vocab]."""
    last = logits[:, -1, :]
    d = last.gather(1, io[:, None]).squeeze(1) - last.gather(1, s[:, None]).squeeze(1)
    return d.mean() if reduce else d


def normalise(patched: torch.Tensor, clean: float, corrupt: float) -> torch.Tensor:
    """0 = no better than the corrupted run, 1 = fully restores the clean logit difference."""
    return (patched - corrupt) / (clean - corrupt)


@torch.no_grad()
def baseline_logit_diffs(model, clean: torch.Tensor, corrupt: torch.Tensor, io: torch.Tensor,
                         s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-prompt logit differences on clean and corrupted inputs."""
    return logit_diff(model(clean), io, s, reduce=False), logit_diff(model(corrupt), io, s, reduce=False)


@torch.no_grad()
def patch_resid_pre(model, clean: torch.Tensor, corrupt: torch.Tensor, io: torch.Tensor,
                    s: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """Patch the clean residual stream (blocks.L.hook_resid_pre) into the corrupted run, one (layer, position) at a
    time. Returns the mean logit difference [n_layers, n_pos], or per prompt [n_layers, n_pos, batch]."""
    _, cache = model.run_with_cache(clean, names_filter=lambda n: n.endswith("hook_resid_pre"))
    n_layers, n_pos = model.cfg.n_layers, clean.shape[1]
    out = torch.zeros(n_layers, n_pos, clean.shape[0])
    for layer in range(n_layers):
        name = f"blocks.{layer}.hook_resid_pre"
        for p in range(n_pos):
            def hook(act, hook, p=p, name=name):
                act[:, p] = cache[name][:, p]
                return act
            out[layer, p] = logit_diff(model.run_with_hooks(corrupt, fwd_hooks=[(name, hook)]), io, s, reduce=False)
    return out.mean(-1) if reduce else out


@torch.no_grad()
def patch_heads(model, clean: torch.Tensor, corrupt: torch.Tensor, io: torch.Tensor, s: torch.Tensor,
                position: int | None = None, reduce: bool = True) -> torch.Tensor:
    """Patch each attention head's output (hook_z) from clean into corrupted, at all positions or at one position.
    Returns the mean logit difference [n_layers, n_heads], or per prompt [n_layers, n_heads, batch]."""
    _, cache = model.run_with_cache(clean, names_filter=lambda n: n.endswith("attn.hook_z"))
    out = torch.zeros(model.cfg.n_layers, model.cfg.n_heads, clean.shape[0])
    sl = slice(None) if position is None else position
    for layer in range(model.cfg.n_layers):
        name = f"blocks.{layer}.attn.hook_z"
        for h in range(model.cfg.n_heads):
            def hook(act, hook, h=h, name=name):
                act[:, sl, h] = cache[name][:, sl, h]   # hook.name can be an alias
                return act
            out[layer, h] = logit_diff(model.run_with_hooks(corrupt, fwd_hooks=[(name, hook)]), io, s, reduce=False)
    return out.mean(-1) if reduce else out


@torch.no_grad()
def mean_ablate_heads(model, tokens: torch.Tensor, io: torch.Tensor, s: torch.Tensor,
                      heads: Iterable[tuple[int, int]], reference: torch.Tensor | None = None) -> torch.Tensor:
    """Replace each listed head's output with its mean over `reference` prompts (per position) and return per-prompt
    logit differences. `reference` defaults to `tokens` (same template, so positions line up)."""
    heads = list(heads)
    ref = tokens if reference is None else reference
    _, cache = model.run_with_cache(ref, names_filter=lambda n: n.endswith("attn.hook_z"))
    by_layer: dict[int, list[int]] = {}
    for layer, h in heads:
        by_layer.setdefault(layer, []).append(h)
    hooks = []
    for layer, hs in by_layer.items():
        name = f"blocks.{layer}.attn.hook_z"
        mean = cache[name].mean(0, keepdim=True)

        def hook(act, hook, hs=hs, mean=mean):
            act[:, :, hs] = mean[:, :, hs]
            return act
        hooks.append((name, hook))
    return logit_diff(model.run_with_hooks(tokens, fwd_hooks=hooks), io, s, reduce=False)


@torch.no_grad()
def logit_lens(model, tokens: torch.Tensor, io: torch.Tensor, s: torch.Tensor) -> dict[str, list[float]]:
    """Decode the residual stream at the last position after each layer with the model's own final LayerNorm and
    unembedding. Entry 0 is the embedding (before block 0); the last entry equals the model's output logits."""
    _, cache = model.run_with_cache(tokens)
    n = model.cfg.n_layers
    resids = [cache[f"blocks.{i}.hook_resid_pre"][:, -1:] for i in range(n)]
    resids.append(cache[f"blocks.{n - 1}.hook_resid_post"][:, -1:])
    out: dict[str, list[float]] = {"logit_diff": [], "p_io": [], "p_s": [], "io_rank": [], "frac_io_gt_s": []}
    for r in resids:
        logits = model.unembed(model.ln_final(r))  # [batch, 1, vocab]
        probs = logits[:, -1].softmax(-1)
        ld = logit_diff(logits, io, s, reduce=False)
        io_logit = logits[:, -1].gather(1, io[:, None])
        rank = (logits[:, -1] > io_logit).sum(1).float()
        out["logit_diff"].append(ld.mean().item())
        out["p_io"].append(probs.gather(1, io[:, None]).mean().item())
        out["p_s"].append(probs.gather(1, s[:, None]).mean().item())
        out["io_rank"].append(rank.median().item())
        out["frac_io_gt_s"].append((ld > 0).float().mean().item())
    return out


@torch.no_grad()
def end_attention(model, tokens: torch.Tensor, positions: dict[str, torch.Tensor],
                  heads: Iterable[tuple[int, int]]) -> dict[str, dict[str, float]]:
    """Mean attention weight from the final token to each named position (IO, S1, S2, ...) for each head."""
    _, cache = model.run_with_cache(tokens, names_filter=lambda n: n.endswith("attn.hook_pattern"))
    b = torch.arange(tokens.shape[0])
    out = {}
    for layer, h in heads:
        pat = cache[f"blocks.{layer}.attn.hook_pattern"][:, h, -1]  # [batch, key_pos]
        out[f"L{layer}H{h}"] = {role: pat[b, pos].mean().item() for role, pos in positions.items() if role != "END"}
    return out
