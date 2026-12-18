"""FP32 vs INT8 dynamic quantization (torch.ao) of the repo's fine-tuned bert-tiny + LoRA(r=4) SST-2 model."""
from __future__ import annotations

import io
import statistics
import time
import warnings

import torch
from torch import nn


def load_finetuned(adapter_dir: str, base: str = "prajjwal1/bert-tiny"):
    """Load the saved LoRA adapter on its base model and merge it, giving a plain BERT classifier."""
    from peft import PeftModel
    from transformers import BertForSequenceClassification, BertTokenizerFast

    tok = BertTokenizerFast.from_pretrained(base)
    model = BertForSequenceClassification.from_pretrained(base, num_labels=2)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload().eval()
    return tok, model


def quantize_int8(model: nn.Module) -> nn.Module:
    """Dynamic INT8 quantization of every nn.Linear (weights int8, activations quantized on the fly)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8).eval()


def serialized_mb(model: nn.Module) -> float:
    """Size of the saved state_dict in MB (what you would ship)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 2**20


def linear_param_share(model: nn.Module) -> float:
    """Fraction of parameters that live in nn.Linear layers (the only ones dynamic quantization touches)."""
    total = sum(p.numel() for p in model.parameters())
    lin = sum(p.numel() for m in model.modules() if isinstance(m, nn.Linear) for p in m.parameters())
    return lin / total


@torch.no_grad()
def predict(model: nn.Module, ids: torch.Tensor, mask: torch.Tensor, bs: int = 256) -> torch.Tensor:
    return torch.cat([model(input_ids=ids[i:i + bs], attention_mask=mask[i:i + bs]).logits
                      for i in range(0, len(ids), bs)])


@torch.no_grad()
def latency_ms(model: nn.Module, ids: torch.Tensor, mask: torch.Tensor, batch_size: int,
               n_warmup: int = 5, n_iter: int = 50) -> dict[str, float]:
    """Median / p90 wall-clock latency of one forward pass on a fixed batch."""
    x, m = ids[:batch_size], mask[:batch_size]
    for _ in range(n_warmup):
        model(input_ids=x, attention_mask=m)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        model(input_ids=x, attention_mask=m)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {"median_ms": statistics.median(times), "p90_ms": times[int(0.9 * (len(times) - 1))]}
