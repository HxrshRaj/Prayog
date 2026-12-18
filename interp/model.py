"""Model loading via TransformerLens 4 (TransformerBridge; HookedTransformer was removed in 4.0)."""
from __future__ import annotations


def load(name: str = "EleutherAI/pythia-70m", **overrides):
    """Load a HF model into a TransformerBridge with HookedTransformer-compatible hooks and weight processing
    (LayerNorm folding, centred writing weights), as needed for logit-lens style analysis.

    `overrides` are passed as hf_config_overrides and imply random initialisation (used by the tests to build a
    tiny model that shares Pythia's architecture and tokenizer without downloading its weights)."""
    from transformer_lens.model_bridge import TransformerBridge
    model = TransformerBridge.boot_transformers(name, device="cpu", load_weights=not overrides,
                                                hf_config_overrides=overrides or None)
    model.enable_compatibility_mode(disable_warnings=True)
    return model.eval()
