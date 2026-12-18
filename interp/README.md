# interp/ — mechanistic interpretability on Pythia-70M, and INT8 quantization

```bash
pip install -r requirements-interp.txt
python interp/run_interp.py      # ~20 min on a laptop CPU -> results/ioi.json, figures/*.png
python interp/run_quant.py       # ~6 min -> results/quantization.json, figures/quantization.png
python -m pytest interp/tests    # 10 tests; a tiny random Pythia-architecture model, no weight download
```

Every number below is copied from `results/ioi.json` and `results/quantization.json`.
TransformerLens 4 removed `HookedTransformer`; the code uses its replacement, `TransformerBridge`, with
`enable_compatibility_mode()` (LayerNorm folding, HookedTransformer hook names). See `model.py`.

## 1. Indirect object identification (IOI) on Pythia-70M

**Task** (after Wang et al. 2022). 200 prompts = 5 templates × 40 name pairs (36 single-token names), half ABBA,
half BABA order. Clean: *"When Mary and John went to the store, John gave a drink to"* → " Mary" (the indirect
object, IO). Corrupted: the second subject mention (S2) is replaced by the IO name, which flips the answer. Metric:
logit(IO) − logit(S) at the final token, with the clean IO and S in both runs.

### Headline: Pythia-70M does not do IOI (negative result)

| | value |
|---|---|
| Mean logit diff, clean prompts | −0.13 (std 1.50) |
| Mean logit diff, corrupted prompts | +0.10 |
| Clean prompts where logit(IO) > logit(S) | 42% (chance 50%) |
| Clean prompts where IO is the top-1 next token | 2% |

The model slightly *prefers the repeated name*, the wrong answer. Clean and corrupted runs differ by only −0.23
logits, so the usual normalised "fraction of performance restored", (patched − corrupt) / (clean − corrupt), divides
by almost zero and has the wrong sign (values like −9 or +3.7 appear in the JSON). All results below are therefore
reported as **raw changes in logit difference** relative to the corrupted run, not normalised restoration.

### What the patching does show

**Residual stream** (`figures/resid_patching.png`, `figures/resid_by_role.png`). Patching the clean residual
stream into the corrupted run, one (layer, position) at a time. Only two positions matter: S2 (layers 0-3) and the
final token (layers 4-5). Averaged over the 10 template/order groups (change in logit diff when patching `resid_pre` of
layers 0-5): at S2 −0.23, −0.21, −0.20, −0.32, +0.64, +0.02; at the final token 0.00, +0.01, −0.03, +0.15, −0.88,
−0.19. (For reference, a full clean run is −0.23 from the corrupted run.) So the S2 position carries the difference
up to layer 3 and stops mattering by layer 5, while the final position starts mattering from the input to layer 4:
the information that distinguishes the prompts is **moved from the S2 token to the final token by layers 3-4**,
which is where IOI's "S-inhibition"/"name mover" stage sits in GPT-2 small. IO and S1 positions have no effect,
as expected, since they are identical in clean and corrupted prompts.

![resid](figures/resid_patching.png)

**Attention heads** (`figures/head_patching.png`). Patching each head's output (`hook_z`) at all positions; the effect
at the final position alone is nearly identical, so these heads act at END:

| Head | Δ logit diff (all positions) | 95% bootstrap CI | Mean attention END → S2 | END → IO |
|---|---|---|---|---|
| L4H1 | **+2.09** | [+2.01, +2.17] | 0.92 | 0.01 |
| L3H3 | −0.84 | [−0.90, −0.78] | 0.06 | 0.11 |
| L4H6 | −0.83 | [−0.94, −0.72] | 0.61 | 0.26 |
| L4H7 | −0.19 | [−0.23, −0.14] | 0.20 | 0.14 |
| L2H7 | +0.16 | [+0.13, +0.20] | 0.13 | 0.00 |

![heads](figures/head_patching.png) ![attention](figures/end_attention.png)

- **L4H1 behaves like a copy-suppression / S-inhibition head**: it attends almost only to S2 (92%) and its clean
  output raises logit(IO) − logit(S), i.e. it pushes *down* the name it attends to.
- **L4H6 (and L3H3, L4H7) push the other way**, towards the repeated name. L4H6 attends mostly to S2 too.
- L4H5 also attends strongly to S2 (0.74) but patching it has little effect.

So Pythia-70M has heads that find the repeated name and move information about it to the final token, but heads
that *suppress* it and heads that *copy* it roughly cancel, and the net behaviour is no better than chance. That is
a plausible story for why a 70M model fails a task that GPT-2 small (124M) solves, but it is a hypothesis built on
patching effects, not a verified circuit.

**Ablation check.** Mean-ablating the three largest-effect heads together (L4H1, L3H3, L4H6) moves the clean logit diff
from −0.13 to −0.27 (IO wins on 41.5% of prompts); 20 random 3-head ablations give −0.13 on average (worst −0.20).
Because the three heads have opposite signs, ablating them together mostly cancels. A sign-separated ablation was not
run.

**Logit lens** (`figures/logit_lens.png`). Decoding the final-token residual stream after each layer with the model's
own final LayerNorm and unembedding: the median rank of the IO token goes 15,883 (embedding) → 6,899 → 5,652 → 8,502
→ 2,009 → 288 → **13** (output), so the names only become plausible next tokens in layers 4-5. The logit diff
is most negative after layer 3 (−3.25), i.e. mid-network the residual stream favours the repeated name, and layers
4-5 pull it back to about zero. Probabilities stay small: p(IO) = 0.018, p(S) = 0.013 at the output.

![lens](figures/logit_lens.png)

## 2. FP32 vs INT8 dynamic quantization (`torch.ao`)

The fine-tuned model is the repo's own `models/lora_sst2` (bert-tiny + LoRA r=4, saved by `lora_vs_full`), with the
adapter merged. `torch.ao.quantization.quantize_dynamic` on every `nn.Linear`, `qint8`. Evaluated on all 872 SST-2
validation sentences (max length 64). Latency is the median of 100 forward passes, repeated 5 times (mean ± std of the
medians), on an otherwise idle laptop CPU, torch 2.16.0.

| | FP32 | INT8 dynamic |
|---|---|---|
| Accuracy (872 sentences) | 0.7557 | 0.7557 |
| Predictions that agree with FP32 | — | 98.6% |
| state_dict size | 16.75 MB | 15.58 MB (−7%) |
| Latency, 1 thread, batch 1 | 12.5 ± 1.6 ms | 14.2 ± 0.4 ms |
| Latency, 1 thread, batch 32 | 195 ± 7 ms | 199 ± 6 ms |
| Latency, 4 threads, batch 1 | 8.8 ± 0.4 ms | 15.5 ± 1.6 ms |
| Latency, 4 threads, batch 32 | 64.5 ± 1.1 ms | 73.9 ± 1.8 ms |

The FP32 accuracy equals the saved `lora_r4` seed-0 result in `experiments/lora_vs_full/results.json` (0.7557), so the
reload and merge are correct.

**Quantization does not help this model (negative result).** Only 9.4% of bert-tiny's 4.4M parameters are in
`nn.Linear` layers; the rest is the 30,522 × 128 token embedding, which dynamic quantization leaves in FP32. So the file
shrinks by 7%, not the ~4x seen on larger BERTs, and with 128-dimensional layers the int8 matmuls are too small to
pay for the quantize/dequantize overhead: INT8 is equal or slower in every setting, and much slower with 4 threads.
Accuracy is unchanged (12 of 872 predictions flip, in both directions). Embedding quantization or a larger model would
be needed to see the expected gains.

![quant](figures/quantization.png)

## Known limitations
- One model (Pythia-70M), one task family (IOI, 5 templates), 200 prompts, one prompt-sampling seed. No
  factual-recall prompt set was run.
- Head patching patches each head's output at all positions (or at END); path patching (which head feeds which) was not
  done, so the S-inhibition / copying roles are inferred from patching sign and attention, not traced.
- Bootstrap CIs resample prompts only; they do not cover template choice or name sampling.
- The logit lens uses the final LayerNorm on intermediate layers (standard, but not a tuned lens).
- `torch.ao.quantization.quantize_dynamic` is deprecated in torch 2.16 (it still runs); latency numbers come from one
  Windows laptop and will differ on other CPUs.
