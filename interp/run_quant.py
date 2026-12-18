"""FP32 vs INT8 dynamic quantization of the fine-tuned bert-tiny + LoRA(r=4) SST-2 model (models/lora_sst2).

python interp/run_quant.py           -> interp/results/quantization.json + interp/figures/quantization.png
python interp/run_quant.py --smoke   -> 32 validation sentences, few timing iterations, quantization.smoke.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from interp import quantize as Q  # noqa: E402
from prayog.common import env_info, set_seed  # noqa: E402
from prayog.data import load_sst2, tokenise  # noqa: E402

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--repeats", type=int, default=5, help="independent latency measurements per setting")
    args = ap.parse_args()
    set_seed(0)
    torch.set_grad_enabled(False)

    tok, fp32 = Q.load_finetuned(str(ROOT / "models" / "lora_sst2"))
    int8 = Q.quantize_int8(fp32)
    _, va = load_sst2(64, 32 if args.smoke else 872)       # the same 872-sentence SST-2 validation set
    ids, mask, y = tokenise(tok, va, 64)

    out = {"model": "prajjwal1/bert-tiny + LoRA r=4 (merged), models/lora_sst2", "env": env_info(),
           "n_val": len(y), "torch": torch.__version__, "variants": {}}
    preds = {}
    for name, m in (("fp32", fp32), ("int8_dynamic", int8)):
        logits = Q.predict(m, ids, mask)
        preds[name] = logits.argmax(-1)
        out["variants"][name] = {"accuracy": (preds[name] == y).float().mean().item(),
                                 "size_mb": Q.serialized_mb(m), "latency": {}}
    out["agreement"] = (preds["fp32"] == preds["int8_dynamic"]).float().mean().item()
    out["linear_param_share"] = Q.linear_param_share(fp32)

    n_iter = 5 if args.smoke else 100
    for threads in args.threads:
        torch.set_num_threads(threads)
        for bs in (1, 32):
            for name, m in (("fp32", fp32), ("int8_dynamic", int8)):
                runs = [Q.latency_ms(m, ids, mask, bs, n_iter=n_iter)["median_ms"]
                        for _ in range(1 if args.smoke else args.repeats)]
                t = torch.tensor(runs)
                out["variants"][name]["latency"][f"threads{threads}_bs{bs}"] = {
                    "median_ms_mean": t.mean().item(), "median_ms_std": t.std().item() if len(runs) > 1 else 0.0,
                    "repeats": len(runs), "iters_per_repeat": n_iter}
    print(json.dumps(out["variants"], indent=1), "\nagreement", out["agreement"])
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("quantization.smoke.json" if args.smoke else "quantization.json")).write_text(
        json.dumps(out, indent=1))
    if not args.smoke:
        plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    keys = list(out["variants"]["fp32"]["latency"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [2, 1]})
    for i, name in enumerate(("fp32", "int8_dynamic")):
        lat = out["variants"][name]["latency"]
        axes[0].bar(np.arange(len(keys)) + (i - 0.5) * 0.38, [lat[k]["median_ms_mean"] for k in keys], 0.38,
                    yerr=[lat[k]["median_ms_std"] for k in keys], label=name)
    axes[0].set_xticks(range(len(keys)), keys); axes[0].set_ylabel("median latency (ms)"); axes[0].legend()
    axes[0].set_title("CPU forward-pass latency (mean ± std over repeats)")
    axes[1].bar(["fp32", "int8"], [out["variants"][n]["size_mb"] for n in ("fp32", "int8_dynamic")],
                color=["C0", "C1"])
    axes[1].set_ylabel("state_dict size (MB)"); axes[1].set_title("Serialized size")
    fig.tight_layout(); (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "quantization.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"done in {time.perf_counter() - t0:.0f}s")
