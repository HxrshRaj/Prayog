"""IOI circuit analysis on Pythia-70M: activation patching, logit lens, attention, head ablation.

python interp/run_interp.py            -> interp/results/ioi.json + interp/figures/*.png
python interp/run_interp.py --smoke    -> 1 template, 4 prompts, writes ioi.smoke.json only (no figures)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from interp import patching as P  # noqa: E402
from interp.prompts import NAMES, TEMPLATES, build_prompts, single_token_names, tokenize  # noqa: E402
from prayog.common import env_info, set_seed  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"


def bootstrap_ci(patched: np.ndarray, corrupt: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """95% CI of the mean change in logit difference (patched - corrupted), resampling prompts."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(corrupt), len(corrupt))
        vals.append(patched[i].mean() - corrupt[i].mean())
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def role_labels(model, batch) -> list[str]:
    toks = model.to_str_tokens(batch.clean_tokens[0])
    lab = [t.replace("\n", "\\n") for t in toks]
    for role in ("IO", "S1", "S2"):
        lab[int(batch.positions[role][0])] = role
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--n-per-template", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)
    torch.set_grad_enabled(False)
    t0 = time.perf_counter()

    from interp.model import load
    model = load(args.model)
    names = single_token_names(NAMES, lambda s: model.to_tokens(s, prepend_bos=False).shape[1])
    templates = TEMPLATES[:1] if args.smoke else TEMPLATES
    n_per = 4 if args.smoke else args.n_per_template
    prompts = build_prompts(names, n_per, seed=args.seed, templates=templates)
    batches = tokenize(model, prompts)
    L, H = model.cfg.n_layers, model.cfg.n_heads

    # ---- baselines --------------------------------------------------------------------------------------------
    clean_ld, corr_ld, top1 = [], [], []
    for b in batches:
        c, k = P.baseline_logit_diffs(model, b.clean_tokens, b.corrupt_tokens, b.io_ids, b.s_ids)
        clean_ld.append(c); corr_ld.append(k)
        top1.append(model(b.clean_tokens)[:, -1].argmax(-1) == b.io_ids)
    clean_ld, corr_ld, top1 = torch.cat(clean_ld).numpy(), torch.cat(corr_ld).numpy(), torch.cat(top1).numpy()
    cm, km = float(clean_ld.mean()), float(corr_ld.mean())
    baseline = {"n_prompts": len(clean_ld), "n_names": len(names), "clean_logit_diff_mean": cm,
                "clean_logit_diff_std": float(clean_ld.std()), "corrupt_logit_diff_mean": km,
                "frac_clean_io_beats_s": float((clean_ld > 0).mean()),
                "frac_clean_io_is_top1": float(top1.mean()),
                "frac_corrupt_s_beats_io": float((corr_ld < 0).mean()),
                "clean_minus_corrupt": cm - km,
                # normalised restoration (patched - corrupt) / (clean - corrupt) is only meaningful when the model
                # actually separates clean from corrupted prompts
                "normalisation_meaningful": bool(cm - km > 0.5)}
    print(json.dumps(baseline, indent=1), flush=True)

    # ---- residual-stream patching (per group, positions line up within a group) ---------------------------------
    resid_groups, role_curve = [], {r: np.zeros(L) for r in ("IO", "S1", "S2", "END")}
    for b in batches:
        raw = P.patch_resid_pre(model, b.clean_tokens, b.corrupt_tokens, b.io_ids, b.s_ids, reduce=False)
        c, k = P.baseline_logit_diffs(model, b.clean_tokens, b.corrupt_tokens, b.io_ids, b.s_ids)
        delta = raw.mean(-1) - k.mean()                  # change in logit diff vs the corrupted run
        norm = P.normalise(raw.mean(-1), c.mean().item(), k.mean().item())
        resid_groups.append({"template": b.template, "order": b.order, "tokens": role_labels(model, b),
                             "delta_logit_diff": delta.tolist(), "restoration": norm.tolist(),
                             "clean_minus_corrupt": (c.mean() - k.mean()).item()})
        for role in role_curve:
            role_curve[role] += delta[:, int(b.positions[role][0])].numpy() / len(batches)
    print("resid delta logit diff by layer:", {r: np.round(v, 2).tolist() for r, v in role_curve.items()}, flush=True)

    # ---- head patching (all positions, and END only) -----------------------------------------------------------
    heads_all = torch.cat([P.patch_heads(model, b.clean_tokens, b.corrupt_tokens, b.io_ids, b.s_ids, reduce=False)
                           for b in batches], dim=-1).numpy()          # [L, H, N]
    heads_end = torch.cat([P.patch_heads(model, b.clean_tokens, b.corrupt_tokens, b.io_ids, b.s_ids,
                                         position=-1, reduce=False) for b in batches], dim=-1).numpy()
    norm_all = (heads_all.mean(-1) - km) / (cm - km)
    norm_end = (heads_end.mean(-1) - km) / (cm - km)
    delta_all, delta_end = heads_all.mean(-1) - km, heads_end.mean(-1) - km
    order = np.argsort(-np.abs(delta_all), axis=None)          # largest effect in either direction
    ranked = [(int(i // H), int(i % H)) for i in order]
    top = ranked[:5]
    head_table = [{"head": f"L{l}H{h}", "delta_all_pos": float(delta_all[l, h]),
                   "ci95_delta_all_pos": bootstrap_ci(heads_all[l, h], corr_ld),
                   "delta_end_only": float(delta_end[l, h]),
                   "normalised_all_pos": float(norm_all[l, h])} for l, h in top]
    print("top heads:", head_table, flush=True)

    # ---- mean-ablation of the top-3 heads vs random 3-head sets ------------------------------------------------
    def ablate(heads):
        return torch.cat([P.mean_ablate_heads(model, b.clean_tokens, b.io_ids, b.s_ids, heads)
                          for b in batches]).numpy()
    top3 = ranked[:3]
    abl_top = ablate(top3)
    rng = random.Random(args.seed)
    all_heads = [(l, h) for l in range(L) for h in range(H)]
    rand_means = [float(ablate(rng.sample([x for x in all_heads if x not in top3], 3)).mean())
                  for _ in range(3 if args.smoke else 20)]
    ablation = {"heads": [f"L{l}H{h}" for l, h in top3], "clean_logit_diff": cm,
                "ablated_logit_diff": float(abl_top.mean()),
                "frac_io_beats_s_after_ablation": float((abl_top > 0).mean()),
                "random_3head_ablation_logit_diff_mean": float(np.mean(rand_means)),
                "random_3head_ablation_logit_diff_min": float(np.min(rand_means)),
                "n_random_sets": len(rand_means)}
    print("ablation:", ablation, flush=True)

    # ---- logit lens (clean prompts) ------------------------------------------------------------------------------
    lens_parts = [P.logit_lens(model, b.clean_tokens, b.io_ids, b.s_ids) for b in batches]
    weights = np.array([len(b.prompts) for b in batches], dtype=float) / sum(len(b.prompts) for b in batches)
    lens = {k: [float(np.sum([w * part[k][i] for w, part in zip(weights, lens_parts)]))
                for i in range(L + 1)] for k in lens_parts[0]}
    lens["layer_labels"] = ["embed"] + [f"after L{i}" for i in range(L)]
    print("logit lens:", {k: np.round(v, 3).tolist() for k, v in lens.items() if k != "layer_labels"}, flush=True)

    # ---- attention from END for the heads that matter ------------------------------------------------------------
    att = {}
    for b in batches:
        part = P.end_attention(model, b.clean_tokens, b.positions, all_heads)
        for k, v in part.items():
            for role, x in v.items():
                att.setdefault(k, {}).setdefault(role, 0.0)
                att[k][role] += x / len(batches)
    s2_heads = sorted(att, key=lambda k: -att[k]["S2"])[:3]
    att_heads = top + [(int(k[1]), int(k[3])) for k in s2_heads if (int(k[1]), int(k[3])) not in top]
    print("END attention (patching-relevant + S2-attending heads):",
          {f"L{l}H{h}": att[f"L{l}H{h}"] for l, h in att_heads}, flush=True)

    out = {"model": args.model, "config": {"n_per_template": n_per, "templates": templates, "seed": args.seed,
                                           "names": names},
           "env": env_info(), "runtime_s": time.perf_counter() - t0, "baseline": baseline,
           "resid_patching": {"by_role_and_layer": {r: v.tolist() for r, v in role_curve.items()},
                              "groups": resid_groups},
           "head_patching": {"delta_all_positions": delta_all.tolist(), "delta_end_only": delta_end.tolist(),
                             "normalised_all_positions": norm_all.tolist(), "top_heads_by_abs_delta": head_table,
                             "heads_attending_most_to_S2": s2_heads},
           "ablation": ablation, "logit_lens": lens, "end_attention_all_heads": att,
           "end_attention_shown": [f"L{l}H{h}" for l, h in att_heads]}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("ioi.smoke.json" if args.smoke else "ioi.json")).write_text(json.dumps(out, indent=1))
    if not args.smoke:
        figures(model, batches, out, att_heads[:3])
    print(f"done in {time.perf_counter() - t0:.0f}s")


def figures(model, batches, out, show_heads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    L = model.cfg.n_layers

    g = out["resid_patching"]["groups"][0]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    a = np.array(g["delta_logit_diff"]); m = max(abs(a).max(), 1e-6)
    im = ax.imshow(a, cmap="RdBu", vmin=-m, vmax=m, aspect="auto")
    ax.set_xticks(range(len(g["tokens"])), g["tokens"], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(L), [f"L{i}" for i in range(L)])
    ax.set_title(f"Residual-stream patching (clean -> corrupted), template {g['template']} {g['order']}\n"
                 "change in logit(IO) - logit(S) vs corrupted run")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(FIG / "resid_patching.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for role, v in out["resid_patching"]["by_role_and_layer"].items():
        ax.plot(range(L), v, marker="o", label=role)
    ax.set_xlabel("layer (resid_pre)"); ax.set_ylabel("change in logit diff"); ax.axhline(0, color="grey", lw=0.5)
    ax.set_title("Resid patching by token role\n(mean over 10 template/order groups)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "resid_by_role.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, title in zip(axes, ("delta_all_positions", "delta_end_only"),
                              ("all positions", "END position only")):
        a = np.array(out["head_patching"][key]); m = max(abs(a).max(), 1e-6)
        im = ax.imshow(a, cmap="RdBu", vmin=-m, vmax=m)
        ax.set_xlabel("head"); ax.set_ylabel("layer"); ax.set_title(f"Head patching, {title}\n(change in logit diff)",
                                                                    fontsize=9)
        fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(FIG / "head_patching.png", dpi=130); plt.close(fig)

    lens = out["logit_lens"]
    fig, ax1 = plt.subplots(figsize=(5.5, 3.2))
    ax1.plot(lens["layer_labels"], lens["logit_diff"], marker="o", color="C0", label="logit(IO) - logit(S)")
    ax1.set_ylabel("logit diff", color="C0"); ax1.axhline(0, color="grey", lw=0.5)
    ax2 = ax1.twinx()
    ax2.plot(lens["layer_labels"], lens["p_io"], marker="s", color="C1", label="p(IO)")
    ax2.plot(lens["layer_labels"], lens["p_s"], marker="^", color="C2", label="p(S)")
    ax2.set_ylabel("probability"); ax2.legend(loc="upper left", fontsize=8)
    ax1.set_title("Logit lens at the final token (clean prompts)")
    plt.setp(ax1.get_xticklabels(), rotation=30); fig.tight_layout()
    fig.savefig(FIG / "logit_lens.png", dpi=130); plt.close(fig)

    b = batches[0]
    _, cache = model.run_with_cache(b.clean_tokens[:1], names_filter=lambda n: n.endswith("hook_pattern"))
    labels = role_labels(model, b)
    fig, axes = plt.subplots(1, len(show_heads), figsize=(5 * len(show_heads), 4.6))
    for ax, (l, h) in zip(np.atleast_1d(axes), show_heads):
        ax.imshow(cache[f"blocks.{l}.attn.hook_pattern"][0, h].numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_title(f"L{l}H{h} attention (query rows, key cols)")
    fig.tight_layout(); fig.savefig(FIG / "attention_patterns.png", dpi=120); plt.close(fig)

    att = out["end_attention_all_heads"]
    names = out["end_attention_shown"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.27
    for i, role in enumerate(("IO", "S1", "S2")):
        ax.bar(np.arange(len(names)) + (i - 1) * w, [att[n][role] for n in names], w, label=role)
    ax.set_xticks(range(len(names)), names); ax.set_ylabel("mean attention from END")
    ax.set_title("Where the final token attends (clean prompts)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "end_attention.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
