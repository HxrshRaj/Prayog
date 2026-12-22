"""Prompting vs fine-tuning vs model choice on payment-complaint triage. See docs/model_selection.md.

python experiments/model_selection/download.py && python experiments/model_selection/run.py
--part trained|llm runs one half; results are merged into results.json.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prayog import evals  # noqa: E402
from prayog.common import load_config, write_results  # noqa: E402
from prayog.llm import MissingKey, make_llm  # noqa: E402

HERE = Path(__file__).parent
LABELS = ["purchase_dispute", "fees_or_interest", "closing_account", "getting_card", "payment_problem", "fraud_or_scam"]
PROMPT = """Classify the customer complaint into exactly one category.

purchase_dispute: a charge or purchase on the statement is wrong, unrecognised or disputed with a merchant
fees_or_interest: unexpected or unfair fees or interest
closing_account: the company closed the account, or the customer cannot close it
getting_card: applying for a card, being declined, or a card opened without consent
payment_problem: trouble making or posting a payment to the account
fraud_or_scam: money was sent or lost to a scammer

Reply with the category name only.

Complaint: {text}

Category:"""


def fake_rows(cfg):
    """Tiny made-up rows for --smoke, so CI needs no download."""
    return [{"label": lab, "text": f"{lab.replace('_', ' ')} example number {i}, please help me with this", "split": s, "k": i + 1}
            for s, n in (("train", cfg["n_train_per_class"]), ("test", cfg["n_test_per_class"])) for i in range(n) for lab in LABELS]


def metrics_for(y, pred, small):
    return {"accuracy": float(np.mean([a == b for a, b in zip(y, pred)])), "macro_f1": evals.macro_f1(y, pred, LABELS),
            "accuracy_120": float(np.mean([y[i] == pred[i] for i in small])),
            "macro_f1_120": evals.macro_f1([y[i] for i in small], [pred[i] for i in small], LABELS)}


def cost(seconds, cfg):
    return float(np.mean(seconds)) * 1000 / 3600 * cfg["machine_usd_per_hour"]


def trained(cfg, train, test, small):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    import torch
    from transformers import BertTokenizerFast
    y = [r["label"] for r in test]
    runs = []
    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(C=10, max_iter=2000))
    t0 = time.perf_counter()
    m.fit([r["text"] for r in train], [r["label"] for r in train])
    fit_s, lat = time.perf_counter() - t0, []
    for r in test[:120]:
        t0 = time.perf_counter()
        m.predict([r["text"]])
        lat.append(time.perf_counter() - t0)
    runs.append({"variant": "tfidf_logreg", "seed": 0, "metrics": {**metrics_for(y, list(m.predict([r["text"] for r in test])), small),
                 **evals.percentiles(lat), "usd_per_1k": cost(lat, cfg), "train_time_s": fit_s}})
    spec = importlib.util.spec_from_file_location("lora_run", ROOT / "experiments" / "lora_vs_full" / "run.py")
    lora = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lora)  # the repo's existing LoRA / full fine-tuning loop
    tok = BertTokenizerFast.from_pretrained(cfg["encoder"])

    def enc(rows):
        e = tok([r["text"] for r in rows], truncation=True, padding="max_length", max_length=cfg["max_len"], return_tensors="pt")
        return e["input_ids"], e["attention_mask"], torch.tensor([LABELS.index(r["label"]) for r in rows])
    data = (enc(train), enc(test))
    for seed in cfg["seeds"]:
        for kind, rank in [("lora", r) for r in cfg["lora_ranks"]] + ([("full", 0)] if cfg["full_finetune"] else []):
            model, tm = lora.train_one(cfg, kind, rank, seed, data, cfg["encoder"], num_labels=len(LABELS))
            pred = [LABELS[i] for i in lora.predict_logits(model, data[1][0], data[1][1], 64).argmax(-1).tolist()]
            lat = []
            with torch.no_grad():
                for r in test[:120]:
                    t0 = time.perf_counter()
                    model(**{k: v for k, v in tok(r["text"], truncation=True, max_length=cfg["max_len"], return_tensors="pt").items()
                             if k != "token_type_ids"})
                    lat.append(time.perf_counter() - t0)
            name = f"minilm_lora_r{rank}" if kind == "lora" else "minilm_full_ft"
            mt = {**metrics_for(y, pred, small), **evals.percentiles(lat), "usd_per_1k": cost(lat, cfg),
                  "train_time_s": tm["train_time_s"], "trainable_pct": tm["trainable_pct"]}
            print(name, seed, {k: round(v, 3) for k, v in mt.items()}, flush=True)
            runs.append({"variant": name, "seed": seed, "metrics": mt})
    return runs


def prompted(cfg, rows):
    runs, skipped = [], {}
    y = [r["label"] for r in rows]
    for spec in cfg["llms"]:
        try:
            llm = make_llm(spec)
        except MissingKey as e:
            skipped[spec] = f"not run: {e}"
            continue
        if not llm.available():
            skipped[spec] = "not run: model not available locally"
            continue
        pred, lat, pt, ot = [], [], 0, 0
        for i, r in enumerate(rows):
            a = llm.chat([{"role": "user", "content": PROMPT.format(text=r["text"])}], max_tokens=12)
            pred.append(evals.parse_label(a.text, LABELS) or "invalid")
            lat.append(a.latency_s)
            pt, ot = pt + a.prompt_tokens, ot + a.output_tokens
            if i % 20 == 19:
                print(spec, i + 1, round(float(np.mean([p == q for p, q in zip(pred, y)])), 3), flush=True)
        mt = {"accuracy_120": float(np.mean([p == q for p, q in zip(pred, y)])), "macro_f1_120": evals.macro_f1(y, pred, LABELS),
              "invalid_rate": pred.count("invalid") / len(pred), **evals.percentiles(lat),
              "prompt_tokens_per_request": pt / len(rows), "output_tokens_per_request": ot / len(rows)}
        if spec.startswith("ollama"):
            mt["usd_per_1k"] = cost(lat, cfg)
        runs.append({"variant": spec, "seed": 0, "metrics": mt, "predictions": pred,
                     "macro_f1_120_ci95": evals.bootstrap_ci(lambda a, b: evals.macro_f1(a, b, LABELS), y, pred)})
        print(spec, {k: round(v, 3) for k, v in mt.items()}, flush=True)
    return runs, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--part", choices=["all", "trained", "llm"], default="all")
    a = ap.parse_args()
    cfg = load_config(HERE, a.smoke)
    rows = fake_rows(cfg) if a.smoke else json.loads((HERE / "data" / "complaints.json").read_text(encoding="utf-8"))
    for r in rows:
        r["text"] = " ".join(r["text"].split())[: cfg["max_chars"]]
    train = [r for r in rows if r["split"] == "train" and r["k"] <= cfg["n_train_per_class"]]
    test = [r for r in rows if r["split"] == "test" and r["k"] <= cfg["n_test_per_class"]]
    small = [i for i, r in enumerate(test) if r["k"] <= cfg["n_llm_per_class"]]
    old = json.loads((HERE / "results.json").read_text()) if (HERE / "results.json").exists() and not a.smoke else {"runs": []}
    keep_llm = [r for r in old["runs"] if ":" in r["variant"]]
    keep_tr = [r for r in old["runs"] if ":" not in r["variant"]]
    skipped = old.get("not_run", {})
    if a.part in ("all", "trained"):
        keep_tr = trained(cfg, train, test, small)
    if a.part in ("all", "llm"):
        new, skipped = prompted(cfg, [test[i] for i in small])
        keep_llm = new + [r for r in keep_llm if r["variant"] not in {n["variant"] for n in new}]
        skipped = {k: v for k, v in skipped.items() if k not in {r["variant"] for r in keep_llm}}
    write_results(HERE, cfg, keep_tr + keep_llm, {"not_run": skipped, "sizes": {"train": len(train), "test": len(test), "shared": len(small)}},
                  smoke=a.smoke)
    print("not run:", skipped)


if __name__ == "__main__":
    main()
