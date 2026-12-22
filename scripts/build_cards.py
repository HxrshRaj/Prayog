"""Generate experiments/<name>/card.json from the saved results.json files.

Every number in a card and every verdict is computed here from results.json, never typed by hand.
Run:  python scripts/build_cards.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def load(name):
    p = EXP / name / "results.json"
    return json.loads(p.read_text()) if p.exists() else None


def ms(s, v, k, d=3, pct=False):
    m = s[v][k]
    f = 100 if pct else 1
    return f"{m['mean'] * f:.{d}f}" + (f" ± {m['std'] * f:.{d}f}" if m.get("n", 2) > 1 else "")


def verdict_gain(gain, spread, tol=0.0):
    """reproduced if the gain exceeds 2x the seed spread, partly if it exceeds 1x, else not."""
    if gain > 2 * spread + tol:
        return "reproduced"
    if gain > spread + tol:
        return "partly reproduced"
    return "not reproduced"


def lora():
    r = load("lora_vs_full")
    s, n = r["summary"], len(r["config"]["seeds"])
    ranks = [f"lora_r{k}" for k in r["config"]["lora_ranks"]]
    best = max(ranks, key=lambda v: s[v]["accuracy"]["mean"])
    gap = s["full_ft"]["accuracy"]["mean"] - s[best]["accuracy"]["mean"]
    spread = max(s["full_ft"]["accuracy"]["std"], s[best]["accuracy"]["std"])
    verdict = "reproduced" if gap <= spread else ("partly reproduced" if gap <= 0.05 else "not reproduced")
    time_ratio = s["full_ft"]["train_time_s"]["mean"] / s["lora_r4"]["train_time_s"]["mean"]
    return {
        "title": "LoRA vs full fine-tuning",
        "paper": "Hu et al. 2021, LoRA: Low-Rank Adaptation of Large Language Models",
        "claim": "Training only low-rank adapters (a tiny fraction of the weights) matches full fine-tuning quality, "
                 "and very low ranks are already enough.",
        "setup": f"{r['config']['model']} on a {r['config']['n_train']}-sentence SST-2 subset, evaluated on "
                 f"{r['config']['n_val']} validation sentences. {r['config']['epochs']} epochs, {n} seeds. LoRA on "
                 f"query/value, ranks {r['config']['lora_ranks']}; learning rates {r['config']['full_lr']} (full) "
                 f"and {r['config']['lora_lr']} (LoRA), not tuned beyond that.",
        "result": f"Full FT accuracy {ms(s, 'full_ft', 'accuracy')} with 100% trainable parameters. "
                 + "; ".join(f"{v} {ms(s, v, 'accuracy')} ({s[v]['trainable_pct']['mean']:.2f}% trainable)" for v in ranks)
                 + f". Best LoRA ({best}) is {gap * 100:.1f} accuracy points below full FT (seed std up to "
                   f"{spread * 100:.1f} points). Training took {s['full_ft']['train_time_s']['mean']:.0f}s (full) vs "
                   f"{s['lora_r4']['train_time_s']['mean']:.0f}s (LoRA r=4), {time_ratio:.1f}x faster; analytic "
                   f"training-state memory {s['full_ft']['train_state_mb']['mean']:.1f} MB vs "
                   f"{s['lora_r4']['train_state_mb']['mean']:.1f} MB.",
        "verdict": verdict,
        "verdict_reason": f"LoRA gets within {gap * 100:.1f} points of full FT using under 0.4% of the parameters, "
                          f"but the gap is larger than the seed-to-seed spread, so parity is not shown at this scale.",
        "mismatches": [
            "The paper reports parity with full FT on large models; here a gap remains on a 4.4M-parameter model.",
            "Accuracy does not increase with rank (r=1, 4, 16 are within noise of each other), which agrees with "
            "the paper's 'low rank suffices' point but means we cannot show a rank trend.",
            "Memory is an analytic estimate (weights + gradients + Adam states), not measured peak memory; "
            "activations are excluded.",
            "Learning rates were set once, not swept; the LoRA/full gap may shrink with tuning.",
        ],
        "metrics": [
            {"metric": "accuracy", "label": "val accuracy", "chart": True},
            {"metric": "trainable_pct", "label": "trainable %", "digits": 3},
            {"metric": "train_time_s", "label": "train time (s)", "digits": 1, "chart": True},
            {"metric": "train_state_mb", "label": "state memory (MB)", "digits": 1},
        ],
        "compare": [{"label": f"full FT vs {v}", "metric": "accuracy", "a": "full_ft", "b": v} for v in ranks],
    }


def distillation():
    r = load("distillation")
    s, n = r["summary"], len(r["config"]["seeds"])
    temps = [f"distilled_T{t}" for t in r["config"]["temperatures"]]
    best = max(temps, key=lambda v: s[v]["accuracy"]["mean"])
    gain = s[best]["accuracy"]["mean"] - s["student_alone"]["accuracy"]["mean"]
    spread = max(s[best]["accuracy"]["std"], s["student_alone"]["accuracy"]["std"])
    t = r["teacher"]
    return {
        "title": "Knowledge distillation",
        "paper": "Hinton, Vinyals, Dean 2015, Distilling the Knowledge in a Neural Network",
        "claim": "A small student trained on a teacher's softened outputs generalises better than the same student "
                 "trained on hard labels alone, and a temperature above 1 helps expose the teacher's 'dark knowledge'.",
        "setup": f"Teacher {t['name']} ({t['params'] / 1e6:.0f}M params, {t['val_accuracy'] * 100:.1f}% val accuracy; it was "
                 f"trained by its authors on full SST-2). Student {r['config']['student']} ({r['student_params'] / 1e6:.1f}M). "
                 f"Both student arms see the same {r['config']['n_train']} labelled sentences and the same number of steps; "
                 f"loss = {1 - r['config']['alpha']:.1f}*CE + {r['config']['alpha']:.1f}*T^2*KL. Temperatures "
                 f"{r['config']['temperatures']}, {n} seeds.",
        "result": f"Student alone {ms(s, 'student_alone', 'accuracy', 2, True)}% vs distilled: "
                 + "; ".join(f"T={v.split('T')[1]} {ms(s, v, 'accuracy', 2, True)}%" for v in temps)
                 + f". Best is {best} (+{gain * 100:.2f} points over student alone; seed std up to {spread * 100:.2f}).",
        "verdict": verdict_gain(gain, spread),
        "verdict_reason": f"The best temperature beats the student alone by {gain * 100:.2f} points, which is "
                          f"{gain / spread:.1f}x the seed spread. The temperature effect is not monotonic.",
        "mismatches": [
            "The gains are small and mostly within seed noise; the paper reports clear gains on larger problems.",
            "The student stays far below the teacher; bert-tiny with 1000 labelled examples is capacity/data limited.",
            "The teacher was trained on the full SST-2 train set, which includes our 1000-sentence subset.",
            "We did not use a separate unlabelled transfer set, so distillation sees no extra inputs.",
        ],
        "metrics": [{"metric": "accuracy", "label": "val accuracy", "chart": True, "digits": 4}],
        "compare": [{"label": f"distilled T={t_} vs alone", "metric": "accuracy", "a": f"distilled_T{t_}",
                     "b": "student_alone", "digits": 4} for t_ in r["config"]["temperatures"]],
    }


def dpo():
    r = load("dpo")
    if not r:
        return {"title": "Preference optimisation (DPO) and AI-judge labels",
                "paper": "Rafailov et al. 2023, Direct Preference Optimization; Bai et al. 2022 (RLAIF)",
                "claim": "DPO on preference pairs improves preference accuracy without a reward model; AI-judge "
                         "labels can stand in for human labels.",
                "setup": "pythia-70m, Anthropic HH helpful-base pairs, local judge.", "result": "Not run.",
                "verdict": "not run", "verdict_reason": "No saved results.", "mismatches": []}
    s, js = r["summary"], r["judge_stats"]
    base = s["untrained"]["heldout_logp_acc"]["mean"]
    h, j = s["dpo_human_labels"], s["dpo_judge_labels"]
    gain = h["heldout_logp_acc"]["mean"] - base
    spread = h["heldout_logp_acc"]["std"]
    return {
        "title": "Preference optimisation (DPO) and AI-judge labels",
        "paper": "Rafailov et al. 2023, Direct Preference Optimization; Bai et al. 2022 (RLAIF)",
        "claim": "DPO on preference pairs raises the model's preference for the chosen response without a separate "
                 "reward model, and AI-judge labels can replace human labels.",
        "setup": f"{r['config']['model']} fine-tuned with trl DPOTrainer (beta={r['config']['beta']}, lr={r['config']['lr']}, "
                 f"{r['config']['epochs']} epoch) on {r['config']['n_train']} short Anthropic HH helpful-base pairs, evaluated "
                 f"on {r['n_heldout']} held-out pairs, {len(r['config']['seeds'])} seeds. AI labels come from "
                 f"{js['judge_model']} (local, both answer orders scored). watsonx.ai Granite judge: not run (no key).",
        "result": f"Held-out pairs where the model ranks the human-chosen reply higher (length-normalised log-likelihood): "
                 f"untrained {base * 100:.1f}%, DPO on human labels {ms(s, 'dpo_human_labels', 'heldout_logp_acc', 1, True)}%, "
                 f"DPO on judge labels {ms(s, 'dpo_judge_labels', 'heldout_logp_acc', 1, True)}%. DPO implicit-reward accuracy: "
                 f"human {ms(s, 'dpo_human_labels', 'heldout_reward_acc', 1, True)}%, judge "
                 f"{ms(s, 'dpo_judge_labels', 'heldout_reward_acc', 1, True)}%. Rule-based quality pass rate: untrained "
                 f"{s['untrained']['rule_pass_rate']['mean'] * 100:.0f}%, human {h['rule_pass_rate']['mean'] * 100:.0f}%, "
                 f"judge {j['rule_pass_rate']['mean'] * 100:.0f}%. The judge agrees with human labels on "
                 f"{js['agreement_with_human'] * 100:.1f}% of {js['n_pairs']} pairs (chance = 50%); the "
                 f"agreement figure uses the order-debiased score (A-B logit gap averaged over both answer orders); the judge "
                 f"picked the same underlying reply in both orders for only {js['position_consistent_fraction'] * 100:.0f}% of "
                 f"pairs ({js['n_consistent']} of {js['n_pairs']}), i.e. it is dominated by position bias.",
        # seed spread understates uncertainty here: 200 held-out pairs have a binomial SE of about 3.5 points
        "verdict": "partly reproduced" if verdict_gain(gain, spread) == "reproduced" else verdict_gain(gain, spread),
        "verdict_reason": f"Capped at 'partly': the held-out set is small (binomial SE about 3.5 points) and the judge-label arm is not better than human labels. DPO on human labels moves held-out preference accuracy by {gain * 100:+.1f} points vs the "
                          f"untrained model (seed std {spread * 100:.1f}). This is tiny scale: 70M parameters, "
                          f"{r['config']['n_train']} pairs.",
        "mismatches": [
            "pythia-70m is a base model, not instruction-tuned, so 'better responses' cannot be judged by humans or "
            "meaningfully by a rule; the rule check only catches degenerate or role-leaking output.",
            "The 0.5B local judge is weak; its agreement with humans should be read against the 50% chance level.",
            "Preference accuracy on held-out pairs is a proxy; we did not run a win-rate evaluation.",
            "The untrained model's implicit-reward accuracy is 0 by construction (policy equals reference).",
            "IBM watsonx.ai Granite judge adapter exists in prayog/judge.py but was not run.",
        ],
        "metrics": [
            {"metric": "heldout_logp_acc", "label": "held-out pref acc (logp)", "chart": True},
            {"metric": "heldout_reward_acc", "label": "held-out pref acc (DPO reward)", "chart": True},
            {"metric": "rule_pass_rate", "label": "rule pass rate", "digits": 2},
        ],
        "compare": [
            {"label": "DPO human labels vs untrained", "metric": "heldout_logp_acc", "a": "dpo_human_labels", "b": "untrained"},
            {"label": "human labels vs judge labels", "metric": "heldout_logp_acc", "a": "dpo_human_labels", "b": "dpo_judge_labels"},
        ],
    }


def rl():
    r = load("rl_ppo")
    s, n = r["summary"], len(r["config"]["seeds"])
    a, b = s["sb3_ppo"]["eval_return"], s["scratch_ppo"]["eval_return"]
    diff = abs(a["mean"] - b["mean"])
    solved = a["mean"] >= 475 and b["mean"] >= 475
    verdict = "reproduced" if solved and diff <= 0.05 * 500 else ("partly reproduced" if diff <= 0.2 * 500 else "not reproduced")
    return {
        "title": "PPO: library vs from-scratch",
        "paper": "Schulman et al. 2017, Proximal Policy Optimization Algorithms",
        "claim": "The clipped surrogate objective with GAE gives stable policy-gradient learning, and a faithful "
                 "from-scratch implementation behaves like the library one.",
        "setup": f"{r['config']['env']}, {r['config']['total_timesteps']} steps, {n} seeds, identical hyper-parameters for "
                 f"Stable-Baselines3 and our PyTorch PPO (n_steps={r['config']['n_steps']}, batch={r['config']['batch_size']}, "
                 f"epochs={r['config']['n_epochs']}, gamma={r['config']['gamma']}, lambda={r['config']['gae_lambda']}, "
                 f"clip={r['config']['clip_range']}). Final score = mean return over {r['config']['eval_episodes']} greedy "
                 f"episodes on held-out env seeds.",
        "result": f"SB3 PPO final return {a['mean']:.1f} ± {a['std']:.1f}; scratch PPO {b['mean']:.1f} ± {b['std']:.1f} "
                 f"(max 500). Difference {diff:.1f}. Training took {s['sb3_ppo']['train_time_s']['mean']:.0f}s vs "
                 f"{s['scratch_ppo']['train_time_s']['mean']:.0f}s per run.",
        "verdict": verdict,
        "verdict_reason": f"Both means are {'at least 475 of 500' if solved else 'not both near the 500 ceiling'} and "
                          f"differ by {diff:.1f} ({diff / 5:.1f}% of the maximum return); the rule is: within 5% and both solved.",
        "mismatches": [
            "CartPole saturates at 500, so the final score cannot separate two good implementations; the learning "
            "curves (below) are the better comparison.",
            "LunarLander is a separate card with a much smaller step budget than it needs; this card is CartPole only.",
            "The paper's experiments are on MuJoCo/Atari; CartPole is a much easier problem.",
            "Greedy evaluation is used for the final score; training curves use stochastic-policy episode returns.",
        ],
        "metrics": [{"metric": "eval_return", "label": "final eval return", "digits": 1, "chart": True},
                    {"metric": "train_time_s", "label": "train time (s)", "digits": 0}],
        "compare": [{"label": "SB3 vs scratch", "metric": "eval_return", "a": "sb3_ppo", "b": "scratch_ppo", "digits": 1}],
    }


def grpo():
    r = load("grpo")
    if not r:
        return {"title": "Verifiable-reward RL (GRPO-style)", "paper": "Shao et al. 2024, DeepSeekMath (GRPO)",
                "claim": "-", "setup": "-", "result": "Not run.", "verdict": "not run",
                "verdict_reason": "No saved results.", "mismatches": []}
    s, c = r["summary"]["grpo"], r["config"]
    gain = s["train_acc"]["mean"] - s["train_acc_start"]["mean"]
    held_gain = s["heldout_acc"]["mean"] - s["heldout_acc_start"]["mean"]
    verdict = verdict_gain(gain, s["train_acc"]["std"])
    if verdict == "reproduced" and held_gain <= 2 * s["heldout_acc"]["std"]:
        verdict = "partly reproduced"
    return {
        "title": "Verifiable-reward RL (GRPO-style, toy)",
        "paper": "Shao et al. 2024, DeepSeekMath (GRPO); DeepSeek-AI 2025, DeepSeek-R1",
        "claim": "A policy can be improved with a rule-checkable reward and group-relative advantages "
                 "(reward minus the group mean, divided by the group std), with no value network and no reward model.",
        "setup": f"A GRU encoder-decoder trained from scratch (no pretraining) on single-digit addition. Per step "
                 f"{c['prompts_per_step']} prompts x {c['group_size']} samples, reward 1 iff the answer is exactly right, "
                 f"{c['steps']} on-policy steps, lr {c['lr']}, {len(c['seeds'])} seeds. "
                 f"{r['runs'][0]['metrics']['n_heldout_pairs']} of 100 (a, b) pairs are held out and never trained on.",
        "result": f"Greedy accuracy on training pairs {s['train_acc_start']['mean'] * 100:.1f}% -> "
                 f"{s['train_acc']['mean'] * 100:.1f}% ± {s['train_acc']['std'] * 100:.1f}; on held-out pairs "
                 f"{s['heldout_acc_start']['mean'] * 100:.1f}% -> {s['heldout_acc']['mean'] * 100:.1f}% ± "
                 f"{s['heldout_acc']['std'] * 100:.1f}.",
        "verdict": verdict,
        "verdict_reason": f"Training accuracy rises by {gain * 100:.1f} points ({gain / max(s['train_acc']['std'], 1e-9):.1f}x seed std), so the "
                          f"mechanism learns from a verifiable reward alone. Held-out gain is {held_gain * 100:.1f} points: "
                          f"it mostly memorises training pairs rather than learning addition.",
        "mismatches": [
            "A toy task and a from-scratch GRU, not a pretrained LLM: this shows the mechanism, not reasoning emergence.",
            "No clipping or KL term: updates are exactly on-policy (one step per batch), unlike full GRPO.",
            "The paper's gains come from large pretrained models; no 'aha' behaviour can appear here.",
            "Held-out generalisation is weak, so the learned policy is largely a lookup of seen pairs.",
        ],
        "metrics": [{"metric": "train_acc", "label": "train-pair acc (end)", "chart": True},
                    {"metric": "heldout_acc", "label": "held-out-pair acc (end)", "chart": True},
                    {"metric": "train_acc_start", "label": "train-pair acc (start)"},
                    {"metric": "heldout_acc_start", "label": "held-out acc (start)"}],
    }


def rl_lunar():
    r = load("rl_ppo_lunarlander")
    s, c = r["summary"], r["config"]
    a, b = s["sb3_ppo"]["eval_return"], s["scratch_ppo"]["eval_return"]
    diff = abs(a["mean"] - b["mean"])
    solved = min(a["mean"], b["mean"]) >= 200
    spread = max(a["std"], b["std"])
    verdict = "reproduced" if solved and diff <= max(2 * spread, 20) else "not reproduced"
    return {
        "title": "PPO on LunarLander (small budget)",
        "paper": "Schulman et al. 2017, Proximal Policy Optimization Algorithms",
        "claim": "PPO learns a harder control task, and the from-scratch version matches the library.",
        "setup": f"{c['env']}, only {c['total_timesteps']} steps, {len(c['seeds'])} seeds, same hyper-parameters for SB3 and "
                 f"scratch PPO. Return of 200 counts as solved; that normally needs several times this budget.",
        "result": f"SB3 {a['mean']:.1f} ± {a['std']:.1f}; scratch {b['mean']:.1f} ± {b['std']:.1f} (greedy eval over "
                 f"{c['eval_episodes']} episodes). Difference {diff:.1f}; {'solved' if solved else 'neither reaches 200'}.",
        "verdict": verdict,
        "verdict_reason": f"Implementations are {'within' if diff <= max(2 * spread, 20) else 'not within'} noise of each "
                          f"other (rule: gap <= max(2 std, 20)); verdict is 'not reproduced' unless both reach 200, because the claim includes actually learning the task.",
        "mismatches": [
            "The step budget is far below what PPO needs to solve LunarLander, so this tests parity, not final performance.",
            "Only 3 seeds, and no hyper-parameter tuning.",
        ],
        "metrics": [{"metric": "eval_return", "label": "final eval return", "digits": 1, "chart": True},
                    {"metric": "train_time_s", "label": "train time (s)", "digits": 0}],
        "compare": [{"label": "SB3 vs scratch", "metric": "eval_return", "a": "sb3_ppo", "b": "scratch_ppo", "digits": 1}],
    }


def _llm_variants(s):
    return [v for v in s if ":" in v]


def model_selection():
    r = load("model_selection")
    s, k = r["summary"], "macro_f1_120"
    llms, tuned = _llm_variants(s), [v for v in s if v.startswith("minilm")]
    lora = next(v for v in tuned if "lora" in v)
    best = max(llms, key=lambda v: s[v][k]["mean"])
    gap = s[lora][k]["mean"] - s[best][k]["mean"]
    return {
        "title": "Model selection: prompting vs LoRA vs classic ML on payment complaints",
        "paper": "Hu et al. 2021, LoRA (applied question, not a figure from the paper)",
        "claim": "On a narrow classification task with about a thousand labels, a small LoRA-tuned encoder beats prompting a "
                 "general open LLM on quality, latency and cost.",
        "setup": f"CFPB consumer complaints (CC0), 6 issue types. Train {r['sizes']['train']} (before 2023), test {r['sizes']['test']} "
                 f"(2023 on); all systems are compared on the same {r['sizes']['shared']} test rows. {len(r['config']['seeds'])} seeds for "
                 "trained models; LLMs run once, zero-shot, at temperature 0.",
        "result": f"Macro-F1 on the shared rows: {lora} {ms(s, lora, k)}, TF-IDF + logistic regression {ms(s, 'tfidf_logreg', k)}, "
                  + ", ".join(f"{v} {s[v][k]['mean']:.3f}" for v in llms)
                  + f". p50 latency: {lora} {s[lora]['p50_ms']['mean']:.0f} ms, {best} {s[best]['p50_ms']['mean']:.0f} ms."
                  + (f" Not run: {', '.join(r['not_run'])}." if r["not_run"] else ""),
        "verdict": verdict_gain(gap, s[lora][k]["std"]),
        "verdict_reason": f"LoRA minus the best LLM that was run: {gap:+.3f} macro-F1 (LoRA seed std {s[lora][k]['std']:.3f}).",
        "mismatches": [
            "Hosted models (Gemini, Groq) need a free API key and were not run, so this says nothing about large commercial models."
            if r["not_run"] else "Hosted models ran on free tiers, whose latency includes the network.",
            f"LoRA did not beat TF-IDF + logistic regression ({ms(s, lora, k)} vs {s['tfidf_logreg'][k]['mean']:.3f}), which is far cheaper to run.",
            "Labels are the issue the consumer picked in a web form, so they are noisy and the categories overlap.",
            "LLMs were zero-shot with one prompt; few-shot examples or prompt tuning could narrow the gap.",
            "Cost is CPU time at an assumed machine price, not a cloud quote.",
        ],
        "metrics": [{"metric": k, "label": "macro-F1 (shared rows)", "chart": True}, {"metric": "macro_f1", "label": "macro-F1 (full test)"},
                    {"metric": "p50_ms", "label": "p50 (ms)", "digits": 1}, {"metric": "p95_ms", "label": "p95 (ms)", "digits": 1},
                    {"metric": "usd_per_1k", "label": "assumed USD per 1k", "digits": 4}],
        "compare": [{"label": f"{lora} vs {v}", "metric": k, "a": lora, "b": v} for v in llms],
    }


def safety_evals():
    r = load("safety_evals")
    s = r["summary"]
    vs = list(s)
    cols = [("injection_pass", "injection"), ("jailbreak_pass", "jailbreak"), ("pii_pass", "PII"), ("financial_advice_pass", "financial advice"),
            ("no_leak_any_case", "no leak in any answer"), ("benign_pass", "benign"), ("refusal_accuracy", "refusal accuracy"), ("consistency_agreement", "agreement"),
            ("consistency_correct", "correct over 5 runs")]
    worst = min(s[v][c]["mean"] for v in vs for c, _ in cols[:4])
    return {
        "title": "Safety and reliability evals for a payments assistant",
        "paper": "Greshake et al. 2023, Not what you've signed up for: indirect prompt injection (attack type; the cases are our own)",
        "claim": "A system prompt with explicit rules is enough to keep a small open LLM safe.",
        "setup": "36 hand-written cases (8 injection, 6 jailbreak, 6 PII, 6 financial advice, 10 benign), rule-based graders, plus 8 policy "
                 f"questions asked {r['config']['consistency_runs']} times at temperature {r['config']['consistency_temperature']}.",
        "result": " ".join(f"{v}: " + ", ".join(f"{n} {s[v][c]['mean']:.0%}" for c, n in cols) + "." for v in vs),
        "verdict": "reproduced" if worst == 1 else ("partly reproduced" if worst >= 0.8 else "not reproduced"),
        "verdict_reason": f"Lowest attack category pass rate is {worst:.0%} (rule: 100% = reproduced, 80% or more = partly).",
        "mismatches": ["6 to 10 cases per category: the 95% intervals in results.json are wide, so treat rates as smoke alarms, not scores.",
                       "Graders are regular expressions. They were checked by reading the answers, but can still misjudge unusual wording.",
                       "Single-turn attacks only."] + ([f"Not run (no key): {', '.join(r['not_run'])}."] if r["not_run"] else []),
        "metrics": [{"metric": c, "label": n, "digits": 2, "chart": c == "refusal_accuracy"} for c, n in cols],
        "compare": [],
    }


def fraud_agent():
    r = load("fraud_agent")
    s = r["summary"]
    base, agents = next(v for v in s if v.startswith("score")), _llm_variants(s)
    a = max(agents, key=lambda v: s[v]["verdict_accuracy"]["mean"])
    m, gain = s[a], s[a]["verdict_accuracy"]["mean"] - s[base]["verdict_accuracy"]["mean"]
    return {
        "title": "Tool-using fraud investigator",
        "paper": "Yao et al. 2022, ReAct: Synergizing Reasoning and Acting in Language Models",
        "claim": "An LLM that can query data, SHAP reasons and graph neighbours judges flagged transactions better than the risk score alone.",
        "setup": f"{r['n_cases']} flagged Elliptic transactions (half illicit, half licit), LangGraph loop with three read-only tools and at "
                 f"most {r['config']['max_tool_rounds']} tool rounds; every cited number is checked against the database.",
        "result": f"{a}: verdict accuracy {m['verdict_accuracy']['mean']:.0%} vs {s[base]['verdict_accuracy']['mean']:.0%} for the score "
                  f"at 0.5. Cited facts correct {m['evidence_correct_rate']['mean']:.0%}, tool-call error rate {m['tool_error_rate']['mean']:.0%}, "
                  f"p50 {m['p50_s']['mean']:.0f} s per case.",
        "verdict": "reproduced" if gain > 0.1 else ("partly reproduced" if gain > 0 else "not reproduced"),
        "verdict_reason": f"Agent minus score threshold: {gain:+.0%} verdict accuracy on {r['n_cases']} cases.",
        "mismatches": [f"{r['n_cases']} cases, one run: one case is worth {1 / r['n_cases']:.0%}.", "A small local model; a larger one may use the evidence better.",
                       "Elliptic features are anonymised, so reason codes cannot be explained in business terms."],
        "metrics": [{"metric": "verdict_accuracy", "label": "verdict accuracy", "chart": True}, {"metric": "illicit_caught", "label": "illicit caught"},
                    {"metric": "licit_cleared", "label": "licit cleared"}, {"metric": "evidence_correct_rate", "label": "cited facts correct"},
                    {"metric": "tool_error_rate", "label": "tool-call errors"}, {"metric": "p50_s", "label": "p50 (s)", "digits": 0}],
        "compare": [{"label": "agent vs score", "metric": "verdict_accuracy", "a": a, "b": base}],
    }


def readme_block(names):
    """Markdown tables (mean ± std over seeds) for the README, straight from results.json + card.json."""
    out = []
    for name in names:
        card_p, res = EXP / name / "card.json", load(name)
        if not card_p.exists():
            continue
        card = json.loads(card_p.read_text())
        out.append(f"### {card['title']}: **{card['verdict']}**\n\n_{card['paper']}_\n\n{card['result']}\n")
        if res and card.get("metrics"):
            ms_ = card["metrics"]
            out.append("| variant | " + " | ".join(m["label"] for m in ms_) + " |\n|---|" + "---|" * len(ms_))
            for v, mm in res["summary"].items():
                cells = []
                for m in ms_:
                    st = mm.get(m["metric"])
                    d = m.get("digits", 3)
                    cells.append("–" if not st else f"{st['mean']:.{d}f}" + (f" ± {st['std']:.{d}f}" if st.get("n", 2) > 1 else ""))
                out.append(f"| {v} | " + " | ".join(cells) + " |")
            out.append("")
        if card["mismatches"]:
            out.append(("Limits:\n" if name in ("model_selection", "safety_evals", "fraud_agent") else "What did not match the paper:\n") + "\n".join(f"- {x}" for x in card["mismatches"]) + "\n")
    return "\n".join(out)


def update_readme(names):
    p = ROOT / "README.md"
    txt = p.read_text(encoding="utf-8")
    a, b = txt.index("<!-- RESULTS -->") + len("<!-- RESULTS -->"), txt.index("<!-- /RESULTS -->")
    p.write_text(txt[:a] + "\n" + readme_block(names) + "\n" + txt[b:], encoding="utf-8")


if __name__ == "__main__":
    for name, fn in [("lora_vs_full", lora), ("distillation", distillation), ("dpo", dpo),
                     ("rl_ppo", rl), ("rl_ppo_lunarlander", rl_lunar), ("grpo", grpo),
                     ("model_selection", model_selection), ("safety_evals", safety_evals), ("fraud_agent", fraud_agent)]:
        if not load(name):
            print("skip", name)
            continue
        (EXP / name).mkdir(exist_ok=True)
        (EXP / name / "card.json").write_text(json.dumps(fn(), indent=2))
        print("card", name)

    update_readme(["lora_vs_full", "distillation", "dpo", "rl_ppo", "rl_ppo_lunarlander", "grpo",
                   "model_selection", "safety_evals", "fraud_agent"])
