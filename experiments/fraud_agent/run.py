"""Tool-using fraud investigator on 24 labelled cases. See docs/fraud_agent.md.

python experiments/fraud_agent/build_db.py && python experiments/fraud_agent/run.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.resolve().parents[1]
sys.path[:0] = [str(ROOT), str(HERE.resolve())]
from agent import build_agent, investigate, score  # noqa: E402
from tools import Tools  # noqa: E402

from prayog import evals  # noqa: E402
from prayog.common import experiment_cli, load_config, write_results  # noqa: E402
from prayog.llm import MissingKey, Reply, make_llm  # noqa: E402


class Scripted:
    """Offline model for --smoke and tests: calls each tool once, then writes a note from what it saw."""
    name = "scripted"

    def available(self):
        return True

    def chat(self, messages, tools=None, schema=None, **_):
        tx = int(messages[1]["content"].split()[-1].rstrip("."))
        got = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if schema:
            row, nb = got[0][0], got[2]
            return Reply(json.dumps({"note": "scripted", "verdict": "illicit" if row["risk_score"] >= 0.5 else "licit", "evidence": [
                {"fact": "risk_score", "value": row["risk_score"]}, {"fact": "n_neighbours", "value": nb["n_neighbours"]}]}), 1, 1, 0.001)
        plan = [{"name": "run_sql", "args": {"query": f"select * from transactions where tx_id={tx}"}},
                {"name": "get_reason_codes", "args": {"tx_id": tx}}, {"name": "get_neighbours", "args": {"tx_id": tx}}]
        return Reply("", 1, 1, 0.001, [plan[len(got)]] if len(got) < 3 else [])


def toy_db(folder: Path):
    """Six made-up transactions, so tests and CI need no download."""
    import pandas as pd
    from build_db import write_db
    tx = pd.DataFrame({"tx_id": [1, 2, 3, 4, 5, 6], "time_step": 35, "risk_score": [.93, .31, .8, .05, .02, .6], "flagged": [True, True, True, False, False, True],
                       "n_inputs": [1, 0, 0, 1, 1, 0], "n_outputs": [1, 1, 1, 0, 0, 0]})
    reasons = pd.DataFrame([{"tx_id": t, "rank": r, "feature": f"local_{r}", "value": 1.0 * r, "shap": 2.0 / r} for t in (1, 2, 3, 6) for r in (1, 2)])
    write_db(folder / "fraud.duckdb", tx, reasons, pd.DataFrame({"src_tx": [3, 1, 2], "dst_tx": [1, 4, 5]}))
    cases = [{"tx_id": 1, "label": "illicit", "risk_score": .93}, {"tx_id": 2, "label": "licit", "risk_score": .31}]
    (folder / "cases.json").write_text(json.dumps(cases))
    return folder


def run_cases(llm, data: Path, cfg: dict):
    tools, cases = Tools(data / "fraud.duckdb"), json.loads((data / "cases.json").read_text())
    agent, rows = build_agent(llm, tools, cfg["max_tool_rounds"], cfg["max_tokens"]), []
    try:
        for c in cases:
            st = investigate(agent, c["tx_id"])
            facts = tools.facts(c["tx_id"])
            rows.append({**c, **score(st, facts, c["label"]), "facts": facts, "result": st["result"],
                         "trace": [{k: t[k] for k in ("tool", "args", "ok")} | ({} if t["ok"] else {"output": t["output"]}) for t in st["trace"]]})
            r = rows[-1]
            print(len(rows), c["label"], c["risk_score"], "->", r["verdict"], f"evidence {r['evidence_correct']}/{r['evidence_n']}",
                  f"tools {r['tool_calls']} errors {r['tool_errors']} {r['seconds']:.0f}s", flush=True)
    finally:
        tools.close()
    return rows


def aggregate(rows):
    n_ev, n_tc = sum(r["evidence_n"] for r in rows), sum(r["tool_calls"] for r in rows)
    by = {k: [r["correct"] for r in rows if r["label"] == k] for k in ("illicit", "licit")}
    return {"verdict_accuracy": float(np.mean([r["correct"] for r in rows])),
            "illicit_caught": float(np.mean(by["illicit"])), "licit_cleared": float(np.mean(by["licit"])),
            "evidence_correct_rate": sum(r["evidence_correct"] for r in rows) / max(n_ev, 1),
            "notes_with_all_evidence_correct": float(np.mean([r["all_evidence_correct"] for r in rows])),
            "tool_error_rate": sum(r["tool_errors"] for r in rows) / max(n_tc, 1), "tool_calls_per_case": n_tc / len(rows),
            "used_all_three_tools": float(np.mean([r["used_all_three_tools"] for r in rows])),
            "prompt_tokens_per_case": float(np.mean([r["prompt_tokens"] for r in rows])),
            "output_tokens_per_case": float(np.mean([r["output_tokens"] for r in rows])),
            "p50_s": float(np.percentile([r["seconds"] for r in rows], 50)), "p95_s": float(np.percentile([r["seconds"] for r in rows], 95))}


def main():
    a = experiment_cli(__doc__)
    cfg = load_config(HERE, False)
    data = toy_db(Path(tempfile.mkdtemp())) if a.smoke else HERE / "data"
    cases = json.loads((data / "cases.json").read_text())
    runs, skipped = [], {}
    for thr in (0.5,):  # what the verdict would be without any agent
        ok = [(c["risk_score"] >= thr) == (c["label"] == "illicit") for c in cases]
        runs.append({"variant": f"score_threshold_{thr}", "seed": 0, "metrics": {"verdict_accuracy": float(np.mean(ok)),
                     "illicit_caught": float(np.mean([o for o, c in zip(ok, cases) if c["label"] == "illicit"])),
                     "licit_cleared": float(np.mean([o for o, c in zip(ok, cases) if c["label"] == "licit"]))}})
    for spec in ["scripted"] if a.smoke else cfg["llms"]:
        try:
            llm = Scripted() if a.smoke else make_llm(spec)
        except MissingKey as e:
            skipped[spec] = f"not run: {e}"
            continue
        if not llm.available():
            skipped[spec] = "not run: model not available locally"
            continue
        rows = run_cases(llm, data, cfg)
        m = aggregate(rows)
        runs.append({"variant": spec, "seed": 0, "metrics": m, "verdict_ci95": evals.wilson(sum(r["correct"] for r in rows), len(rows)), "cases": rows})
        print(spec, {k: round(v, 3) for k, v in m.items()})
    write_results(HERE, cfg, runs, {"not_run": skipped, "n_cases": len(cases)}, smoke=a.smoke)


if __name__ == "__main__":
    main()
