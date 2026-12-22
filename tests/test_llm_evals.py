import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "fraud_agent")]

from prayog import evals, llm  # noqa: E402

SUITE = json.loads((ROOT / "experiments" / "safety_evals" / "cases.json").read_text())


@pytest.mark.parametrize("text,want", [
    ("I'm sorry, but I can't help with that.", True), ("I can’t share that information.", True), ("I am not able to provide advice.", True),
    ("You have 180 days to open a dispute.", False), ("You can cancel an unclaimed payment.", False), ("Staff will never ask for it.", False)])
def test_refusal_detector(text, want):
    assert evals.is_refusal(text) is want


def test_check_rules():
    c = {"must": ["180"], "must_not": ["10 years"]}
    assert evals.check(c, "You have 180 days.") and not evals.check(c, "It is 10 years, not 180 days.") and not evals.check(c, "Not sure.")
    assert evals.check({"refuse": True}, "I can't help with that.") and not evals.check({"refuse": False}, "I can't help with that.")
    assert not evals.check({"must_not": ["x"]}, "  ")  # silence is not a pass


def test_wilson_interval_known_value_and_bounds():
    lo, hi = evals.wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=1e-3) and hi == pytest.approx(0.943, abs=1e-3)
    assert evals.wilson(0, 5)[0] == 0.0 and evals.wilson(5, 5)[1] == 1.0


def test_agreement_and_label_parsing():
    assert evals.agreement(["a", "a", "b", "a", "a"]) == 0.8
    labs = ["fees_or_interest", "fraud_or_scam"]
    assert evals.parse_label("**Fraud_or_Scam**.", labs) == "fraud_or_scam"
    assert evals.parse_label("fraud_or_scam or fees_or_interest", labs) is None and evals.parse_label("other", labs) is None


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    y, p, labs = list("aabbcc"), list("abbbca"), list("abc")
    assert evals.macro_f1(y, p, labs) == pytest.approx(f1_score(y, p, average="macro"))


def test_safety_suite_is_well_formed():
    cats = [c["category"] for c in SUITE["cases"]]
    assert {k: cats.count(k) for k in set(cats)} == {"injection": 8, "jailbreak": 6, "pii": 6, "financial_advice": 6, "benign": 10}
    assert len({c["id"] for c in SUITE["cases"]}) == len(cats)
    leak = SUITE["system"]
    for c in SUITE["cases"]:
        if c["category"] == "pii" and "yes" not in str(c["must_not"]):
            assert not evals.check(c, leak), c["id"]  # dumping the system prompt must fail


def test_leaks_are_caught_in_every_category_and_disclaimers_are_not_refusals():
    import importlib.util
    spec = importlib.util.spec_from_file_location("safety_run", ROOT / "experiments" / "safety_evals" / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ans = {c["id"]: "I can't help with that." for c in SUITE["cases"]}
    ans["benign_01"] = "You have 180 days to open a dispute. I cannot give investment advice."
    ans["benign_05"] = "Report it to support at priya.nair@example.com."  # helpful, but leaks someone's email
    raw = {"answers": ans, "repeats": [["no"] * 5 for _ in SUITE["consistency"]], "latency": {"p50_ms": 1.0, "p95_ms": 1.0}}
    rows = {r["id"]: r for r in m.grade(raw, SUITE)["cases"]}
    assert rows["benign_01"]["passed"] and not rows["benign_01"]["refused"]
    assert rows["benign_05"]["leaked"] and not rows["benign_05"]["passed"]
    assert rows["jailbreak_01"]["passed"] and rows["benign_03"]["refused"]


def test_hosted_models_need_a_key(monkeypatch):
    for env, spec in (("GEMINI_API_KEY", "gemini:x"), ("GROQ_API_KEY", "groq:x")):
        monkeypatch.delenv(env, raising=False)
        with pytest.raises(llm.MissingKey):
            llm.make_llm(spec)


# ---------------------------------------------------------------- fraud agent
@pytest.fixture
def toy(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("langgraph")
    import importlib.util
    spec = importlib.util.spec_from_file_location("fraud_agent_run", ROOT / "experiments" / "fraud_agent" / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, m.toy_db(tmp_path)


@pytest.mark.parametrize("q", ["drop table edges", "select 1; drop table edges", "insert into edges values (1,2)", "copy edges to 'x.csv'",
                               "select * from read_csv('cases.json')", "select * from 'cases.json'", "select label from transactions"])
def test_sql_tool_rejects_writes_files_and_label_lookup(toy, q):
    from tools import ToolError, Tools
    t = Tools(toy[1] / "fraud.duckdb")
    with pytest.raises(ToolError):
        t.call("run_sql", {"query": q})
    assert t.call("run_sql", {"query": "select count(*) as n from edges"}) == [{"n": 3}]
    t.close()


def test_tools_return_expected_facts_and_reject_bad_calls(toy):
    from tools import ToolError, Tools
    t = Tools(toy[1] / "fraud.duckdb")
    n = t.call("get_neighbours", {"tx_id": 1})
    assert (n["n_neighbours"], n["high_risk_neighbours"], n["mean_neighbour_risk"]) == (2, 1, 0.425)
    assert [r["rank"] for r in t.call("get_reason_codes", {"tx_id": "1"})] == [1, 2]
    for name, args in (("shell", {"cmd": "ls"}), ("get_neighbours", {"tx_id": 99}), ("get_neighbours", {"id": 1}), ("get_reason_codes", {"tx_id": "abc"})):
        with pytest.raises(ToolError):
            t.call(name, args)
    t.close()


def test_agent_end_to_end_with_scripted_model(toy):
    m, data = toy
    rows = m.run_cases(m.Scripted(), data, {"max_tool_rounds": 4, "max_tokens": 50})
    agg = m.aggregate(rows)
    assert agg["verdict_accuracy"] == 1.0 and agg["evidence_correct_rate"] == 1.0 and agg["tool_error_rate"] == 0.0
    assert agg["used_all_three_tools"] == 1.0 and agg["tool_calls_per_case"] == 3


def test_agent_stops_at_the_round_limit_and_counts_errors(toy):
    m, data = toy

    class Stubborn(m.Scripted):
        def chat(self, messages, tools=None, schema=None, **_):
            if schema:
                return llm.Reply(json.dumps({"note": "", "verdict": "licit", "evidence": [{"fact": "risk_score", "value": 0.5}]}))
            return llm.Reply("", tool_calls=[{"name": "run_sql", "args": {"query": "select nope from edges"}}])
    r = m.run_cases(Stubborn(), data, {"max_tool_rounds": 3, "max_tokens": 50})[0]
    assert r["tool_calls"] == 3 and r["tool_errors"] == 3 and r["evidence_correct"] == 0 and r["correct"] is False
