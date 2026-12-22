# A tool-using fraud investigator

## Question
Given a transaction flagged by a fraud model, can an LLM agent with tools reach a better verdict than the score alone, and can its evidence be trusted?

## Method
- **Data:** the public Elliptic Bitcoin graph, because one dataset then supplies the score, the SHAP reasons and the neighbours for the same transaction.
  (The ULB card dataset in InsightFlow-AI has no IDs that link payments.) `build_db.py` trains a LightGBM model on time steps 1-34 and writes steps 35-42 to DuckDB.
- **Cases:** 24 labelled transactions sampled from those the model flagged (score ≥ 0.2), half illicit and half licit. Labels are kept out of the database.
- **Tools:** `run_sql` (one read-only SELECT, no file or network access), `get_reason_codes` (top SHAP drivers), `get_neighbours` (connected
  transactions and *their scores*, never their labels).
- **Agent:** a LangGraph loop in the ReAct style (Yao et al. 2022) with at most 4 tool rounds, then a note in a fixed JSON format. Model: `ollama:qwen3.5:2b`, on CPU.
- **Scoring:** verdict against the label; every cited number against the database; failed tool calls.

## Result
| | ollama:qwen3.5:2b | Risk score ≥ 0.5, no agent |
|---|---|---|
| Correct verdict | 42% [24%, 61%] | 75% |
| Illicit caught | 50% | 100% |
| Licit cleared | 33% | 50% |
| Cited facts that are correct | 99% (83 of 84) | – |
| Failed tool calls | 0% of 72 | – |
| Used all three tools | 100% | – |
| Tokens per case (in / out) | 2,466 / 545 | – |
| p50 / p95 time per case | 96 s / 111 s | instant |

**The agent did worse than the score it was given.** It used all three tools in every case with no failed calls, and almost every number it cited was right. Its reasoning was not:

- It often read a negative *feature value* (such as `local_52 = -0.488`) as a negative *SHAP contribution*, and so called a risk driver reassuring.
- It cleared six illicit transactions with scores above 0.99, usually because they had no high-risk neighbours. One note calls 0.9946 a "low risk score". It also called scores of 0.36 and 0.44 "high".
- So **correct citations are not evidence of a correct conclusion**. A reviewer who only checked the numbers would trust these notes.

The prompt was not changed after seeing these results, because tuning on the same 24 cases would make the score meaningless. Sensible next steps are a larger model, a tool that returns "raises risk" or "lowers risk" in words, and letting the score decide while the agent only explains.

## Limitations
- 24 cases, one model, one run at temperature 0. Each case moves accuracy by 4%.
- The case mix is balanced on purpose and is not the real mix of flags, so accuracy here is not a production figure.
- Elliptic's features are anonymised, so the reason codes cannot be explained in business terms.
- "Correct evidence" means the number is right, not that it supports the verdict.
