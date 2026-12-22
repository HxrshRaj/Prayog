"""Sample CFPB consumer complaints (CC0) into data/complaints.json (git-ignored).

Reads a pinned Hugging Face mirror of the CFPB database directly over HTTPS; no account needed (~1 minute).
Rows are ordered by a hash of the complaint ID, so the sample is reproducible and not cherry-picked.
"""
import json
from pathlib import Path

LABELS = {"purchase_dispute": "Problem with a purchase shown on your statement", "fees_or_interest": "Fees or interest",
          "closing_account": "Closing your account", "getting_card": "Getting a credit card",
          "payment_problem": "Problem when making payments", "fraud_or_scam": "Fraud or scam"}
URL = ("https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints/resolve/"
       "088cc7308d4afc2a880f2329d08e2f7a09188ec6/has-text/train-00000-of-00003.parquet")
OUT = Path(__file__).parent / "data" / "complaints.json"


def main(train=200, test=100):
    import duckdb
    con = duckdb.connect()
    con.execute("install httpfs; load httpfs; set threads=3")
    rows = con.execute(f"""
        with t as (select "Issue" as issue, "Consumer complaint narrative" as text, "Date received" as day,
                          case when "Date received" < '2023-01-01' then 'train' else 'test' end as split,
                          md5(cast("Complaint ID" as varchar)) as h
                   from '{URL}'
                   where "Product" in ('Credit card', 'Credit card or prepaid card', 'Money transfer, virtual currency, or money service')
                     and "Issue" in ({','.join("'" + v + "'" for v in LABELS.values())})
                     and length("Consumer complaint narrative") between 120 and 3000),
             u as (select *, row_number() over (partition by lower(left(text, 200)) order by h) as dup from t),
             r as (select *, row_number() over (partition by issue, split order by h) as k from u where dup = 1)
        select issue, text, day, split, k from r where k <= case split when 'train' then {train} else {test} end
        order by split, k, issue""").fetchall()
    inv = {v: k for k, v in LABELS.items()}
    out = [{"label": inv[i], "text": t, "day": str(d)[:10], "split": s, "k": k} for i, t, d, s, k in rows]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(len(out), {s: sum(r["split"] == s for r in out) for s in ("train", "test")})


if __name__ == "__main__":
    main()
