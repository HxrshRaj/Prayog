"""Build data/fraud.duckdb (git-ignored) from the public Elliptic dataset: scores, SHAP reasons, graph edges.

Same data and local-feature GBM settings as InsightFlow-AI/fraud_risk. The model trains on time steps 1-34. True labels
are written to data/cases.json only and never to the database, so the agent cannot look them up.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prayog.common import load_config  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
URL = "https://data.pyg.org/datasets/elliptic/elliptic_txs_{}.csv.zip"
N_LOCAL = 93


def write_db(path, tx: pd.DataFrame, reasons: pd.DataFrame, edges: pd.DataFrame):
    import duckdb
    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    for name, df in (("transactions", tx), ("reason_codes", reasons), ("edges", edges)):
        con.register("df_", df)
        con.execute(f"create table {name} as select * from df_")
        con.unregister("df_")
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, help="folder that already holds the three elliptic_txs_*.csv.zip files")
    a = ap.parse_args()
    import lightgbm as lgb
    cfg = load_config(HERE, False)
    DATA.mkdir(exist_ok=True)
    src = a.source or DATA
    if not a.source:
        import httpx
        for n in ("features", "classes", "edgelist"):
            f = DATA / f"elliptic_txs_{n}.csv.zip"
            if not f.exists():
                with httpx.stream("GET", URL.format(n), timeout=600) as r:
                    r.raise_for_status()
                    with open(f, "wb") as out:
                        for chunk in r.iter_bytes():
                            out.write(chunk)
    f = pd.read_csv(src / "elliptic_txs_features.csv.zip", header=None, usecols=range(2 + N_LOCAL), dtype={i: np.float32 for i in range(2, 2 + N_LOCAL)})
    y = pd.read_csv(src / "elliptic_txs_classes.csv.zip").set_index("txId")["class"].astype(str).reindex(f[0]).map({"1": 1, "2": 0, "unknown": -1}).to_numpy()
    e = pd.read_csv(src / "elliptic_txs_edgelist.csv.zip")
    ids, step, X = f[0].to_numpy(), f[1].to_numpy(), f.iloc[:, 2:].to_numpy()
    tr = (step <= 34) & (y >= 0)
    b = lgb.train(dict(objective="binary", num_leaves=31, learning_rate=0.05, min_child_samples=20, feature_fraction=0.8, bagging_fraction=0.8,
                       bagging_freq=1, lambda_l2=1.0, verbosity=-1, num_threads=4, seed=0), lgb.Dataset(X[tr], label=y[tr]), 400)
    lo, hi = cfg["case_steps"]
    m = (step >= lo) & (step <= hi)
    score = b.predict(X[m])
    tx = pd.DataFrame({"tx_id": ids[m], "time_step": step[m], "risk_score": score.round(4), "flagged": score >= cfg["flag_threshold"]})
    keep = set(tx.tx_id)
    ed = e[e.txId1.isin(keep) & e.txId2.isin(keep)].rename(columns={"txId1": "src_tx", "txId2": "dst_tx"})
    tx["n_inputs"] = tx.tx_id.map(ed.dst_tx.value_counts()).fillna(0).astype(int)
    tx["n_outputs"] = tx.tx_id.map(ed.src_tx.value_counts()).fillna(0).astype(int)
    fl = np.flatnonzero(tx.flagged.to_numpy())
    phi = b.predict(X[m][fl], pred_contrib=True)[:, :-1]
    rows = [{"tx_id": int(tx.tx_id.iloc[i]), "rank": r + 1, "feature": f"local_{j}", "value": round(float(X[m][i, j]), 3), "shap": round(float(phi[k, j]), 3)}
            for k, i in enumerate(fl) for r, j in enumerate(np.argsort(-np.abs(phi[k]))[:5])]
    write_db(DATA / "fraud.duckdb", tx, pd.DataFrame(rows), ed)
    lab, rng, cases = y[m], np.random.default_rng(cfg["data_seed"]), []
    for val, n in ((1, cfg["n_illicit"]), (0, cfg["n_licit"])):
        pool = [i for i in fl if lab[i] == val]
        print({1: "illicit", 0: "licit"}[val], "flagged and labelled:", len(pool))
        cases += [{"tx_id": int(tx.tx_id.iloc[i]), "label": {1: "illicit", 0: "licit"}[val], "risk_score": float(tx.risk_score.iloc[i])}
                  for i in rng.choice(pool, n, replace=False)]
    cases = [cases[i] for i in rng.permutation(len(cases))]
    (DATA / "cases.json").write_text(json.dumps(cases, indent=1))
    print(len(tx), "transactions,", len(ed), "edges,", len(fl), "flagged,", len(cases), "cases")


if __name__ == "__main__":
    main()
