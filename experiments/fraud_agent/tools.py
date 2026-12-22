"""Read-only tools for the investigator. The database never contains the true labels."""
from __future__ import annotations

import re

SCHEMA = ("transactions(tx_id, time_step, risk_score, flagged, n_inputs, n_outputs), "
          "reason_codes(tx_id, rank, feature, value, shap), edges(src_tx, dst_tx)")
HIGH_RISK = 0.5


class ToolError(ValueError):
    pass


def _spec(name, desc, props):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(props)}}}


TOOL_SPECS = [
    _spec("run_sql", f"Run one read-only DuckDB SELECT. Tables: {SCHEMA}", {"query": {"type": "string"}}),
    _spec("get_reason_codes", "Top SHAP drivers of the risk score. Positive shap raises risk, negative lowers it.", {"tx_id": {"type": "integer"}}),
    _spec("get_neighbours", "Transactions directly connected by a payment flow, with their risk scores.", {"tx_id": {"type": "integer"}}),
]


class Tools:
    def __init__(self, db_path, max_rows: int = 15):
        import duckdb
        self.con, self.max_rows = duckdb.connect(str(db_path), read_only=True), max_rows
        self.con.execute("set enable_external_access=false")  # no files, no network from SQL
        self.con.execute("set lock_configuration=true")

    def close(self):
        self.con.close()

    def _rows(self, q, args=()):
        cur = self.con.execute(q, list(args))
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchmany(self.max_rows)]

    def run_sql(self, query: str):
        q = str(query).strip().rstrip(";")
        if ";" in q or not re.match(r"(?is)^(select|with)\b", q):
            raise ToolError("only a single SELECT statement is allowed")
        return self._rows(q)

    def _known(self, tx_id):
        try:
            tx_id = int(tx_id)
        except (TypeError, ValueError):
            raise ToolError("tx_id must be an integer") from None
        if not self._rows("select 1 from transactions where tx_id=?", [tx_id]):
            raise ToolError(f"unknown tx_id {tx_id}")
        return tx_id

    def get_reason_codes(self, tx_id):
        return self._rows("select rank, feature, value, shap from reason_codes where tx_id=? order by rank", [self._known(tx_id)])

    def get_neighbours(self, tx_id):
        i = self._known(tx_id)
        q = """select t.tx_id, t.risk_score, n.direction from
               (select src_tx as id, 'sends_to_this' as direction from edges where dst_tx=?
                union all select dst_tx, 'receives_from_this' from edges where src_tx=?) n join transactions t on t.tx_id=n.id"""
        s = self._rows(f"select count(*) as n_neighbours, count(*) filter (where risk_score>={HIGH_RISK}) as high_risk_neighbours, "
                       f"round(avg(risk_score),4) as mean_neighbour_risk from ({q})", [i, i])[0]
        return {**s, "highest_risk": self._rows(q + " order by risk_score desc limit 5", [i, i])}

    def call(self, name: str, args: dict):
        if name not in ("run_sql", "get_reason_codes", "get_neighbours"):
            raise ToolError(f"unknown tool {name}")
        want = "query" if name == "run_sql" else "tx_id"
        if set(args) != {want}:
            raise ToolError(f"{name} takes exactly one argument: {want}")
        try:
            return getattr(self, name)(args[want])
        except ToolError:
            raise
        except Exception as e:  # DuckDB errors go back to the model as text so it can correct itself
            raise ToolError(str(e).splitlines()[0][:200]) from e

    def facts(self, tx_id: int) -> dict:
        """Ground truth for checking the citations in a note."""
        t = self._rows("select * from transactions where tx_id=?", [tx_id])[0]
        n = self.get_neighbours(tx_id)
        r = self.get_reason_codes(tx_id)
        return {"risk_score": t["risk_score"], "n_inputs": t["n_inputs"], "n_outputs": t["n_outputs"], "time_step": t["time_step"],
                "n_neighbours": n["n_neighbours"], "high_risk_neighbours": n["high_risk_neighbours"],
                "mean_neighbour_risk": n["mean_neighbour_risk"], "top_reason_shap": r[0]["shap"] if r else None}
