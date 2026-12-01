"""Q1-Q4. Graph-based implementations (multi-hop traversals) + independent tabular implementations.

Q1 is a genuine multi-hop traversal:
    (EVModel) -SUPPORTS-> (ConnectorType) <-HAS_TYPE- (ConnectorInstance) <-HAS_CONNECTOR- (ChargingStation) -OPERATED_BY-> (Operator)
Q3 is a second traversal started from the station side (station -HAS_CONNECTOR-> points, filtered by the compatible set).
Q2 and Q4 aggregate the Q1 traversal output.

Missing power is never treated as zero nor as incompatibility: it only affects Q4 and power statistics.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .schema import NodeType, Rel, operator_node

POWER_REASON = {
    "missing": "power field empty or placeholder in source",
    "unparseable": "power value could not be parsed as a number",
    "non_positive": "power value is zero or negative",
    "implausible_high": "power exceeds plausibility threshold (uncertain; not corrected)",
    "conflicting": "duplicate source rows disagree on power",
}


def _in(g: nx.MultiDiGraph, n: str, rel: Rel) -> list[str]:
    return [u for u, _, k in g.in_edges(n, keys=True) if k == rel.value]


def _out(g: nx.MultiDiGraph, n: str, rel: Rel) -> list[str]:
    return [v for _, v, k in g.out_edges(n, keys=True) if k == rel.value]


def _resolve_operator(g: nx.MultiDiGraph, station: str, pdc: str) -> str:
    ops = _out(g, station, Rel.OPERATED_BY)
    if len(ops) == 1:
        return ops[0]
    if not ops:
        return "NONE"
    cand = operator_node(g.nodes[pdc].get("operator_key", ""))
    return cand if cand in ops else "AMBIGUOUS"


def q1_compatible_points_graph(g: nx.MultiDiGraph, vehicle_id: str) -> pd.DataFrame:
    """Q1: connector-compatible charging points (connector match ONLY - not full charging compatibility)."""
    if vehicle_id not in g:
        raise KeyError(f"Vehicle node {vehicle_id} not in graph")
    matched: dict[str, set[str]] = defaultdict(set)
    for ct in _out(g, vehicle_id, Rel.SUPPORTS):                         # hop 1: EV -> ConnectorType
        code = g.nodes[ct]["code"]
        for pdc in _in(g, ct, Rel.HAS_TYPE):                             # hop 2: ConnectorType <- ConnectorInstance
            matched[pdc].add(code)
    rows = []
    for pdc, codes in matched.items():
        d = g.nodes[pdc]
        stations = _in(g, pdc, Rel.HAS_CONNECTOR)                        # hop 3: ConnectorInstance <- Station
        st = stations[0] if stations else None
        op = _resolve_operator(g, st, pdc) if st else "NONE"             # hop 4: Station -> Operator
        rows.append({
            "pdc_id": d["pdc_id"], "station_id": g.nodes[st]["station_id"] if st else None,
            "operator_key": g.nodes[op]["operator_key"] if op in g else op,
            "matched_connectors": "|".join(sorted(codes)), "all_connectors": d.get("connector_types", ""),
            "power_kw": d.get("power_kw", np.nan), "power_raw": d.get("power_raw"),
            "power_status": d.get("power_status"), "connector_uncertain": bool(d.get("connector_conflict", False)),
            "has_conflict": bool(d.get("has_conflict", False)),
            "station_id_is_unknown": bool(g.nodes[st].get("station_id_is_unknown", False)) if st else None,
        })
    cols = ["pdc_id", "station_id", "operator_key", "matched_connectors", "all_connectors", "power_kw", "power_raw",
            "power_status", "connector_uncertain", "has_conflict", "station_id_is_unknown"]
    return pd.DataFrame(rows, columns=cols).sort_values("pdc_id").reset_index(drop=True)


def _fmt_dist(counter: dict[str, int]) -> str:
    return ";".join(f"{k}:{v}" for k, v in sorted(counter.items()))


def q2_operator_analysis(q1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for op, g in q1.groupby("operator_key", sort=True):
        dist: dict[str, int] = defaultdict(int)
        for m in g["matched_connectors"]:
            for c in m.split("|"):
                dist[c] += 1
        pw = g.loc[g["power_status"] == "valid", "power_kw"]
        rows.append({"operator_key": op, "compatible_points": len(g), "distinct_stations": g["station_id"].nunique(),
                     "connector_distribution": _fmt_dist(dist), "points_with_valid_power": len(pw),
                     "power_min_kw": pw.min() if len(pw) else np.nan, "power_mean_kw": pw.mean() if len(pw) else np.nan,
                     "power_median_kw": pw.median() if len(pw) else np.nan, "power_max_kw": pw.max() if len(pw) else np.nan})
    cols = ["operator_key", "compatible_points", "distinct_stations", "connector_distribution", "points_with_valid_power",
            "power_min_kw", "power_mean_kw", "power_median_kw", "power_max_kw"]
    return pd.DataFrame(rows, columns=cols).sort_values(["compatible_points", "operator_key"], ascending=[False, True]).reset_index(drop=True)


def q3_multipoint_stations_graph(g: nx.MultiDiGraph, q1: pd.DataFrame) -> pd.DataFrame:
    """Q3 via station-side traversal: station -HAS_CONNECTOR-> points, intersect with the compatible set."""
    compat = {pid: row for pid, row in zip(q1["pdc_id"], q1.itertuples(index=False))}
    stations = sorted({s for s in q1["station_id"].dropna()})
    rows = []
    from .schema import station_node, pdc_node
    for sid in stations:
        sn = station_node(sid)
        pts = [g.nodes[p] for p in _out(g, sn, Rel.HAS_CONNECTOR)]
        comp = [p for p in pts if p["pdc_id"] in compat]
        if len(comp) <= 1:
            continue
        types = sorted({c for p in comp for c in compat[p["pdc_id"]].matched_connectors.split("|")})
        valid = [p["power_kw"] for p in comp if p.get("power_status") == "valid" and p.get("power_kw") is not None]
        ops = sorted({g.nodes[o]["operator_key"] for o in _out(g, sn, Rel.OPERATED_BY)})
        rows.append({"station_id": sid, "operators": "|".join(ops), "compatible_points": len(comp),
                     "total_points_in_station": len(pts), "connector_types": "|".join(types),
                     "compatible_points_with_valid_power": len(valid),
                     "compatible_points_without_valid_power": len(comp) - len(valid),
                     "max_power_kw": max(valid) if valid else np.nan,
                     "mean_power_kw": float(np.mean(valid)) if valid else np.nan})
    cols = ["station_id", "operators", "compatible_points", "total_points_in_station", "connector_types",
            "compatible_points_with_valid_power", "compatible_points_without_valid_power", "max_power_kw", "mean_power_kw"]
    return pd.DataFrame(rows, columns=cols).sort_values(["compatible_points", "station_id"], ascending=[False, True]).reset_index(drop=True)


def q4_missing_invalid_power(q1: pd.DataFrame) -> pd.DataFrame:
    d = q1[q1["power_status"] != "valid"].copy()
    d["reason"] = d["power_status"].map(POWER_REASON).fillna("power not valid")
    return d[["pdc_id", "station_id", "operator_key", "matched_connectors", "power_raw", "power_status", "reason"]].reset_index(drop=True)


def run_all_graph(g: nx.MultiDiGraph, vehicle_id: str) -> dict[str, pd.DataFrame]:
    q1 = q1_compatible_points_graph(g, vehicle_id)
    return {"q1": q1, "q2": q2_operator_analysis(q1), "q3": q3_multipoint_stations_graph(g, q1),
            "q4": q4_missing_invalid_power(q1)}


# ------------------------- independent tabular implementations (cross-check) -------------------------
def tab_q1(points: pd.DataFrame, supported: set[str]) -> pd.DataFrame:
    def match(s: str) -> str:
        return "|".join(sorted(set(filter(None, s.split("|"))) & supported))
    m = points["connector_types"].map(match)
    d = points[m != ""].copy()
    d["matched_connectors"] = m[m != ""]
    return d.sort_values("pdc_id").reset_index(drop=True)


def tab_q2(q1t: pd.DataFrame) -> pd.DataFrame:
    return (q1t.groupby("operator_key").agg(compatible_points=("pdc_id", "size"), distinct_stations=("station_id", "nunique"))
            .reset_index().sort_values(["compatible_points", "operator_key"], ascending=[False, True]).reset_index(drop=True))


def tab_q3(q1t: pd.DataFrame) -> pd.DataFrame:
    g = q1t.groupby("station_id").agg(compatible_points=("pdc_id", "size")).reset_index()
    ok = q1t[q1t["power_status"] == "valid"].groupby("station_id")["power_kw"].agg(max_power_kw="max", mean_power_kw="mean").reset_index()
    out = g[g["compatible_points"] > 1].merge(ok, on="station_id", how="left")
    return out.sort_values(["compatible_points", "station_id"], ascending=[False, True]).reset_index(drop=True)


def tab_q4(q1t: pd.DataFrame) -> pd.DataFrame:
    return q1t[q1t["power_status"] != "valid"][["pdc_id", "power_status"]].reset_index(drop=True)
