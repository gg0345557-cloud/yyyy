"""Reproducible manual-audit sample. Generating this file does NOT mean an audit was performed."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

AUDIT_PAIRS = [  # (source column, processed column(s))
    ("src_id_pdc_itinerance", "pdc_id"), ("src_id_station_itinerance", "station_id"),
    ("src_nom_operateur", "operator_key"), ("src_puissance_nominale", "power_kw_parsed"),
    ("src_prise_type_ef", "conn_TYPE_EF"), ("src_prise_type_2", "conn_TYPE_2"),
    ("src_prise_type_combo_ccs", "conn_COMBO_CCS"), ("src_prise_type_chademo", "conn_CHADEMO"),
    ("src_prise_type_autre", "conn_OTHER"),
]


def _stratum(r) -> str:
    if r["record_role"] not in ("unique",):
        return "duplicate"
    if r["id_is_unknown"]:
        return "unknown_pdc_id"
    if r["station_id_is_unknown"]:
        return "unknown_station_id"
    if r["power_status"] != "valid":
        return "power_" + r["power_status"]
    if r["connector_status"] != "declared":
        return "connector_" + r["connector_status"]
    if "|" in r["connector_types"]:
        return "multi_connector"
    return "typical"


def make_audit_sample(rows_all: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n < 20:
        raise ValueError("Audit sample must contain at least 20 records")
    df = rows_all.copy()
    df["audit_stratum"] = df.apply(_stratum, axis=1)
    rng = np.random.default_rng(seed)
    strata = sorted(df["audit_stratum"].unique())
    per = max(1, math.ceil(n / len(strata)))
    picked = []
    for s in strata:
        g = df[df["audit_stratum"] == s]
        k = min(per, len(g))
        picked.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    sample = pd.concat(picked)
    if len(sample) < n:
        rest = df.drop(sample.index)
        extra = min(n - len(sample), len(rest))
        sample = pd.concat([sample, rest.iloc[rng.choice(len(rest), size=extra, replace=False)]])
    if len(sample) > n:
        sample = sample.sample(n=n, random_state=seed)
    sample = sample.sort_values("source_row")
    cols = ["source_row", "audit_stratum", "record_role"]
    for s, p in AUDIT_PAIRS:
        cols += [s, p]
    cols += ["power_status", "connector_types", "connector_status", "operator_name_original"]
    out = sample[cols].copy()
    out["AUDIT_STATUS"] = "PENDING_HUMAN_REVIEW"
    out["reviewer"] = ""
    out["verdict_ok_or_error"] = ""
    out["notes"] = ""
    return out.reset_index(drop=True)
