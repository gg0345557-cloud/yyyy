"""Idempotent construction of the NetworkX knowledge graph from processed IRVE data."""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from .provenance import add_dataset_document, add_source_record, upsert_edge, upsert_node
from .schema import (CONNECTOR_VOCAB, NodeType, Rel, connector_type_node, operator_node, pdc_node,
                     record_node, station_node)

log = logging.getLogger(__name__)

DEMO_DOC_ID = "DOC::demo_config::v1"


def new_graph() -> nx.MultiDiGraph:
    return nx.MultiDiGraph(name="EV_Charging_KG")


def add_connector_types(g: nx.MultiDiGraph) -> None:
    for code, meta in CONNECTOR_VOCAB.items():
        upsert_node(g, connector_type_node(code), NodeType.CONNECTOR_TYPE, code=code, label=meta["label"],
                    current_class=meta["current"], controlled_vocabulary=True)


def add_demo_vehicle(g: nx.MultiDiGraph, cfg: dict[str, Any]) -> str:
    """Add the clearly-labelled DEMO vehicle. Its connector support is an ASSUMPTION, not a fact."""
    v = cfg["demo_vehicle"]
    add_connector_types(g)   # SUPPORTS targets must exist as typed nodes first
    bad = [c for c in v["supported_connectors"] if c not in CONNECTOR_VOCAB]
    if bad:
        raise ValueError(f"Unknown connector codes in demo_vehicle: {bad}")
    upsert_node(g, DEMO_DOC_ID, NodeType.SOURCE_DOCUMENT, doc_kind="demo_assumption", label="config.yaml demo_vehicle",
                note="Demo assumption supplied by the researcher; not derived from any vehicle documentation.")
    upsert_node(g, v["id"], NodeType.EV_MODEL, label=v["label"], is_demo=True,
                verification_status=v["verification_status"])
    upsert_edge(g, v["id"], DEMO_DOC_ID, Rel.DERIVED_FROM)
    for code in v["supported_connectors"]:
        upsert_edge(g, v["id"], connector_type_node(code), Rel.SUPPORTS, assumption=True,
                    verification_status=v["verification_status"], source="config.yaml:demo_vehicle")
    return v["id"]


def build_irve_graph(g: nx.MultiDiGraph, points: pd.DataFrame, rows_all: pd.DataFrame,
                     dataset_info: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Import processed IRVE data into `g`. Safe to call repeatedly (stable IDs, upserts)."""
    include_rec = bool(cfg["graph"].get("include_source_records", True))
    add_connector_types(g)
    doc_id = add_dataset_document(g, dataset_info)

    # operators: display name = most frequent original name; keep all variants
    names = (rows_all[rows_all["operator_name_original"] != ""]
             .groupby("operator_key")["operator_name_original"].agg(lambda s: sorted(s.unique().tolist())))
    mode_name = (rows_all[rows_all["operator_name_original"] != ""]
                 .groupby("operator_key")["operator_name_original"].agg(lambda s: s.value_counts().index[0]))
    for key in points["operator_key"].unique():
        upsert_node(g, operator_node(key), NodeType.OPERATOR, operator_key=key, is_unknown=(key == "UNKNOWN"),
                    label=mode_name.get(key, "UNKNOWN"), original_names=names.get(key, []))

    # stations (first canonical point supplies descriptive attributes)
    st_first = points.drop_duplicates("station_id", keep="first")
    obs = points.groupby("station_id").size()
    for r in st_first.itertuples(index=False):
        upsert_node(g, station_node(r.station_id), NodeType.STATION, station_id=r.station_id, label=r.station_id,
                    station_id_is_unknown=bool(r.station_id_is_unknown), name=r.nom_station or None,
                    address=r.adresse_station or None, insee=r.code_insee_commune or None,
                    lon=r.lon, lat=r.lat, declared_nbre_pdc=r.nbre_pdc_declared or None,
                    observed_points=int(obs[r.station_id]))

    # points + structural edges
    for r in points.itertuples(index=False):
        pid, sid = pdc_node(r.pdc_id), station_node(r.station_id)
        rec = None
        if include_rec:
            rec = record_node(dataset_info["sha256"], r.source_row)
        upsert_node(g, pid, NodeType.CONNECTOR_INSTANCE, pdc_id=r.pdc_id, label=r.pdc_id,
                    id_is_unknown=bool(r.id_is_unknown), station_id=r.station_id, operator_key=r.operator_key,
                    power_kw=r.power_kw, power_raw=r.power_raw or None, power_status=r.power_status,
                    connector_status=r.connector_status, connector_types=r.connector_types,
                    has_conflict=bool(r.has_conflict), connector_conflict=bool(r.connector_conflict),
                    conflict_fields=r.conflict_fields or None, conflict_detail=r.conflict_detail or None,
                    n_source_rows=int(r.n_source_rows), source_row=int(r.source_row), dataset_doc_id=doc_id)
        upsert_edge(g, sid, pid, Rel.HAS_CONNECTOR, source_record=rec)
        for code in filter(None, r.connector_types.split("|")):
            upsert_edge(g, pid, connector_type_node(code), Rel.HAS_TYPE, source_record=rec)
    for (sid, op), n in points.groupby(["station_id", "operator_key"]).size().items():
        upsert_edge(g, station_node(sid), operator_node(op), Rel.OPERATED_BY, n_points=int(n))

    # source records (one per raw row) -> DESCRIBES
    skipped = 0
    n_rec = 0
    if include_rec:
        for r in rows_all.itertuples(index=False):
            rid = add_source_record(g, dataset_info, r.source_row, doc_id, role=r.record_role,
                                    id_pdc_raw=r.src_id_pdc_itinerance or None)
            n_rec += 1
            for target in (pdc_node(r.pdc_id), station_node(r.station_id), operator_node(r.operator_key)):
                if g.has_node(target):
                    upsert_edge(g, rid, target, Rel.DESCRIBES)
                else:  # e.g. a non-canonical conflicting row naming a station absent from the canonical rows
                    skipped += 1
    stats = {"points": len(points), "source_records": n_rec, "describes_skipped_missing_target": skipped,
             "nodes": g.number_of_nodes(), "edges": g.number_of_edges()}
    log.info("Graph build stats: %s", stats)
    return stats


def save_pickle(g: nx.MultiDiGraph, path: Path) -> None:
    with open(path, "wb") as fh:
        pickle.dump(g, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> nx.MultiDiGraph:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def export_graphml(g: nx.MultiDiGraph, path: Path) -> None:
    """GraphML needs scalar attributes: lists/dicts are JSON-encoded, None dropped."""
    import json
    h = nx.MultiDiGraph(name=g.name)
    for n, d in g.nodes(data=True):
        h.add_node(n, **{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                         for k, v in d.items() if v is not None})
    for u, v, k, d in g.edges(keys=True, data=True):
        h.add_edge(u, v, key=k, **{kk: (json.dumps(vv, ensure_ascii=False) if isinstance(vv, (list, dict)) else vv)
                                   for kk, vv in d.items() if vv is not None})
    nx.write_graphml(h, path)
