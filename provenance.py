"""Provenance helpers: dataset document, source records, tracing and coverage."""
from __future__ import annotations

from typing import Any

import networkx as nx

from .schema import NodeType, PROVENANCE_REQUIRED, Rel, dataset_doc_node, record_node


def clean_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, float) and v != v:  # NaN
            continue
        out[k] = v
    return out


def upsert_node(g: nx.MultiDiGraph, nid: str, ntype: NodeType, **attrs: Any) -> str:
    attrs = clean_attrs(attrs)
    if nid in g:
        if g.nodes[nid].get("node_type") != ntype.value:
            raise ValueError(f"Node {nid} exists with type {g.nodes[nid].get('node_type')} != {ntype.value}")
        g.nodes[nid].update(attrs)  # same identity -> same entity; newest import wins (older SourceRecords remain)
    else:
        g.add_node(nid, node_type=ntype.value, **attrs)
    return nid


def upsert_edge(g: nx.MultiDiGraph, u: str, v: str, rel: Rel, source_record: str | None = None, **attrs: Any) -> None:
    attrs = clean_attrs(attrs)
    key = rel.value
    if g.has_edge(u, v, key):
        data = g.edges[u, v, key]
        data.update(attrs)
    else:
        g.add_edge(u, v, key=key, rel=key, **attrs)
        data = g.edges[u, v, key]
    if source_record:
        recs = data.setdefault("source_records", [])
        if source_record not in recs:
            recs.append(source_record)


def add_dataset_document(g: nx.MultiDiGraph, info: dict[str, Any]) -> str:
    did = dataset_doc_node(info["sha256"])
    upsert_node(g, did, NodeType.SOURCE_DOCUMENT, doc_kind="dataset_resource", label=info.get("filename"),
                filename=info.get("filename"), sha256=info["sha256"], source_url=info.get("source_url"),
                download_utc=info.get("download_utc"), resource_id=info.get("resource_id"),
                row_count=info.get("row_count"), column_count=info.get("column_count"))
    return did


def add_source_record(g: nx.MultiDiGraph, info: dict[str, Any], row: int, doc_id: str, **attrs: Any) -> str:
    rid = record_node(info["sha256"], row)
    upsert_node(g, rid, NodeType.SOURCE_RECORD, label=f"row {row}", source_row=int(row),
                source_file=info.get("filename"), **attrs)
    upsert_edge(g, rid, doc_id, Rel.DERIVED_FROM)
    return rid


def trace(g: nx.MultiDiGraph, node_id: str) -> dict[str, Any]:
    """Trace an infrastructure entity back to the raw source rows describing it."""
    out = {"node": node_id, "attributes": dict(g.nodes[node_id]), "source_records": []}
    for u, _, k in g.in_edges(node_id, keys=True):
        if k != Rel.DESCRIBES.value:
            continue
        rec = g.nodes[u]
        docs = [g.nodes[d] for _, d, kk in g.out_edges(u, keys=True) if kk == Rel.DERIVED_FROM.value]
        out["source_records"].append({"record": u, "source_row": rec.get("source_row"), "role": rec.get("role"),
                                      "documents": [{"filename": d.get("filename"), "sha256": d.get("sha256"),
                                                     "source_url": d.get("source_url")} for d in docs]})
    return out


def provenance_coverage(g: nx.MultiDiGraph) -> dict[str, Any]:
    cov: dict[str, Any] = {}
    n_rec = sum(1 for _, d in g.nodes(data=True) if d.get("node_type") == NodeType.SOURCE_RECORD.value)
    cov["source_record_nodes"] = n_rec
    for t in sorted(PROVENANCE_REQUIRED):
        total, covered, missing = 0, 0, []
        for n, d in g.nodes(data=True):
            if d.get("node_type") != t:
                continue
            total += 1
            if any(k == Rel.DESCRIBES.value for _, _, k in g.in_edges(n, keys=True)):
                covered += 1
            elif len(missing) < 5:
                missing.append(n)
        cov[t] = {"total": total, "with_describes": covered,
                  "coverage": (covered / total) if total else None, "uncovered_examples": missing}
    return cov
