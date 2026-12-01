"""Graph validation (Task 1): structural checks, provenance, and graph-vs-tabular query consistency."""
from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx
import pandas as pd

from . import queries as Q
from .provenance import provenance_coverage
from .schema import ALLOWED_EDGES, NodeType, Rel, connector_type_node, pdc_node, station_node


def validate_graph(g: nx.MultiDiGraph, points: pd.DataFrame, vehicle_id: str, supported: set[str],
                   include_source_records: bool = True) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    node_types = Counter(d.get("node_type") for _, d in g.nodes(data=True))
    edge_types = Counter(k for _, _, k in g.edges(keys=True))
    add("all_nodes_have_known_type", all(t in {x.value for x in NodeType} for t in node_types), str(dict(node_types)))
    # unique IDs / duplicate entities
    pdc_nodes = [n for n, d in g.nodes(data=True) if d.get("node_type") == NodeType.CONNECTOR_INSTANCE.value]
    add("connector_instances_match_unique_points", len(pdc_nodes) == points["pdc_id"].nunique(),
        f"graph={len(pdc_nodes)}, points={points['pdc_id'].nunique()}")
    st_nodes = [n for n, d in g.nodes(data=True) if d.get("node_type") == NodeType.STATION.value]
    add("stations_match_unique_station_ids", len(st_nodes) == points["station_id"].nunique())
    nat = Counter(d.get("pdc_id") for n, d in g.nodes(data=True) if d.get("node_type") == NodeType.CONNECTOR_INSTANCE.value)
    add("no_duplicate_entities_by_natural_key", all(v == 1 for v in nat.values()))
    add("no_empty_node_ids", all(str(n).strip() and not str(n).endswith("::") for n in g.nodes))
    # missing IDs are explicit
    unk_pdc = sum(1 for n in pdc_nodes if g.nodes[n].get("id_is_unknown"))
    unk_st = sum(1 for n in st_nodes if g.nodes[n].get("station_id_is_unknown"))
    # relationships
    bad = Counter()
    for u, v, k in g.edges(keys=True):
        sig = (g.nodes[u].get("node_type"), k, g.nodes[v].get("node_type"))
        if sig not in ALLOWED_EDGES:
            bad[sig] += 1
    add("all_edges_match_schema_signatures", not bad, str(dict(bad)))
    # referential integrity (attribute references + exactly one station per point)
    ri = []
    for n in pdc_nodes:
        d = g.nodes[n]
        if station_node(d["station_id"]) not in g:
            ri.append((n, "station missing"))
        parents = [u for u, _, k in g.in_edges(n, keys=True) if k == Rel.HAS_CONNECTOR.value]
        if len(parents) != 1:
            ri.append((n, f"{len(parents)} stations"))
    add("referential_integrity_points_have_exactly_one_station", not ri, str(ri[:5]))
    # isolated nodes
    iso = list(nx.isolates(g))
    iso_non_vocab = [n for n in iso if g.nodes[n].get("node_type") != NodeType.CONNECTOR_TYPE.value]
    add("no_isolated_nodes_except_unused_connector_types", not iso_non_vocab, f"isolated={len(iso)}; unexpected={iso_non_vocab[:5]}")
    # provenance
    cov = provenance_coverage(g)
    if include_source_records:
        ok = all(v["coverage"] == 1.0 for k, v in cov.items() if isinstance(v, dict) and v["total"])
        add("provenance_full_coverage_describes", ok, str({k: (v["with_describes"], v["total"]) for k, v in cov.items() if isinstance(v, dict)}))
        add("every_source_record_derived_from_document", all(
            any(k == Rel.DERIVED_FROM.value for _, _, k in g.out_edges(n, keys=True))
            for n, d in g.nodes(data=True) if d.get("node_type") == NodeType.SOURCE_RECORD.value))
    # Q1-Q4 consistency vs tabular implementation
    gq = Q.run_all_graph(g, vehicle_id)
    q1t = Q.tab_q1(points, supported)
    add("q1_graph_equals_tabular_pdc_set", set(gq["q1"]["pdc_id"]) == set(q1t["pdc_id"]),
        f"graph={len(gq['q1'])}, tabular={len(q1t)}")
    m = gq["q1"].merge(q1t[["pdc_id", "matched_connectors", "operator_key", "station_id"]], on="pdc_id", suffixes=("", "_t"))
    add("q1_matched_connectors_operator_station_agree",
        bool((m["matched_connectors"] == m["matched_connectors_t"]).all() and (m["operator_key"] == m["operator_key_t"]).all()
             and (m["station_id"] == m["station_id_t"]).all()))
    a = gq["q2"].set_index("operator_key")[["compatible_points", "distinct_stations"]]
    b = Q.tab_q2(q1t).set_index("operator_key")
    add("q2_graph_equals_tabular", a.sort_index().equals(b.sort_index()[a.columns]))
    a3, b3 = gq["q3"], Q.tab_q3(q1t)
    add("q3_station_set_and_counts_agree",
        a3.set_index("station_id")["compatible_points"].sort_index().equals(b3.set_index("station_id")["compatible_points"].sort_index()))
    add("q3_power_stats_agree", bool(((a3.set_index("station_id")["max_power_kw"].sort_index().fillna(-1)
                                        - b3.set_index("station_id")["max_power_kw"].sort_index().fillna(-1)).abs() < 1e-9).all()))
    add("q4_graph_equals_tabular", set(gq["q4"]["pdc_id"]) == set(Q.tab_q4(q1t)["pdc_id"]))
    q4_has_valid = (gq["q4"]["power_status"] == "valid").any()
    add("q4_never_contains_valid_power", not q4_has_valid)
    add("missing_power_not_treated_as_zero_or_incompatible",
        bool(points[(points["power_status"] == "missing") & points["connector_types"].map(lambda s: bool(set(s.split("|")) & supported))]["pdc_id"]
             .isin(gq["q1"]["pdc_id"]).all()))
    return {"passed": all(c["passed"] for c in checks), "checks": checks,
            "node_type_distribution": dict(node_types), "edge_type_distribution": dict(edge_types),
            "isolated_nodes": len(iso), "unknown_pdc_id_nodes": unk_pdc, "unknown_station_nodes": unk_st,
            "provenance_coverage": cov,
            "query_sizes": {"q1": len(gq["q1"]), "q2_operators": len(gq["q2"]), "q3_stations": len(gq["q3"]), "q4": len(gq["q4"])}}
