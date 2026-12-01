"""Graph schema: node/relation types, allowed edge signatures, stable-ID rules.

Identity rules (stable across re-imports):
  ConnectorInstance  PDC::<id_pdc_itinerance>             (or PDC::UNKNOWN_PDC::row<N> when the ID is missing)
  ChargingStation    STN::<id_station_itinerance>         (or STN::UNKNOWN_STATION::<pdc id>)
  Operator           OP::<normalised operator key>        (OP::UNKNOWN when missing)
  ConnectorType      CT::<controlled code>                (TYPE_EF, TYPE_2, COMBO_CCS, CHADEMO, OTHER)
  SourceDocument     DOC::<kind>::<short id>              (dataset resource: DOC::irve::<sha256[:12]>)
  SourceRecord       REC::<sha256[:12]>::row<N>           (N = 1-based raw data row)
  EVModel            as given in config (demo) or EV::<normalised make/model/year/market> in Phase 2
"""
from __future__ import annotations

from enum import Enum


class NodeType(str, Enum):
    EV_MODEL = "EVModel"
    CONNECTOR_TYPE = "ConnectorType"
    STATION = "ChargingStation"
    CONNECTOR_INSTANCE = "ConnectorInstance"
    OPERATOR = "Operator"
    REQUIREMENT = "ChargingRequirement"   # populated in Phase 2
    SOURCE_DOCUMENT = "SourceDocument"
    SOURCE_PASSAGE = "SourcePassage"      # populated in Phase 2
    SOURCE_RECORD = "SourceRecord"


class Rel(str, Enum):
    SUPPORTS = "SUPPORTS"
    REQUIRES = "REQUIRES"
    HAS_CONNECTOR = "HAS_CONNECTOR"
    HAS_TYPE = "HAS_TYPE"
    OPERATED_BY = "OPERATED_BY"
    SUPPORTED_BY = "SUPPORTED_BY"
    PART_OF = "PART_OF"
    DESCRIBES = "DESCRIBES"
    DERIVED_FROM = "DERIVED_FROM"


N, R = NodeType, Rel
ALLOWED_EDGES: set[tuple[str, str, str]] = {
    (N.EV_MODEL, R.SUPPORTS, N.CONNECTOR_TYPE),
    (N.EV_MODEL, R.REQUIRES, N.REQUIREMENT),
    (N.STATION, R.HAS_CONNECTOR, N.CONNECTOR_INSTANCE),
    (N.CONNECTOR_INSTANCE, R.HAS_TYPE, N.CONNECTOR_TYPE),
    (N.STATION, R.OPERATED_BY, N.OPERATOR),
    (N.REQUIREMENT, R.SUPPORTED_BY, N.SOURCE_PASSAGE),
    (N.SOURCE_PASSAGE, R.PART_OF, N.SOURCE_DOCUMENT),
    (N.SOURCE_RECORD, R.DESCRIBES, N.CONNECTOR_INSTANCE),
    (N.SOURCE_RECORD, R.DESCRIBES, N.STATION),
    (N.SOURCE_RECORD, R.DESCRIBES, N.OPERATOR),
    (N.SOURCE_RECORD, R.DERIVED_FROM, N.SOURCE_DOCUMENT),
    # demo vehicle provenance (assumption document)
    (N.EV_MODEL, R.DERIVED_FROM, N.SOURCE_DOCUMENT),
}
ALLOWED_EDGES = {(a.value, b.value, c.value) for a, b, c in ALLOWED_EDGES}

# Node types that must have an incoming DESCRIBES edge (infrastructure entities).
PROVENANCE_REQUIRED = {N.CONNECTOR_INSTANCE.value, N.STATION.value, N.OPERATOR.value}

CONNECTOR_VOCAB = {
    "TYPE_EF": {"label": "Type E/F (domestic socket)", "current": "AC"},
    "TYPE_2": {"label": "Type 2 (IEC 62196-2)", "current": "AC"},
    "COMBO_CCS": {"label": "Combo CCS (CCS2)", "current": "DC"},
    "CHADEMO": {"label": "CHAdeMO", "current": "DC"},
    "OTHER": {"label": "Other / unspecified connector", "current": "UNKNOWN"},
}


def pdc_node(pdc_id: str) -> str: return f"PDC::{pdc_id}"
def station_node(station_id: str) -> str: return f"STN::{station_id}"
def operator_node(key: str) -> str: return f"OP::{key}"
def connector_type_node(code: str) -> str: return f"CT::{code}"
def dataset_doc_node(sha256: str) -> str: return f"DOC::irve::{sha256[:12]}"
def record_node(sha256: str, row: int) -> str: return f"REC::{sha256[:12]}::row{int(row)}"
