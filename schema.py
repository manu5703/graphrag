"""Fixed graph schema and chunk-metadata contract. Curated: change only after review.

Design notes:
- One Document node per version, keyed by doc_id = "SOP-1042@3". SUPERSEDES
  links two versions, so a doc_number alone cannot be the key.
- Text cites a doc number, not a version. A REFERENCES edge points at the
  latest version of the cited number and stores ref_number, so load_graph.py
  can re-point it when a new version arrives.
- README's ProcessStep entity is a ProcessNode with level "step".
- The LLM never adds labels or values: tag_output_schema() limits it to taxonomy
  values with JSON-schema enums.
- Every node in the database also carries CORPUS_PROPERTY ("synthetic" or "real").
  It partitions one database between corpora; it is not part of the model below,
  so load_graph.py adds it on write and strips it on read. Keys are unique per corpus.

Run `python schema.py` to print the schema and the tag output schema.
"""

from __future__ import annotations

import json
from typing import Any

# label -> {property: python type}; KEYS marks the unique key per label.
NODE_PROPERTIES: dict[str, dict[str, type | tuple[type, ...]]] = {
    "Document": {
        "doc_id": str,
        "doc_number": str,
        "title": str,
        "version": str,
        "status": str,
        "effective_date": (str, type(None)),
        "content_hash": str,
        "indexed": bool,
    },
    "ProcessNode": {"id": str, "name": str, "level": str},
    "Site": {"name": str},
    "ProductGeneration": {"name": str},
    "Equipment": {"id": str, "name": str},
}
NODE_KEYS: dict[str, str] = {
    "Document": "doc_id",
    "ProcessNode": "id",
    "Site": "name",
    "ProductGeneration": "name",
    "Equipment": "id",
}
# Properties that may be absent when a node is first written.
OPTIONAL_PROPERTIES: dict[str, set[str]] = {"Document": {"content_hash", "indexed"}}

STATUSES = ("draft", "effective", "retired")
PROCESS_LEVELS = ("area", "process", "step")

# relationship -> allowed (from_label, to_label) pairs, plus edge properties.
RELATIONSHIPS: dict[str, tuple[tuple[str, str], ...]] = {
    "BELONGS_TO": (("Document", "ProcessNode"),),
    "CHILD_OF": (("ProcessNode", "ProcessNode"),),
    "APPLIES_TO_SITE": (("Document", "Site"),),
    "APPLIES_TO_PRODUCT": (("Document", "ProductGeneration"),),
    "USES_EQUIPMENT": (("Document", "Equipment"),),
    "REFERENCES": (("Document", "Document"),),
    "SUPERSEDES": (("Document", "Document"),),  # newer -> older
}
EDGE_PROPERTIES: dict[str, dict[str, type]] = {"REFERENCES": {"ref_number": str}}

# Every chunk in S3 Vectors and BM25 carries these. doc_id is the graph key.
CHUNK_METADATA: dict[str, type] = {
    "chunk_id": str,  # "<doc_id>#<section>", e.g. "SOP-1042@3#5.2"
    "doc_id": str,
    "doc_number": str,
    "version": str,
    "status": str,
    "sites": list,
    "products": list,
    "process_node": str,
    "equipment": list,
    "section": str,
    "heading_path": str,  # "SOP-1042 > 5 Procedure > 5.2 Number of sampling locations"
}
# Metadata used in query-time filters (scope and version control).
FILTERABLE_METADATA = ("doc_number", "status", "sites", "products", "process_node")

CORPUS_PROPERTY = "corpus"

# Neo4j only. Neptune has no constraints, so load_graph.py upserts with MERGE on (corpus, key).
# Composite uniqueness: the same key (a Site name, a ProcessNode id) may exist once per corpus.
NEO4J_CONSTRAINTS: tuple[str, ...] = tuple(
    f"CREATE CONSTRAINT {label.lower()}_{CORPUS_PROPERTY}_{key} IF NOT EXISTS "
    f"FOR (n:{label}) REQUIRE (n.{CORPUS_PROPERTY}, n.{key}) IS UNIQUE"
    for label, key in NODE_KEYS.items()
)
# Single-key constraints from before corpora. They would stop the second corpus from
# reusing a key, so load_graph.py drops them.
NEO4J_LEGACY_CONSTRAINTS: tuple[str, ...] = tuple(
    f"DROP CONSTRAINT {label.lower()}_{key} IF EXISTS" for label, key in NODE_KEYS.items()
)


class SchemaError(ValueError):
    pass


def doc_id(doc_number: str, version: str) -> str:
    return f"{doc_number}@{version}"


def split_doc_id(value: str) -> tuple[str, str]:
    number, sep, version = value.partition("@")
    if not sep or not number or not version:
        raise SchemaError(f"bad doc_id {value!r}, expected 'SOP-1234@3'")
    return number, version


def _type_ok(value: Any, expected: type | tuple[type, ...]) -> bool:
    types = expected if isinstance(expected, tuple) else (expected,)
    # bool is a subclass of int; keep them apart so True never passes as a number.
    if isinstance(value, bool) and bool not in types:
        return False
    return isinstance(value, types)


def validate_node(label: str, props: dict[str, Any]) -> None:
    """Raise SchemaError unless props fit the label exactly."""
    if label not in NODE_PROPERTIES:
        raise SchemaError(f"unknown node label {label!r}")
    allowed = NODE_PROPERTIES[label]
    unknown = set(props) - set(allowed)
    if unknown:
        raise SchemaError(f"{label}: unknown properties {sorted(unknown)}")
    missing = set(allowed) - set(props) - OPTIONAL_PROPERTIES.get(label, set())
    if missing:
        raise SchemaError(f"{label}: missing properties {sorted(missing)}")
    for name, value in props.items():
        if not _type_ok(value, allowed[name]):
            raise SchemaError(f"{label}.{name}: bad type {type(value).__name__}")
    if label == "Document":
        if props["status"] not in STATUSES:
            raise SchemaError(f"Document.status must be one of {STATUSES}")
        if (props["doc_number"], props["version"]) != split_doc_id(props["doc_id"]):
            raise SchemaError("Document.doc_id must equal doc_number@version")
    if label == "ProcessNode" and props["level"] not in PROCESS_LEVELS:
        raise SchemaError(f"ProcessNode.level must be one of {PROCESS_LEVELS}")


def validate_rel(rel_type: str, from_label: str, to_label: str, props: dict[str, Any] | None = None) -> None:
    """Raise SchemaError unless the relationship type and endpoints are allowed."""
    if rel_type not in RELATIONSHIPS:
        raise SchemaError(f"unknown relationship {rel_type!r}")
    if (from_label, to_label) not in RELATIONSHIPS[rel_type]:
        raise SchemaError(f"{rel_type} not allowed from {from_label} to {to_label}")
    props = props or {}
    allowed = EDGE_PROPERTIES.get(rel_type, {})
    if set(props) != set(allowed):
        raise SchemaError(f"{rel_type}: properties must be exactly {sorted(allowed)}")
    for name, value in props.items():
        if not _type_ok(value, allowed[name]):
            raise SchemaError(f"{rel_type}.{name}: bad type")


def validate_chunk_metadata(meta: dict[str, Any]) -> None:
    if set(meta) != set(CHUNK_METADATA):
        raise SchemaError(f"chunk metadata keys differ: {sorted(set(meta) ^ set(CHUNK_METADATA))}")
    for name, expected in CHUNK_METADATA.items():
        if not _type_ok(meta[name], expected):
            raise SchemaError(f"chunk.{name}: bad type {type(meta[name]).__name__}")
    if meta["status"] not in STATUSES:
        raise SchemaError("chunk.status not allowed")
    if (meta["doc_number"], meta["version"]) != split_doc_id(meta["doc_id"]):
        raise SchemaError("chunk.doc_id must equal doc_number@version")


def leaf_process_ids(taxonomy: dict[str, Any]) -> list[str]:
    """Ids of the lowest process-tree nodes; documents attach to these."""
    out: list[str] = []

    def walk(nodes: list[dict[str, Any]]) -> None:
        for node in nodes:
            if node.get("children"):
                walk(node["children"])
            else:
                out.append(node["id"])

    walk(taxonomy["process_tree"])
    return out


def tag_output_schema(taxonomy: dict[str, Any]) -> dict[str, Any]:
    """JSON schema for tag.py's structured LLM output, values restricted to the taxonomy."""

    def enum_list(values: list[str]) -> dict[str, Any]:
        if not values:  # a field this taxonomy doesn't use (the real corpus has no sites): must stay empty
            return {"type": "array", "items": {"type": "string"}, "maxItems": 0}
        return {"type": "array", "items": {"type": "string", "enum": values}, "minItems": 1, "uniqueItems": True}

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["sites", "product_generations", "process_node", "equipment"],
        "properties": {
            "sites": enum_list(list(taxonomy["sites"])),
            "product_generations": enum_list(list(taxonomy["product_generations"])),
            "process_node": {"type": "string", "enum": leaf_process_ids(taxonomy)},
            "equipment": {**enum_list([e["id"] for e in taxonomy["equipment"]]), "minItems": 0}
            if taxonomy["equipment"] else enum_list([]),
        },
    }


if __name__ == "__main__":
    from config import get_settings

    taxonomy = json.loads(get_settings().taxonomy_path.read_text())
    print("Nodes:")
    for label, props in NODE_PROPERTIES.items():
        print(f"  (:{label} {{{', '.join(p + ('*' if p == NODE_KEYS[label] else '') for p in props)}}})")
    print("Relationships:")
    for rel, pairs in RELATIONSHIPS.items():
        for a, b in pairs:
            print(f"  ({a})-[:{rel}]->({b})")
    print("Tag output schema:")
    print(json.dumps(tag_output_schema(taxonomy), indent=2))
