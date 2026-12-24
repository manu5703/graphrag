import json

import pytest

import schema
from config import load_settings

S = load_settings(environ={})
TAXONOMY = json.loads(S.taxonomy_path.read_text())
LABELS = json.loads(S.doc_labels_path.read_text())["documents"]

DOC = {
    "doc_id": "SOP-1042@3",
    "doc_number": "SOP-1042",
    "title": "In-process sampling plan for granulation",
    "version": "3",
    "status": "effective",
    "effective_date": "2025-11-03",
}


def test_valid_document_passes():
    schema.validate_node("Document", DOC)
    schema.validate_node("Document", {**DOC, "effective_date": None, "indexed": True, "content_hash": "abc"})


@pytest.mark.parametrize(
    "label, props",
    [
        ("Chunk", {}),
        ("Document", {**DOC, "author": "x"}),
        ("Document", {k: v for k, v in DOC.items() if k != "title"}),
        ("Document", {**DOC, "status": "obsolete"}),
        ("Document", {**DOC, "doc_id": "SOP-1042@2"}),
        ("Document", {**DOC, "version": 3}),
        ("Document", {**DOC, "indexed": 1}),
        ("ProcessNode", {"id": "x", "name": "X", "level": "substep"}),
    ],
)
def test_invalid_nodes_rejected(label, props):
    with pytest.raises(schema.SchemaError):
        schema.validate_node(label, props)


def test_relationships():
    schema.validate_rel("SUPERSEDES", "Document", "Document")
    schema.validate_rel("REFERENCES", "Document", "Document", {"ref_number": "SOP-1080"})
    for bad in [
        ("MENTIONS", "Document", "Document", None),
        ("BELONGS_TO", "Site", "ProcessNode", None),
        ("REFERENCES", "Document", "Document", None),
        ("SUPERSEDES", "Document", "Document", {"ref_number": "x"}),
    ]:
        with pytest.raises(schema.SchemaError):
            schema.validate_rel(*bad)


def test_doc_id_round_trip():
    assert schema.split_doc_id(schema.doc_id("SOP-1090", "0.3")) == ("SOP-1090", "0.3")
    with pytest.raises(schema.SchemaError):
        schema.split_doc_id("SOP-1090")


def test_neo4j_constraints_cover_every_label():
    assert len(schema.NEO4J_CONSTRAINTS) == len(schema.NODE_PROPERTIES)
    assert any("(n.corpus, n.doc_id) IS UNIQUE" in c for c in schema.NEO4J_CONSTRAINTS)
    assert len(schema.NEO4J_LEGACY_CONSTRAINTS) == len(schema.NODE_KEYS)
    # New and legacy names differ, so dropping the old ones never drops the new ones.
    new_names = {c.split()[2] for c in schema.NEO4J_CONSTRAINTS}
    assert new_names.isdisjoint({c.split()[2] for c in schema.NEO4J_LEGACY_CONSTRAINTS})


def test_tag_schema_enums_match_taxonomy():
    out = schema.tag_output_schema(TAXONOMY)
    props = out["properties"]
    assert props["sites"]["items"]["enum"] == TAXONOMY["sites"]
    assert props["product_generations"]["items"]["enum"] == TAXONOMY["product_generations"]
    assert props["equipment"]["items"]["enum"] == [e["id"] for e in TAXONOMY["equipment"]]
    assert out["additionalProperties"] is False
    leaves = props["process_node"]["enum"]
    assert "tablet.granulation.wet_granulation" in leaves
    assert "tablet" not in leaves and "tablet.granulation" not in leaves
    assert len(leaves) == 10


def test_ground_truth_labels_fit_chunk_metadata():
    leaves = set(schema.leaf_process_ids(TAXONOMY))
    for stem, lab in LABELS.items():
        meta = {
            "chunk_id": f"{schema.doc_id(lab['doc_number'], lab['version'])}#1",
            "doc_id": schema.doc_id(lab["doc_number"], lab["version"]),
            "doc_number": lab["doc_number"],
            "version": lab["version"],
            "status": lab["status"],
            "sites": lab["sites"],
            "products": lab["product_generations"],
            "process_node": lab["process_node"],
            "equipment": lab["equipment"],
            "section": "1",
            "heading_path": f"{lab['doc_number']} > 1 Purpose",
        }
        schema.validate_chunk_metadata(meta)
        assert lab["process_node"] in leaves, stem


def test_filterable_fields_exist():
    assert set(schema.FILTERABLE_METADATA) <= set(schema.CHUNK_METADATA)
