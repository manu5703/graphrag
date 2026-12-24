import json
from copy import deepcopy

import pytest

import load_graph as lg
import schema
from config import load_settings

S = load_settings(environ={})
TAXONOMY = json.loads(S.taxonomy_path.read_text())
TAGS = {"sites": ["Nordhavn"], "product_generations": ["Gen1"], "process_node": "tablet.granulation.wet_granulation", "equipment": ["HSG-200"]}


def entry(doc_id, status="effective", refs=(), supersedes=None, tags=TAGS, effective_date="2026-01-01"):
    number, version = doc_id.split("@")
    return {"doc_id": doc_id, "doc_number": number, "title": f"T {number}", "version": version, "status": status,
            "effective_date": effective_date, "supersedes": supersedes, "content_hash": "h", "references": list(refs),
            "tags": tags, "tagger": "gold", "flagged": False, "error": None}


def registry(*entries):
    return {e["doc_id"]: e for e in entries}


class FakeGraph:
    """Records the queries it is given and returns nothing."""

    backend = "fake"

    def __init__(self):
        self.queries = []

    def run(self, query, params=None):
        self.queries.append(query)
        return []


def test_resolve_reference_prefers_effective_then_newest():
    v = lambda doc_id, status: {"doc_id": doc_id, "status": status, "version": doc_id.split("@")[1]}
    assert lg.resolve_reference("SOP-1", [v("SOP-1@2", "retired"), v("SOP-1@3", "effective")]) == "SOP-1@3"
    assert lg.resolve_reference("SOP-1", [v("SOP-1@2", "retired"), v("SOP-1@10", "retired")]) == "SOP-1@10"  # numeric, not text
    assert lg.resolve_reference("SOP-1", [v("SOP-1@0.3", "draft")]) == "SOP-1@0.3"
    with pytest.raises(lg.GraphError):
        lg.resolve_reference("SOP-9", [])
    with pytest.raises(lg.GraphError):
        lg.resolve_reference("SOP-1", [v("SOP-1@1", "effective"), v("SOP-1@2", "effective")])


def test_build_desired_nodes_and_edges():
    reg = registry(
        entry("SOP-1@2", status="retired"),
        entry("SOP-1@3", supersedes="SOP-1@2"),
        entry("SOP-2@1", refs=["SOP-1"], status="draft", effective_date=None),
    )
    g = lg.build_desired(TAXONOMY, reg, indexed={"SOP-1@3"})
    assert ("ProcessNode", "tablet") in g.nodes and ("Equipment", "TSG-30") in g.nodes
    assert g.nodes[("Document", "SOP-1@3")]["indexed"] is True and g.nodes[("Document", "SOP-1@2")]["indexed"] is False
    assert "effective_date" not in g.nodes[("Document", "SOP-2@1")]  # null dropped
    assert ("REFERENCES", ("Document", "SOP-2@1"), ("Document", "SOP-1@3"), (("ref_number", "SOP-1"),)) in g.edges
    assert ("SUPERSEDES", ("Document", "SOP-1@3"), ("Document", "SOP-1@2"), ()) in g.edges
    child = ("CHILD_OF", ("ProcessNode", "tablet.granulation.wet_granulation"), ("ProcessNode", "tablet.granulation"), ())
    assert child in g.edges


def test_flagged_or_unknown_values_rejected():
    bad = entry("SOP-1@1")
    bad["flagged"], bad["tags"], bad["error"] = True, None, "x"
    with pytest.raises(lg.GraphError, match="flagged"):
        lg.build_desired(TAXONOMY, registry(bad), set())
    with pytest.raises(lg.GraphError, match="endpoint"):
        lg.build_desired(TAXONOMY, registry(entry("SOP-1@1", tags={**TAGS, "sites": ["Atlantis"]})), set())
    with pytest.raises(schema.SchemaError):
        lg.build_desired(TAXONOMY, registry(entry("SOP-1@1", status="obsolete")), set())


def test_diff_tag_change_new_version_and_removal():
    old = lg.build_desired(TAXONOMY, registry(entry("SOP-1@1"), entry("SOP-2@1", refs=["SOP-1"]), entry("SOP-3@1")), set())
    new = lg.build_desired(TAXONOMY, registry(
        entry("SOP-1@1", status="retired"),
        entry("SOP-1@2", supersedes="SOP-1@1"),                        # new version
        entry("SOP-2@1", refs=["SOP-1"], tags={**TAGS, "sites": ["Riverton"]}),  # tag change
    ), set())                                                            # SOP-3 removed
    d = lg.diff(new, old)
    assert ("Document", "SOP-1@2") in d.upsert_nodes and ("Document", "SOP-1@1") in d.upsert_nodes
    assert d.delete_nodes == [("Document", "SOP-3@1")]
    ref = lambda t: ("REFERENCES", ("Document", "SOP-2@1"), ("Document", t), (("ref_number", "SOP-1"),))
    assert ref("SOP-1@1") in d.delete_edges and ref("SOP-1@2") in d.create_edges  # re-pointed
    assert ("APPLIES_TO_SITE", ("Document", "SOP-2@1"), ("Site", "Riverton"), ()) in d.create_edges
    assert ("APPLIES_TO_SITE", ("Document", "SOP-2@1"), ("Site", "Nordhavn"), ()) in d.delete_edges
    assert lg.diff(new, deepcopy(new)).empty()


def test_apply_issues_grouped_parameterized_writes():
    desired = lg.build_desired(TAXONOMY, registry(entry("SOP-1@1")), set())
    fake = FakeGraph()
    lg.apply(fake, desired, lg.diff(desired, lg.Graph()))
    assert any(q.startswith("UNWIND $rows AS row MERGE (n:Document {corpus: $corpus, doc_id: row.key})") for q in fake.queries)
    assert any("MERGE (a)-[r:BELONGS_TO]->(b)" in q for q in fake.queries)
    assert all("$" in q for q in fake.queries)  # values always go in as parameters
