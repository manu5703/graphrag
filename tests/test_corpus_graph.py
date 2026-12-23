"""Corpus isolation in the graph. Unit tests need no Neo4j; the last test runs only when it is up."""

import json
import re

import pytest

import load_graph as lg
import retrieval
import schema
from config import load_settings

S = load_settings(environ={})
TAXONOMY = json.loads(S.taxonomy_path.read_text())
TAGS = {"sites": ["Nordhavn"], "product_generations": ["Gen1"], "process_node": "tablet.granulation.wet_granulation",
        "equipment": ["HSG-200"]}

# A node pattern: optional variable, optional label, optional property map.
NODE = re.compile(r"\(\s*(\w*)\s*(:\w+)?\s*(\{[^}]*\})?\s*\)")


def unscoped_patterns(query: str) -> list[str]:
    """Labelled or property-matched node patterns that don't pin the corpus.

    Bare variables like (d) refer to a node matched earlier, and () is the far end of a
    relationship from a pinned node; edges never cross corpora, so both are safe.
    """
    return [m.group(0) for m in NODE.finditer(query)
            if (m.group(2) or m.group(3)) and "corpus: $corpus" not in (m.group(3) or "")]


def entry(doc_id, supersedes=None, status="effective"):
    number, version = doc_id.split("@")
    return {"doc_id": doc_id, "doc_number": number, "title": f"T {number}", "version": version, "status": status,
            "effective_date": "2026-01-01", "supersedes": supersedes, "content_hash": "h", "references": [],
            "tags": TAGS, "tagger": "gold", "flagged": False, "error": None}


class Recorder:
    """Raw client that records (query, params) and answers count queries with 0."""

    backend = "fake"

    def __init__(self, legacy=0):
        self.calls, self.legacy = [], legacy

    def run(self, query, params=None):
        self.calls.append((query, params or {}))
        if query == lg.LEGACY_COUNT:
            return [{"c": self.legacy}]
        return [{"c": 0}] if "count(" in query else []


# ---------- CorpusGraph ----------

def test_corpus_graph_adds_corpus_and_refuses_unscoped_queries():
    raw = Recorder()
    g = lg.CorpusGraph(raw, "real")
    g.run("MATCH (n:Site {corpus: $corpus}) RETURN n", {"x": 1})
    assert raw.calls[-1][1] == {"x": 1, "corpus": "real"}
    with pytest.raises(lg.GraphError, match="not limited to a corpus"):
        g.run("MATCH (n) DETACH DELETE n")
    for statement in (*schema.NEO4J_CONSTRAINTS, *schema.NEO4J_LEGACY_CONSTRAINTS, lg.LEGACY_COUNT):
        g.run(statement)  # schema admin is global by design


def test_caller_cannot_override_the_corpus():
    raw = Recorder()
    lg.CorpusGraph(raw, "synthetic").run("MATCH (n {corpus: $corpus}) RETURN n", {"corpus": "real"})
    assert raw.calls[-1][1]["corpus"] == "synthetic"


# ---------- every query is pinned to the corpus ----------

RETRIEVAL_QUERIES = [retrieval.SCOPE_OPTIONS, retrieval.DOCS_IN_SCOPE, retrieval.REFERENCED_BY,
                     retrieval.REFERS_TO, retrieval.SUPERSEDED_BY]


@pytest.mark.parametrize("query", RETRIEVAL_QUERIES)
def test_retrieval_queries_pin_every_node_to_the_corpus(query):
    assert "$corpus" in query and unscoped_patterns(query) == []


def test_load_graph_queries_pin_every_node_to_the_corpus():
    old = lg.build_desired(TAXONOMY, {e["doc_id"]: e for e in [entry("SOP-1@1"), entry("SOP-2@1")]}, set())
    new = lg.build_desired(TAXONOMY, {e["doc_id"]: e for e in [entry("SOP-1@1", status="retired"),
                                                               entry("SOP-1@2", supersedes="SOP-1@1")]}, set())
    d = lg.diff(new, old)
    assert d.upsert_nodes and d.delete_nodes and d.create_edges and d.delete_edges  # exercise every write
    raw = Recorder()
    g = lg.CorpusGraph(raw, "synthetic")
    lg.apply(g, new, d)
    lg.read_current(g)
    lg.stats(g)
    lg.sync(g, new, dry_run=True)
    queries = [q for q, _ in raw.calls if q not in lg.GLOBAL_QUERIES]
    assert queries and all("$corpus" in q for q in queries)
    assert {q: unscoped_patterns(q) for q in queries if unscoped_patterns(q)} == {}


def test_upsert_keeps_the_corpus_after_replacing_properties():
    raw = Recorder()
    g = lg.Graph()
    g.add_node("Site", {"name": "Nordhavn"})
    lg.apply(lg.CorpusGraph(raw, "real"), g, lg.Diff(upsert_nodes=[("Site", "Nordhavn")]))
    query = raw.calls[0][0]
    assert "SET n = row.props, n.corpus = $corpus" in query  # SET n = ... alone would drop it


def test_read_current_strips_the_corpus_property():
    class OneSite(Recorder):
        def run(self, query, params=None):
            return [{"p": {"name": "Nordhavn", "corpus": "real"}}] if query.startswith("MATCH (n:Site") else []

    current = lg.read_current(lg.CorpusGraph(OneSite(), "real"))
    assert current.nodes == {("Site", "Nordhavn"): {"name": "Nordhavn"}}


def test_sync_refuses_while_legacy_nodes_exist():
    with pytest.raises(lg.GraphError, match="adopt-legacy"):
        lg.sync(lg.CorpusGraph(Recorder(legacy=52), "synthetic"), lg.Graph(), dry_run=True)


def test_sync_drops_legacy_constraints_before_creating_composite_ones():
    raw = Recorder()
    raw.backend = "neo4j"
    lg.sync(lg.CorpusGraph(raw, "synthetic"), lg.Graph())
    queries = [q for q, _ in raw.calls]
    drops = [queries.index(q) for q in schema.NEO4J_LEGACY_CONSTRAINTS]
    creates = [queries.index(q) for q in schema.NEO4J_CONSTRAINTS]
    assert max(drops) < min(creates)


# ---------- real Neo4j: two corpora side by side ----------

@pytest.fixture(scope="module")
def neo4j():
    try:
        raw = lg.make_graph_client(S).client
        raw.run("RETURN 1")
    except Exception as e:  # no password, not installed, or not running
        pytest.skip(f"Neo4j not available: {e}")
    yield raw
    raw.run("MATCH (n {corpus: 'pytest_isolation'}) DETACH DELETE n")
    raw.close()


def test_two_corpora_with_the_same_keys_do_not_touch_each_other(neo4j):
    synthetic = lg.CorpusGraph(neo4j, "synthetic")
    other = lg.CorpusGraph(neo4j, "pytest_isolation")
    before = lg.read_current(synthetic)
    if not before.nodes:
        pytest.skip("synthetic graph is empty: run python load_graph.py")

    # Same taxonomy keys as synthetic (Site "Nordhavn", ProcessNode ids) and a doc_id it also has.
    desired = lg.build_desired(TAXONOMY, {e["doc_id"]: e for e in [entry("SOP-1042@3"), entry("SOP-9999@1")]}, set())
    lg.sync(other, desired)
    assert lg.diff(desired, lg.read_current(other)).empty()
    assert lg.read_current(synthetic) == before  # untouched by the other corpus's load

    # Removing everything from the other corpus deletes only its nodes.
    lg.sync(other, lg.Graph())
    assert lg.read_current(other).nodes == {}
    assert lg.read_current(synthetic) == before
