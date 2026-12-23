"""Runs only when Neo4j is up and loaded (python load_graph.py); skipped otherwise."""

import json

import pytest

import load_graph as lg
import retrieval
from config import load_settings

S = load_settings()
QUESTIONS = [json.loads(l) for l in S.questions_path.read_text().splitlines() if l.strip()]
LABELS = json.loads(S.doc_labels_path.read_text())["documents"]


@pytest.fixture(scope="module")
def graph():
    try:
        client = lg.make_graph_client(S)
        client.client.run("RETURN 1")  # the raw driver: a connectivity check needs no corpus
    except Exception as e:  # no password, not installed, or not running
        pytest.skip(f"Neo4j not available: {e}")
    if client.run("MATCH (d:Document {corpus: $corpus}) RETURN count(d) AS c")[0]["c"] == 0:
        pytest.skip("graph is empty: run python load_graph.py")
    return client


def by_id(qid):
    return next(q for q in QUESTIONS if q["id"] == qid)


def test_graph_matches_desired_state(graph):
    assert lg.diff(lg.load_desired(S), lg.read_current(graph)).empty()


@pytest.mark.parametrize("qid", ["q20", "q23"])
def test_referenced_by_matches_eval(graph, qid):
    q = by_id(qid)
    target = q["graph_check"].split(":")[1]
    expected = sorted(f"{x['doc_number']}@{x['version']}" for x in q["expected"])
    assert retrieval.referenced_by(graph, target) == expected


def test_superseded_by_and_refers_to(graph):
    assert retrieval.superseded_by(graph, "SOP-1020") == ["SOP-1021@1"]
    refs = retrieval.refers_to(graph, "SOP-1070@3")
    assert [r["ref_number"] for r in refs] == by_id("q22")["must_contain"]
    assert all(r["doc_id"] != "SOP-1042@2" for r in retrieval.refers_to(graph, "SOP-1101@1"))  # points at v3


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["needs_clarification"]], ids=lambda q: q["id"])
def test_clarification_options_come_from_graph(graph, q):
    exp = q["expected"][0]
    node = LABELS[f"{exp['doc_number']}_v{exp['version']}"]["process_node"]
    opts = retrieval.scope_options(graph, node, q["scope_given"]["site"], q["scope_given"]["product"])
    if "site" in q["clarify_on"]:
        assert opts["sites"] == sorted(q["valid_options"]["site"])
    if "product" in q["clarify_on"]:
        assert opts["products"] == sorted(q["valid_options"]["product"])


# ---------- graph mode's clarification rule against the whole eval set ----------

import graph_rag  # noqa: E402

ANSWERABLE = [q for q in QUESTIONS if q["answerable"]]


def eval_check(q):
    """The scope check as it should come out for q: step from the expected doc's labels, scope as given."""
    exp = q["expected"][0]
    node = LABELS[f"{exp['doc_number']}_v{exp['version']}"]["process_node"]
    given = q["scope_given"]
    return graph_rag.ScopeCheck(node, given["site"], given["product"], None, q["category"] == "history",
                                list(dict.fromkeys(graph_rag.DOC_NUMBER.findall(q["question"]))))


BM25 = retrieval.BM25Index.load(S.bm25_path) if S.bm25_path.exists() else None


@pytest.mark.parametrize("q", ANSWERABLE, ids=[q["id"] for q in ANSWERABLE])
def test_rule_asks_exactly_when_the_eval_expects(graph, q):
    res = graph_rag.resolve_scope(graph, eval_check(q))
    if res.open:
        # Second stage, as run() does it, with the expected section standing in for the top search hit.
        if BM25 is None:
            pytest.skip("no BM25 index: run python index.py")
        exp = q["expected"][0]
        split = graph_rag.split_by(BM25.chunk(f"{exp['doc_number']}@{exp['version']}#{exp['section']}").text, res.open)
        if split:
            res.action, res.ask = "ask", split
    if q["needs_clarification"]:
        assert res.action == "ask"
        assert sorted(res.ask) == sorted(q["clarify_on"])
        assert {d: sorted(v) for d, v in res.ask.items()} == {d: sorted(v) for d, v in q["valid_options"].items()}
        res = graph_rag.resolve_scope(graph, eval_check(q), reply=q["clarification_reply"])
    assert res.action == "search", res
    if res.doc_numbers is not None and q["category"] != "graph":
        # The graph scope must contain every document the answer needs.
        assert {e["doc_number"] for e in q["expected"]} <= set(res.doc_numbers)


def test_lakeshore_drying_is_not_found_from_the_graph(graph):
    check = graph_rag.ScopeCheck("tablet.granulation.fluid_bed_drying", "Lakeshore", None, None, False)
    assert graph_rag.resolve_scope(graph, check).action == "not_found"
