"""Guided GraphRAG tests: scope resolution, tools, the run flow. Fake graph, fake Bedrock, no Strands calls."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

import graph_rag as gr
import retrieval
from config import load_settings
from retrieval import NOT_FOUND, BM25Index, LocalVectorStore, Retriever, tokenize

S = load_settings(environ={})
TAXONOMY = json.loads(S.taxonomy_path.read_text())
ALL_SITES = ["Nordhavn", "Riverton", "Lakeshore"]
BOTH = ["Gen1", "Gen2"]
WET, DRY, WEIGH, MILL = ("tablet.granulation.wet_granulation", "tablet.granulation.fluid_bed_drying",
                         "tablet.dispensing.weighing", "tablet.granulation.milling")


def doc(doc_id, status, node, sites, products, equipment=(), refs=None, supersedes=None):
    return {"doc_id": doc_id, "status": status, "node": node, "sites": sites, "products": products,
            "equipment": list(equipment), "refs": refs or {}, "supersedes": supersedes}


# A small model of the real corpus: the same traps, a fraction of the size.
DOCS = [
    doc("SOP-1101@1", "effective", WET, ["Nordhavn"], ["Gen1"], ["HSG-200"], {"SOP-1042": "SOP-1042@3", "SOP-1010": "SOP-1010@2"}),
    doc("SOP-1102@1", "effective", WET, ["Nordhavn"], ["Gen2"], ["TSG-30"], {"SOP-1042": "SOP-1042@3"}),
    doc("SOP-1201@1", "effective", WET, ["Riverton"], ["Gen1"], ["HSG-200"], {"SOP-1042": "SOP-1042@3", "SOP-1010": "SOP-1010@2"}),
    doc("SOP-1202@2", "effective", WET, ["Riverton"], ["Gen2"], ["TSG-30"], {"SOP-1042": "SOP-1042@3"}),
    doc("SOP-1202@1", "retired", WET, ["Riverton"], ["Gen2"], ["TSG-30"]),
    doc("SOP-1301@1", "effective", WET, ["Lakeshore"], ["Gen1"], ["HSG-200"], {"SOP-1080": "SOP-1080@2"}),
    doc("SOP-1090@0.3", "draft", WET, ["Nordhavn"], ["Gen2"], ["TSG-30"]),
    doc("SOP-1110@1", "effective", DRY, ["Nordhavn"], BOTH, ["FBD-500"]),
    doc("SOP-1210@1", "effective", DRY, ["Riverton"], BOTH, ["FBD-500"]),
    doc("SOP-1001@4", "effective", WEIGH, ALL_SITES, BOTH, ["BAL-01"]),
    doc("SOP-1042@3", "effective", "quality.sampling.in_process_sampling", ALL_SITES, BOTH, supersedes="SOP-1042@2"),
    doc("SOP-1042@2", "retired", "quality.sampling.in_process_sampling", ALL_SITES, BOTH),
    doc("SOP-1010@2", "effective", "cleaning.equipment_cleaning.granulator_cleaning", ALL_SITES, ["Gen1"], ["HSG-200"]),
    doc("SOP-1080@2", "effective", "quality.deviations.deviation_handling", ALL_SITES, BOTH),
    doc("SOP-1020@3", "retired", MILL, ALL_SITES, BOTH, ["MIL-10"], {"SOP-1021": "SOP-1021@1"}),
    doc("SOP-1021@1", "effective", MILL, ALL_SITES, BOTH, ["MIL-10"], supersedes="SOP-1020@3"),
]


class FakeGraph:
    """Answers the five graph queries from DOCS, the way Neo4j would."""

    def __init__(self, docs=DOCS):
        self.docs = {d["doc_id"]: d for d in docs}
        self.queries = []

    def _in_scope(self, p):
        return [d for d in self.docs.values() if d["status"] == "effective" and d["node"] == p["node"]
                and (p["site"] is None or p["site"] in d["sites"])
                and (p["product"] is None or p["product"] in d["products"])
                and (p["equipment"] is None or p["equipment"] in d["equipment"])]

    def run(self, query, params):
        self.queries.append(query)
        if query is retrieval.SCOPE_OPTIONS:
            found = self._in_scope(params)
            return [{"sites": sorted({s for d in found for s in d["sites"]}),
                     "products": sorted({p for d in found for p in d["products"]})}]
        if query is retrieval.DOCS_IN_SCOPE:
            return [{"doc_id": d["doc_id"], "refs": sorted(t for t in d["refs"].values() if self.docs[t]["status"] == "effective")}
                    for d in sorted(self._in_scope(params), key=lambda d: d["doc_id"])]
        if query is retrieval.REFERENCED_BY:
            return [{"doc_id": d["doc_id"]} for d in sorted(self.docs.values(), key=lambda d: d["doc_id"])
                    if d["status"] == "effective" and params["number"] in d["refs"]]
        if query is retrieval.REFERS_TO:
            d = self.docs.get(params["doc_id"])
            return [{"ref_number": n, "doc_id": t} for n, t in sorted((d or {"refs": {}})["refs"].items())]
        if query is retrieval.SUPERSEDED_BY:
            return [{"doc_id": d["doc_id"]} for d in self.docs.values()
                    if d["supersedes"] and d["supersedes"].split("@")[0] == params["number"]]
        raise AssertionError(f"unexpected query {query[:40]}")


def check(node=None, site=None, product=None, equipment=None, history=False, doc_numbers=()):
    return gr.ScopeCheck(node, site, product, equipment, history, list(doc_numbers))


# ---------- scope resolution ----------

def test_asks_site_and_product_with_graph_options():
    res = gr.resolve_scope(FakeGraph(), check(WET))
    assert res.action == "ask"
    assert res.ask == {"site": sorted(ALL_SITES), "product": BOTH}
    assert gr.clarification_text(res.ask) == (
        "The answer depends on the site (Lakeshore / Nordhavn / Riverton) and product generation (Gen1 / Gen2). Which do you mean?")


def test_reply_resolves_and_scope_includes_referenced_sops():
    res = gr.resolve_scope(FakeGraph(), check(WET), reply={"site": "Nordhavn", "product": "Gen2"})
    assert res.action == "search" and (res.site, res.product) == ("Nordhavn", "Gen2")
    assert res.from_reply == {"site": "Nordhavn", "product": "Gen2"}
    assert res.doc_numbers == ["SOP-1042", "SOP-1102"]  # the draft SOP-1090 never enters the scope


def test_a_chosen_site_narrows_the_product_options():
    res = gr.resolve_scope(FakeGraph(), check(WET), reply={"site": "Lakeshore"})
    assert res.action == "search" and res.filled == {"product": "Gen1"}  # Lakeshore makes only Gen1


def test_equipment_implies_the_product():
    res = gr.resolve_scope(FakeGraph(), check(WET, equipment="TSG-30"))
    assert res.filled == {"product": "Gen2"}
    assert res.ask == {"site": ["Nordhavn", "Riverton"]}


def test_single_sop_steps_never_ask():
    res = gr.resolve_scope(FakeGraph(), check(WEIGH))
    assert res.action == "search" and res.ask == {} and res.doc_numbers == ["SOP-1001"]


def test_no_sop_for_the_given_site_is_not_found_with_a_graph_note():
    res = gr.resolve_scope(FakeGraph(), check(DRY, site="Lakeshore"))
    assert res.action == "not_found"
    assert res.note == "Effective SOPs for this step cover sites Nordhavn, Riverton and products Gen1, Gen2."


def test_one_sop_covering_both_products_leaves_the_product_open():
    res = gr.resolve_scope(FakeGraph(), check(DRY, site="Riverton"))
    assert res.action == "search" and res.ask == {} and res.open == {"product": BOTH}


def test_split_by_needs_two_values_in_the_text():
    assert gr.split_by("| Parameter | Gen1 | Gen2 |", {"product": BOTH}) == {"product": BOTH}
    assert gr.split_by("Mill within 12 hours. Gen2 granules too.", {"product": BOTH}) == {}
    assert gr.split_by("Gen10 and Gen2", {"product": BOTH}) == {}  # whole words only


def test_invalid_reply_asks_again():
    res = gr.resolve_scope(FakeGraph(), check(WET, product="Gen2"), reply={"site": "Lakeshore"})
    assert res.action == "ask" and res.ask == {"site": ["Nordhavn", "Riverton"]}


def test_named_sop_fixes_the_scope():
    res = gr.resolve_scope(FakeGraph(), check(WET, history=True, doc_numbers=["SOP-1202"]))
    assert res.action == "search" and res.doc_numbers == ["SOP-1202"]


def test_no_process_step_falls_back_to_the_metadata_filter():
    res = gr.resolve_scope(FakeGraph(), check(None, site="Riverton"))
    assert res.action == "search" and res.doc_numbers is None
    assert gr.search_filter(res, history=False) == retrieval.scope_filter("Riverton")


def test_unused_equipment_is_ignored():
    res = gr.resolve_scope(FakeGraph(), check(WEIGH, equipment="TSG-30"))
    assert res.equipment is None and res.doc_numbers == ["SOP-1001"]


def test_search_filter_by_doc_number_and_history():
    res = gr.Resolution("search", None, None, None, ["SOP-1202"])
    assert gr.search_filter(res, history=True) == {
        "$and": [{"status": {"$in": ["effective", "retired"]}}, {"doc_number": {"$in": ["SOP-1202"]}}]}


# ---------- scope check parsing ----------

def test_scope_check_keeps_only_stated_values_and_reads_sop_numbers():
    c = gr.ScopeCheck.from_reply({"site": "Mars", "product": "Gen2", "history": True},
                                 TAXONOMY, "What did SOP-1202 v1 say? See SOP-1202 and SOP-1042.", WET)
    assert (c.process_node, c.site, c.product, c.equipment, c.history) == (WET, None, None, None, True)
    assert c.doc_numbers == ["SOP-1202", "SOP-1042"]  # Gen2 dropped: the question never says it
    c = gr.ScopeCheck.from_reply({"site": "riverton", "product": "none", "history": False}, TAXONOMY,
                                 "Drying at Riverton?")
    assert c.site is None  # not an enum value (case matters for the enum)
    c = gr.ScopeCheck.from_reply({"site": "Riverton", "product": "Gen1", "history": False}, TAXONOMY,
                                 "At Riverton for gen1, which samples?")
    assert (c.site, c.product) == ("Riverton", "Gen1")


@pytest.mark.parametrize("question, expected", [
    ("What screw speed is used on the twin-screw granulator?", "TSG-30"),
    ("Can the HSG-200 be released after a changeover?", "HSG-200"),
    ("Which samples are taken on the granulator?", None),  # a bare "granulator" names no equipment
    ("Clean the high-shear granulator before the TSG-30", "HSG-200"),  # first mention wins
])
def test_find_equipment_by_code_or_name(question, expected):
    assert gr.find_equipment(TAXONOMY, question) == expected


def test_equipment_that_conflicts_with_the_stated_product_is_dropped():
    res = gr.resolve_scope(FakeGraph(), check(WET, site="Riverton", product="Gen1", equipment="TSG-30"))
    assert res.equipment is None and res.action == "search" and "SOP-1201" in res.doc_numbers


def test_search_filter_keeps_site_and_product_for_referenced_sops():
    res = gr.Resolution("search", "Nordhavn", "Gen2", None, ["SOP-1042", "SOP-1101", "SOP-1102"])
    flt = gr.search_filter(res, history=False)
    assert flt == {"$and": [{"status": {"$eq": "effective"}}, {"sites": {"$eq": "Nordhavn"}},
                            {"products": {"$eq": "Gen2"}}, {"doc_number": {"$in": ["SOP-1042", "SOP-1101", "SOP-1102"]}}]}
    gen1 = chunk_meta("SOP-1101@1#5.5", "effective", ["Nordhavn"], ["Gen1"])
    shared = chunk_meta("SOP-1042@3#5.4", "effective", ALL_SITES, BOTH)
    assert not retrieval.matches(gen1, flt) and retrieval.matches(shared, flt)


def test_scope_schema_has_no_process_step():
    props = gr.scope_schema(TAXONOMY)["properties"]
    assert "process_node" not in props  # the step comes from the search vote
    assert props["site"]["enum"] == ALL_SITES + ["none"]


def test_detect_step_is_a_majority_of_the_top_hits(retriever):
    node, votes, relevance = gr.detect_step(retriever, "LOD samples QC")
    assert node in votes and sum(votes.values()) == 2  # this fixture returns two hits
    assert relevance is None  # no reranker in this fixture: the relevance check is off


def test_irrelevant_question_is_not_found_before_any_llm_call(retriever, settings):
    retriever.reranker = FakeReranker(0.01)
    client = FakeClient([])
    result = gr.run("What filter pore size is used for sterile filtration?", **deps(retriever, settings, client, never_called))
    assert result["answer"] == NOT_FOUND and result["found"] is False and "0.010" in result["note"]
    assert client.requests == []  # no scope check, no agent, no answer call
    assert log_lines(settings)[0]["scope_check"]["relevance"] == 0.01


def test_relevant_question_passes_the_check(retriever, settings):
    retriever.reranker = FakeReranker(0.5)
    client = FakeClient([scope_reply()])
    assert gr.run("Which samples are taken on the granulator?",
                  **deps(retriever, settings, client, never_called))["status"] == "clarify"


# ---------- tools ----------

CHUNKS = [
    ("SOP-1201@1#5.5", "effective", ["Riverton"], ["Gen1"], [1.0, 0.0],
     "SOP-1201 v1 > 5.5 Sampling. LOD samples go to QC within the time in SOP-1042, section 5.4."),
    ("SOP-1042@3#5.4", "effective", ALL_SITES, BOTH, [0.0, 1.0], "SOP-1042 v3 > 5.4 Samples must reach QC within 2 hours."),
    ("SOP-1042@2#5.4", "retired", ALL_SITES, BOTH, [0.0, 1.0], "SOP-1042 v2 > 5.4 Samples must reach QC within 4 hours."),
    ("SOP-1202@1#5.5", "retired", ["Riverton"], ["Gen2"], [1.0, 0.1], "SOP-1202 v1 > 5.5 LOD samples every 45 min."),
    ("SOP-1202@2#5.5", "effective", ["Riverton"], ["Gen2"], [1.0, 0.2], "SOP-1202 v2 > 5.5 LOD samples every 20 min."),
    ("SOP-1090@0.3#5.1", "draft", ["Nordhavn"], ["Gen2"], [1.0, 0.3], "SOP-1090 v0.3 > 5.1 NIR replaces LOD samples."),
    ("SOP-1101@1#6", "effective", ["Nordhavn"], ["Gen1"], [0.5, 0.5], "SOP-1101 v1 > 6 References: SOP-1010, SOP-1042."),
    ("SOP-1201@1#6", "effective", ["Riverton"], ["Gen1"], [0.5, 0.5], "SOP-1201 v1 > 6 References: SOP-1010, SOP-1042."),
    ("SOP-1021@1#1", "effective", ALL_SITES, BOTH, [0.5, 0.5], "SOP-1021 v1 > 1 Purpose. Replaces SOP-1020."),
]


NODE_OF = {d["doc_id"]: d["node"] for d in DOCS}


def chunk_meta(chunk_id, status, sites, products):
    doc_id, section = chunk_id.split("#")
    number, version = doc_id.split("@")
    return {"chunk_id": chunk_id, "doc_id": doc_id, "doc_number": number, "version": version, "status": status,
            "sites": sites, "products": products, "process_node": NODE_OF.get(doc_id, WET), "equipment": [], "section": section,
            "heading_path": f"{number} v{version} > {section}"}


class FakeEmbedder:
    def embed(self, text, purpose="embed"):
        return [1.0, 0.0]


class FakeReranker:
    name = "fake"

    def __init__(self, score):
        self.value = score

    def score(self, question, texts):
        return [self.value] * len(texts)


@pytest.fixture
def retriever(tmp_path):
    store = LocalVectorStore(tmp_path / "vs.json")
    store.put([{"key": c[0], "data": {"float32": c[4]}, "metadata": {**chunk_meta(*c[:4]), "text": c[5]}} for c in CHUNKS])
    bm25 = BM25Index([c[0] for c in CHUNKS], [tokenize(c[5]) for c in CHUNKS], [c[5] for c in CHUNKS],
                     [chunk_meta(*c[:4]) for c in CHUNKS])
    return Retriever(store=store, embedder=FakeEmbedder(), bm25=bm25, top_k=2, candidates=9, rrf_k=60)


def box(retriever, flt=None, history=False):
    flt = flt or {"$and": [{"status": {"$eq": "effective"}}, {"doc_number": {"$in": ["SOP-1201", "SOP-1042"]}}]}
    return gr.Toolbox(retriever, FakeGraph(), flt, history)


def test_search_follows_references_to_the_effective_version(retriever):
    # Scope is SOP-1201 only, so SOP-1042 can only arrive by following the reference.
    b = box(retriever, flt={"$and": [{"status": {"$eq": "effective"}}, {"doc_number": {"$in": ["SOP-1201"]}}]})
    text = b.search_sops("LOD samples QC")
    assert "SOP-1042@3#5.4" in b.evidence and "SOP-1042@2#5.4" not in b.evidence
    assert b.evidence["SOP-1042@3#5.4"].scores["expanded_from"] == "SOP-1201@1#5.5"
    assert "within 2 hours" in text
    assert b.trace[0]["tool"] == "search_sops" and "SOP-1042@3#5.4" in b.trace[0]["chunk_ids"]


def test_get_section_versions_need_a_history_question(retriever):
    b = box(retriever)
    assert "only fetches a section the results cite" in b.get_section("SOP-1202", "5.5", "1")
    h = box(retriever, history=True)
    assert "every 45 min" in h.get_section("SOP-1202", "5.5", "1")
    assert "not an approved document" in h.get_section("SOP-1090", "5.1", "0.3")  # drafts never
    assert list(h.evidence) == ["SOP-1202@1#5.5"]


def test_graph_tools_return_evidence_chunks(retriever):
    b = box(retriever)
    assert "SOP-1101@1, SOP-1201@1" in b.documents_referencing("SOP-1010")
    assert {"SOP-1101@1#6", "SOP-1201@1#6"} <= set(b.evidence)
    assert "SOP-1021@1" in b.replaced_by("SOP-1020") and "SOP-1021@1#1" in b.evidence
    assert "SOP-1042 (SOP-1042@3)" in b.references_of("SOP-1201")


def test_expansion_and_sections_stay_inside_the_site_scope(retriever):
    flt = {"$and": [{"status": {"$eq": "effective"}}, {"doc_number": {"$in": ["SOP-1201"]}}]}
    b = gr.Toolbox(retriever, FakeGraph(), flt, False, scope=retrieval.scope_filter("Nordhavn"))
    b.evidence["x"] = retrieval.Candidate("x", "see SOP-1201, section 5.5", {})
    assert "no section 5.5 in scope" in b.get_section("SOP-1201", "5.5")  # a Riverton SOP
    b2 = gr.Toolbox(retriever, FakeGraph(), flt, False, scope=retrieval.scope_filter("Riverton"))
    b2.search_sops("LOD samples QC")
    assert "SOP-1042@3#5.4" in b2.evidence  # global SOPs cover every site


def test_missing_section_lists_the_sections_that_exist(retriever):
    b = box(retriever)
    b.evidence["x"] = retrieval.Candidate("x", "see SOP-1201, section 5", {})
    assert "Its sections: 5.5, 6" in b.get_section("SOP-1201", "5")


def test_get_section_only_fetches_cited_sections(retriever):
    b = box(retriever)
    assert "only fetches" in b.get_section("SOP-1042", "5.4")  # nothing cites it yet
    b.evidence["SOP-1201@1#5.5"] = retriever.bm25.chunk("SOP-1201@1#5.5")  # "... SOP-1042, section 5.4."
    assert "within 2 hours" in b.get_section("SOP-1042", "5.4")


def test_tool_budget(retriever):
    b = box(retriever)
    for _ in range(gr.MAX_TOOL_CALLS):
        b.get_section("SOP-1202", "5.5")
    assert "budget" in b.get_section("SOP-1042", "5.4")
    assert "SOP-1042@3#5.4" not in b.evidence and len(b.trace) == gr.MAX_TOOL_CALLS
    b.search_sops("LOD", forced=True)  # the code's own fallback is not limited
    assert len(b.trace) == gr.MAX_TOOL_CALLS + 1


# ---------- the run flow ----------

class FakeClient:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        name = kwargs["toolConfig"]["toolChoice"]["tool"]["name"]
        return {"stopReason": "tool_use", "usage": {"inputTokens": 700, "outputTokens": 30},
                "output": {"message": {"content": [{"toolUse": {"toolUseId": "t", "name": name, "input": reply}}]}}}


def scope_reply(site="none", product="none", equipment="none", history=False):
    return {"site": site, "product": product, "equipment": equipment, "history": history}


@pytest.fixture
def settings(tmp_path):
    return replace(S, llm_log_path=tmp_path / "llm.jsonl", answers_log_path=tmp_path / "answers.jsonl")


def deps(retriever, settings, client, runner):
    return dict(retriever=retriever, graph=FakeGraph(), client=client, settings=settings, taxonomy=TAXONOMY, agent_runner=runner)


def log_lines(settings):
    return [json.loads(l) for l in settings.answers_log_path.read_text().splitlines()]


def never_called(*args):
    raise AssertionError("the agent should not run")


def test_clarify_returns_options_and_logs_without_searching(retriever, settings):
    client = FakeClient([scope_reply()])
    result = gr.run("Which samples are taken on the granulator?", **deps(retriever, settings, client, never_called))
    assert result["status"] == "clarify" and result["options"]["product"] == BOTH
    assert len(client.requests) == 1  # scope check only
    [line] = log_lines(settings)
    assert line["status"] == "clarify" and line["retrieved"] == [] and line["scope_usage"]["input_tokens"] == 700


def test_graph_not_found_skips_agent_and_answer(dry_retriever, settings):
    client = FakeClient([scope_reply(site="Lakeshore")])
    result = gr.run("Drying time at Lakeshore?", **deps(dry_retriever, settings, client, never_called))
    assert result["answer"] == NOT_FOUND and result["found"] is False and "Nordhavn, Riverton" in result["note"]
    assert len(client.requests) == 1


def test_full_run_with_scripted_agent(retriever, settings):
    def runner(b, message, system_prompt):
        assert "site Riverton; product Gen1" in system_prompt
        assert "First search results" in message and "SOP-1201@1#5.5" in message
        b.search_sops("LOD samples delivered to QC")
        return {"model_calls": 2, "input_tokens": 1500, "output_tokens": 20}

    client = FakeClient([scope_reply(site="Riverton", product="Gen1"),
                         {"found": True, "answer": "Within 2 hours.", "citations": ["SOP-1201@1#5.5", "SOP-1042@3#5.4"]}])
    result = gr.run("At Riverton for Gen1, how soon must granulator LOD samples reach QC?",
                    **deps(retriever, settings, client, runner))
    assert [c["label"] for c in result["citations"]] == ["SOP-1201 v1 §5.5", "SOP-1042 v3 §5.4"]
    [line] = log_lines(settings)
    assert line["mode"] == "graph" and line["status"] == "answer"
    assert line["scope"]["doc_numbers"] == ["SOP-1010", "SOP-1042", "SOP-1201"]
    assert [t["tool"] for t in line["tool_trace"]] == ["first_search", "search_sops"] and line["agent"]["model_calls"] == 2
    assert {"scope", "retrieve", "generate", "total"} <= set(line["latency_ms"])


def test_agent_failure_falls_back_to_a_plain_search(retriever, settings):
    def runner(b, question, system_prompt):
        raise RuntimeError("throttled")

    client = FakeClient([scope_reply(site="Riverton", product="Gen1"),
                         {"found": True, "answer": "x", "citations": ["SOP-1201@1#5.5"]}])
    result = gr.run("LOD samples QC Riverton Gen1", **deps(retriever, settings, client, runner))
    assert result["agent"]["error"].startswith("RuntimeError")
    assert result["retrieved"] and result["citations"]  # the first search's evidence still answers


def test_scope_check_failure_is_logged(retriever, settings):
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Converse")
    result = gr.run("q", **deps(retriever, settings, FakeClient([denied]), never_called))
    assert "AccessDeniedException" in result["error"] and log_lines(settings)[0]["error"] == result["error"]


# ---------- agent call logging ----------

def test_agent_call_logger_completes_lines_with_token_deltas(tmp_path):
    path = tmp_path / "llm.jsonl"
    usage = {"inputTokens": 0, "outputTokens": 0}
    agent = SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage=usage))
    stop = SimpleNamespace(stop_reason="tool_use")
    logger = gr.AgentCallLogger(path, "nova")
    for tokens in ((900, 20), (1900, 25)):
        logger.before(SimpleNamespace(agent=agent, cancel=False))
        logger.after(SimpleNamespace(agent=agent, stop_response=stop, exception=None))
        usage.update(inputTokens=tokens[0], outputTokens=tokens[1])  # Strands updates totals after the hook
    assert logger.finish(agent) == {"model_calls": 2, "input_tokens": 1900, "output_tokens": 25}
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert [(l["input_tokens"], l["output_tokens"]) for l in lines] == [(900, 20), (1000, 5)]


def test_agent_call_logger_stops_a_runaway_loop(tmp_path):
    agent = SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage={}))
    logger = gr.AgentCallLogger(tmp_path / "llm.jsonl", "nova")
    logger.calls = gr.MAX_MODEL_CALLS
    event = SimpleNamespace(agent=agent, cancel=False)
    logger.before(event)
    assert event.cancel == "DONE"


DRY_CHUNKS = [
    ("SOP-1210@1#5.2", "effective", ["Riverton"], BOTH, [1.0, 0.0], "SOP-1210 v1 > 5.2 Drying time | Gen1 | 40 min | Gen2 | 30 min"),
    ("SOP-1210@1#5.5", "effective", ["Riverton"], BOTH, [0.0, 1.0], "SOP-1210 v1 > 5.5 Dried granules must be milled within 12 hours."),
]


class KeywordEmbedder:
    """Points milling questions at the milling section, everything else at the drying table."""

    def embed(self, text, purpose="embed"):
        return [0.0, 1.0] if "milled" in text else [1.0, 0.0]


@pytest.fixture
def dry_retriever(tmp_path):
    store = LocalVectorStore(tmp_path / "dry.json")
    store.put([{"key": c[0], "data": {"float32": c[4]}, "metadata": {**chunk_meta(*c[:4]), "text": c[5]}} for c in DRY_CHUNKS])
    bm25 = BM25Index([c[0] for c in DRY_CHUNKS], [tokenize(c[5]) for c in DRY_CHUNKS], [c[5] for c in DRY_CHUNKS],
                     [chunk_meta(*c[:4]) for c in DRY_CHUNKS])
    return Retriever(store=store, embedder=KeywordEmbedder(), bm25=bm25, top_k=1, candidates=2, rrf_k=60)


def test_probe_asks_when_the_top_section_splits_by_product(dry_retriever, settings):
    client = FakeClient([scope_reply(site="Riverton")])
    result = gr.run("What is the maximum drying time at Riverton?", **deps(dry_retriever, settings, client, never_called))
    assert result["status"] == "clarify" and result["options"] == {"product": BOTH}
    assert result["tool_trace"][0]["tool"] == "first_search"


def test_probe_answers_when_the_rule_is_the_same_for_both(dry_retriever, settings):
    def runner(b, question, system_prompt):
        return {"model_calls": 1}  # the probe's hits are already evidence

    client = FakeClient([scope_reply(site="Riverton"),
                         {"found": True, "answer": "Within 12 hours.", "citations": ["SOP-1210@1#5.5"]}])
    result = gr.run("Within how many hours must dried granules be milled at Riverton?",
                    **deps(dry_retriever, settings, client, runner))
    assert result["status"] == "answer" and result["citations"][0]["label"] == "SOP-1210 v1 §5.5"
