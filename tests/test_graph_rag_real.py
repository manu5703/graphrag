"""Graph mode on the real corpus: "which trial?" clarification, protocol numbers, split-chunk sections. No AWS."""

import json

import pytest

import graph_rag as gr
from config import load_settings
from retrieval import BM25Index, Retriever, tokenize
from tests.test_graph_rag import FakeGraph, check, doc

REAL = load_settings(environ={"CORPUS": "real"})
TAXONOMY = json.loads(REAL.taxonomy_path.read_text())
DRY_EYE, HEP_C, T2D = "ophthalmology.dry_eye_disease", "hepatology.chronic_hepatitis_c", "endocrinology.type_2_diabetes"
VOS = ["Voclosporin ophthalmic solution"]

DOCS = [
    doc("AUR-VOS-2017-01@3", "effective", DRY_EYE, [], VOS, supersedes="AUR-VOS-2017-01@2"),
    doc("AUR-VOS-2017-01@2", "retired", DRY_EYE, [], VOS),
    doc("AUR-VOS-2019-01@3", "effective", DRY_EYE, [], VOS),
    doc("GS-US-342-1522@1", "effective", HEP_C, [], ["Sofosbuvir/velpatasvir"]),
    doc("GS-US-342-2097@1", "effective", HEP_C, [], ["Sofosbuvir/velpatasvir"]),
    doc("H9X-MC-GBGE@2", "effective", T2D, [], ["Dulaglutide"], supersedes="H9X-MC-GBGE@1"),
    doc("H9X-MC-GBGE@1", "retired", T2D, [], ["Dulaglutide"]),
]


def resolve(c, reply=None):
    return gr.resolve_scope(FakeGraph(DOCS), c, reply, gr.REAL)


def test_two_trials_for_one_indication_leave_the_trial_open():
    # run() asks only if the trials' top sections disagree; until then both are in scope.
    res = resolve(check(DRY_EYE))
    assert (res.action, res.ask) == ("search", {})
    assert res.open == {"trial": ["AUR-VOS-2017-01", "AUR-VOS-2019-01"]}
    assert res.doc_numbers == ["AUR-VOS-2017-01", "AUR-VOS-2019-01"]


def test_trial_reply_narrows_the_search_to_that_protocol():
    res = resolve(check(DRY_EYE), {"trial": "AUR-VOS-2019-01"})
    assert (res.action, res.doc_numbers, res.from_reply) == ("search", ["AUR-VOS-2019-01"], {"trial": "AUR-VOS-2019-01"})


def test_unknown_trial_reply_leaves_the_trial_open():
    assert resolve(check(HEP_C), {"trial": "AUR-VOS-2019-01"}).open == {"trial": ["GS-US-342-1522", "GS-US-342-2097"]}


def test_one_trial_per_indication_never_asks():
    res = resolve(check(T2D))
    assert (res.action, res.doc_numbers) == ("search", ["H9X-MC-GBGE"])


def test_named_protocol_fixes_the_scope():
    res = resolve(check(HEP_C, doc_numbers=["GS-US-342-2097"]))
    assert (res.action, res.doc_numbers) == ("search", ["GS-US-342-2097"])


def test_product_outside_the_indication_is_not_found_with_the_trials():
    res = resolve(check(DRY_EYE, product="Dulaglutide"))
    assert res.action == "not_found"
    assert res.note == "Effective protocols for this indication: AUR-VOS-2017-01, AUR-VOS-2019-01."


def test_synthetic_profile_never_asks_for_a_trial():
    # Same graph, synthetic rules: no sites, so nothing to ask, and both protocols are searched.
    res = gr.resolve_scope(FakeGraph(DOCS), check(DRY_EYE))
    assert (res.action, res.doc_numbers) == ("search", ["AUR-VOS-2017-01", "AUR-VOS-2019-01"])


KNOWN = ["AUR-VOS-2017-01", "GS-US-342-1522", "H9X-MC-GBGE", "NL75112.091.20", "SHP615-301"]


@pytest.mark.parametrize("question, expected", [
    ("What changed in h9x-mc-gbge amendment (b)?", ["H9X-MC-GBGE"]),
    ("Compare NL75112.091.20 and SHP615-301 visit windows", ["NL75112.091.20", "SHP615-301"]),
    ("Does SHP615-3010 exist?", []),          # a longer number is not this protocol
    ("What is the screening window?", []),
])
def test_find_doc_numbers_matches_known_protocols_only(question, expected):
    assert gr.find_doc_numbers(KNOWN, question) == expected


def test_real_scope_schema_has_no_site():
    schema = gr.scope_schema(TAXONOMY)
    assert set(schema["properties"]) == {"product", "history"}
    assert schema["required"] == ["product", "history"]
    assert "Sites" not in gr.scope_prompt(TAXONOMY, "q")


def test_real_scope_reply_reads_protocol_numbers_from_the_index():
    reply = {"product": "Dulaglutide", "history": True}
    c = gr.ScopeCheck.from_reply(reply, TAXONOMY, "What did dulaglutide protocol H9X-MC-GBGE say before?", T2D, KNOWN)
    assert (c.site, c.product, c.history, c.doc_numbers) == (None, "Dulaglutide", True, ["H9X-MC-GBGE"])


def test_clarification_names_each_trial():
    text = gr.clarification_text({"trial": ["A-1", "B-2"]}, {"A-1": "Tolerability study", "B-2": "Dose ranging"})
    assert text == ("The answer depends on the trial (A-1 / B-2). Which do you mean?"
                    "\n  A-1: Tolerability study\n  B-2: Dose ranging")


def test_real_agent_prompt_uses_protocol_wording():
    res = gr.Resolution("search", None, None, None, ["AUR-VOS-2019-01"])
    text = gr.agent_prompt(res, check(DRY_EYE, history=True), gr.REAL)
    assert "protocols AUR-VOS-2019-01" in text and "search_protocols" in text and "search for the topic first" in text
    assert "SOP" not in text


# ---------- split chunks ----------

def meta(chunk_id, status, section):
    doc_id = chunk_id.split("#")[0]
    number, version = doc_id.split("@")
    return {"chunk_id": chunk_id, "doc_id": doc_id, "doc_number": number, "version": version, "status": status,
            "sites": [], "products": VOS, "process_node": DRY_EYE, "equipment": [], "section": section,
            "heading_path": f"{number} v{version} A Study of Voclosporin > {section}"}


CHUNKS = [
    ("AUR-VOS-2017-01@3#5.2~0", "effective", "5.2", "Inclusion criteria part one, Schirmer test"),
    ("AUR-VOS-2017-01@3#5.2~1", "effective", "5.2", "Inclusion criteria part two"),
    ("AUR-VOS-2017-01@2#5.2", "retired", "5.2", "Older inclusion criteria"),
    ("AUR-VOS-2017-01@3#preamble~0", "effective", "preamble", "Synopsis of the tolerability study"),
]


@pytest.fixture
def toolbox():
    ids = [c[0] for c in CHUNKS]
    bm25 = BM25Index(ids, [tokenize(c[3]) for c in CHUNKS], [c[3] for c in CHUNKS],
                     [meta(c[0], c[1], c[2]) for c in CHUNKS])
    retriever = Retriever(store=None, embedder=None, bm25=bm25)
    return gr.Toolbox(retriever, FakeGraph(DOCS), {"status": {"$in": ["effective", "retired"]}}, history=True)


def test_section_lookup_returns_the_parts_of_a_split_section(toolbox):
    assert [c.chunk_id for c in toolbox.section_chunks("AUR-VOS-2017-01@3", "5.2")] == [
        "AUR-VOS-2017-01@3#5.2~0", "AUR-VOS-2017-01@3#5.2~1"]
    assert [c.chunk_id for c in toolbox.section_chunks("AUR-VOS-2017-01@2", "5.2")] == ["AUR-VOS-2017-01@2#5.2"]
    assert toolbox.section_chunks("AUR-VOS-2017-01@3", "5") == []  # 5 is not a prefix match for 5.2


def test_get_section_of_an_older_version_for_history(toolbox):
    text = toolbox.get_section("AUR-VOS-2017-01", "5.2", "2")
    assert "Older inclusion criteria" in text and "AUR-VOS-2017-01@2#5.2" in toolbox.evidence


def test_replaced_by_returns_the_synopsis_of_the_new_version(toolbox):
    text = toolbox.replaced_by("AUR-VOS-2017-01", summary_section="preamble")
    assert text.startswith("Documents that supersede AUR-VOS-2017-01: AUR-VOS-2017-01@3.")
    assert "AUR-VOS-2017-01@3#preamble~0" in toolbox.evidence


def test_trial_titles_come_from_effective_heading_paths(toolbox):
    assert gr.trial_titles(toolbox.retriever) == {"AUR-VOS-2017-01": "A Study of Voclosporin"}


def test_profiles_follow_the_corpus_setting():
    assert gr.profile(REAL) is gr.REAL
    assert gr.profile(load_settings(environ={})) is gr.SYNTHETIC


def test_topic_is_asked_only_for_the_real_corpus():
    assert "topic" in gr.scope_schema(TAXONOMY, topic=True)["required"]
    assert "topic" not in gr.scope_schema(TAXONOMY)["properties"]
    c = gr.ScopeCheck.from_reply({"history": True, "topic": "  inclusion criteria "}, TAXONOMY, "q", T2D, KNOWN)
    assert c.topic == "inclusion criteria"
    assert gr.ScopeCheck.from_reply({"history": True, "topic": 3}, TAXONOMY, "q", T2D, KNOWN).topic is None


# ---------- the run flow: ask only when the trials disagree ----------

from dataclasses import replace  # noqa: E402

from retrieval import NOT_FOUND, LocalVectorStore  # noqa: E402
from tests.test_graph_rag import FakeClient, FakeEmbedder  # noqa: E402

HEP_CHUNKS = [
    ("GS-US-342-1522@1#5.2.3", "Store SOF/VEL tablets at 25 °C. Screening within 28 days."),
    ("GS-US-342-2097@1#5.2.3", "Store SOF/VEL tablets at 25 °C. Screening within 28 days, 42 days for liver biopsy."),
]


def hep_meta(cid):
    doc_id, section = cid.split("#")
    number, version = doc_id.split("@")
    return {"chunk_id": cid, "doc_id": doc_id, "doc_number": number, "version": version, "status": "effective",
            "sites": [], "products": ["Sofosbuvir/velpatasvir"], "process_node": HEP_C, "equipment": [],
            "section": section, "heading_path": f"{number} v{version} Hepatitis C study > {section}"}


@pytest.fixture
def hep(tmp_path):
    store = LocalVectorStore(tmp_path / "vs.json")
    store.put([{"key": c, "data": {"float32": [1.0, 0.0]}, "metadata": {**hep_meta(c), "text": t}} for c, t in HEP_CHUNKS])
    bm25 = BM25Index([c for c, _ in HEP_CHUNKS], [tokenize(t) for _, t in HEP_CHUNKS], [t for _, t in HEP_CHUNKS],
                     [hep_meta(c) for c, _ in HEP_CHUNKS])
    retriever = Retriever(store=store, embedder=FakeEmbedder(), bm25=bm25, top_k=2, candidates=4)
    settings = replace(REAL, llm_log_path=tmp_path / "llm.jsonl", answers_log_path=tmp_path / "answers.jsonl")
    return retriever, settings


def run_real(hep, client, question="At what temperature are SOF/VEL tablets stored?", reply=None, runner=None):
    retriever, settings = hep
    runner = runner or (lambda b, m, p: {"model_calls": 1, "input_tokens": 10, "output_tokens": 1})
    return gr.run(question, reply=reply, retriever=retriever, graph=FakeGraph(DOCS), client=client, settings=settings,
                  taxonomy=TAXONOMY, agent_runner=runner)


SCOPE = {"product": "none", "history": False, "topic": "storage temperature"}


def test_trials_that_agree_are_answered_without_asking(hep):
    client = FakeClient([SCOPE, {"same_answer": True},
                         {"found": True, "answer": "At 25 °C.", "citations": ["GS-US-342-1522@1#5.2.3"]}])
    result = run_real(hep, client)
    assert result["status"] == "answer" and result["answer"] == "At 25 °C."
    assert result["trial_check"]["same_answer"] is True and result["trial_check_usage"]["input_tokens"] == 700
    compared = client.requests[1]["messages"][0]["content"][0]["text"]
    assert "Trial GS-US-342-1522:" in compared and "Trial GS-US-342-2097:" in compared


def test_trials_that_differ_ask_which_trial(hep):
    client = FakeClient([SCOPE, {"same_answer": False}])
    result = run_real(hep, client, "How long is the screening window?")
    assert result["status"] == "clarify" and result["options"] == {"trial": ["GS-US-342-1522", "GS-US-342-2097"]}
    assert "GS-US-342-1522: Hepatitis C study" in result["clarification"]
    assert len(client.requests) == 2  # scope check and trial check: no search answer yet


def test_a_failed_trial_check_asks(hep):
    client = FakeClient([SCOPE, ValueError("throttled")])
    assert run_real(hep, client)["status"] == "clarify"


def test_trial_reply_skips_the_check(hep):
    client = FakeClient([SCOPE, {"found": True, "answer": "28 days, 42 for liver biopsy.", "citations": ["GS-US-342-2097@1#5.2.3"]}])
    result = run_real(hep, client, "How long is the screening window?", reply={"trial": "GS-US-342-2097"})
    assert result["status"] == "answer" and "trial_check" not in result
    assert result["scope"]["doc_numbers"] == ["GS-US-342-2097"]


def test_an_answer_that_cites_nothing_is_not_found(hep):
    client = FakeClient([SCOPE, {"same_answer": True},
                         {"found": True, "answer": "The MRI schedule is not specified in the excerpts.", "citations": []}])
    result = run_real(hep, client, "What MRI schedule is used?")
    assert result["answer"] == NOT_FOUND and result["citations"] == []


def test_real_answer_prompt_forbids_explaining_a_missing_value():
    from retrieval import ANSWER_SYSTEM, answer_system
    assert "do not write an answer that explains what the excerpts lack" in answer_system("real")
    assert "explains what the excerpts lack" not in ANSWER_SYSTEM


# ---------- history: what changed between versions ----------

def test_changed_lines_ignore_spacing_but_not_symbols():
    old = "- >10% of body surface area\n- learn to self-inject (sig hted helper)\n- same line"
    new = "- ≥10% of body surface area\n- learn to self-inject (sighted helper)\n- same line\n- a new line"
    assert gr.changed_lines(old, new) == [("- >10% of body surface area", "- ≥10% of body surface area"), ("-", "- a new line")]
    assert gr.changed_lines("a\nb", "a\nb") == []


def test_version_key_orders_protocol_versions():
    assert sorted(["4.4", "2", "10", "0"], key=gr.version_key) == ["0", "2", "4.4", "10"]


def test_change_note_goes_on_the_newer_version(tmp_path):
    rows = [("I4V-MC-JAHG@0#5.1", "retired", "JAHG v0 > 5.1\n- >10% BSA\n- age 18"),
            ("I4V-MC-JAHG@4#5.1", "effective", "JAHG v4 > 5.1\n- ≥10% BSA\n- age 18"),
            ("I4V-MC-JAHG@4#9.1", "effective", "JAHG v4 > 9.1\n120 patients")]
    metas = [{**meta(c, st, c.split("#")[1]), "doc_number": "I4V-MC-JAHG"} for c, st, _ in rows]
    bm25 = BM25Index([r[0] for r in rows], [tokenize(r[2]) for r in rows], [r[2] for r in rows], metas)
    b = gr.Toolbox(Retriever(store=None, embedder=None, bm25=bm25), FakeGraph(DOCS), {}, history=True)
    out = {c.chunk_id: c.text for c in b.version_changes([bm25.chunk(r[0]) for r in rows])}
    assert out["I4V-MC-JAHG@4#5.1"].endswith(
        "[Compared with version 0 of section 5.1:\n- version 0: - >10% BSA\n- version 4: - ≥10% BSA]")
    assert out["I4V-MC-JAHG@0#5.1"] == rows[0][2] and out["I4V-MC-JAHG@4#9.1"] == rows[2][2]
    assert bm25.chunk("I4V-MC-JAHG@4#5.1").text == rows[1][2]  # the index itself is untouched


def test_only_the_real_profile_compares_versions():
    assert gr.REAL.compare_versions and not gr.SYNTHETIC.compare_versions
