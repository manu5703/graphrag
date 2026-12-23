"""Scoring tests on hand-built results. No AWS: the runners are fakes."""

import json
from dataclasses import replace

import pytest

import eval as ev
from config import load_settings
from retrieval import NOT_FOUND, BM25Index

S = load_settings(environ={})

CHUNKS = {
    "SOP-1202@2#5.5": ("effective", ["Riverton"], ["Gen2"], "LOD samples must be taken every 20 min (3 × 10 g)."),
    "SOP-1202@1#5.5": ("retired", ["Riverton"], ["Gen2"], "LOD samples must be taken every 45 min (2 × 10 g)."),
    "SOP-1102@1#5.5": ("effective", ["Nordhavn"], ["Gen2"], "LOD every 30 min, 10 g; PSD every 60 min, 50 g."),
    "SOP-1202@2#7": ("effective", ["Riverton"], ["Gen2"], "Revision history: frequency changed to every 20 min."),
    "SOP-1090@0.3#5.1": ("draft", ["Nordhavn"], ["Gen2"], "NIR replaces LOD samples."),
}


def meta(cid, status, sites, products):
    doc_id, section = cid.split("#")
    number, version = doc_id.split("@")
    return {"chunk_id": cid, "doc_id": doc_id, "doc_number": number, "version": version, "status": status,
            "sites": sites, "products": products, "section": section}


INDEX = BM25Index(list(CHUNKS), [v[3].lower().split() for v in CHUNKS.values()], [v[3] for v in CHUNKS.values()],
                  [meta(k, *v[:3]) for k, v in CHUNKS.items()])


def question(qid="q15", category="version", **kw):
    q = {"id": qid, "category": category, "question": "How often are LOD samples taken at Riverton for Gen2?",
         "scope_given": {"site": "Riverton", "product": "Gen2"}, "needs_clarification": False, "clarify_on": [],
         "valid_options": None, "clarification_reply": None, "answerable": True,
         "expected": [{"doc_number": "SOP-1202", "version": "2", "section": "5.5"}],
         "must_contain": ["every 20 min", "3 × 10 g"], "modality": "must", "forbidden": ["SOP-1202 v1", "SOP-1090"]}
    q.update(kw)
    return q


def cite(cid):
    m = INDEX.chunk(cid).metadata
    return {"chunk_id": cid, "status": m["status"], "label": f"{m['doc_number']} v{m['version']} §{m['section']}"}


def turn(answer, cited=(), retrieved=None, status="answer", latency=1000, **kw):
    t = {"status": status, "answer": answer, "error": None, "citations": [cite(c) for c in cited],
         "retrieved": [{"chunk_id": c} for c in (retrieved if retrieved is not None else cited)],
         "latency_ms": {"total": latency}, "usage": {"input_tokens": 2000, "output_tokens": 100}}
    t.update(kw)
    return t


def score(q, *turns, error=None):
    return ev.score_question(q, {"id": q["id"], "mode": "m", "turns": list(turns), "error": error}, INDEX)


# ---------- helpers ----------

@pytest.mark.parametrize("text, fact", [
    ("Samples every 20 minutes.", "every 20 min"),
    ("Take 3x10 g.", "3 × 10 g"),
    ("LOD ≤ 2.5%.", "2.5 %"),
    ("Deliver within 2 hours.", "2 hours"),
    ("Within 2 hrs", "2 hours"),
])
def test_normalize_matches_spelling_variants(text, fact):
    assert ev.contains(text, fact)


def test_paraphrases_still_count_as_missing():
    assert ev.missing_facts("Take three 10 g samples.", ["3 × 10 g"]) == ["3 × 10 g"]


def test_forbidden_matching_is_by_document_prefix():
    labels = ["SOP-1102 v1 §5.5", "SOP-11020 v1 §1", "SOP-1202 v2 §5.5"]
    assert ev.forbidden_hits(labels, ["SOP-1102", "SOP-1202 v1"]) == ["SOP-1102 v1 §5.5"]


def test_percentile_nearest_rank():
    values = list(range(1, 41))
    assert ev.percentile(values, 50) == 20 and ev.percentile(values, 95) == 38 and ev.percentile([], 50) == 0


def test_turn_cost_adds_answer_scope_and_agent():
    t = {"usage": {"input_tokens": 1000, "output_tokens": 50}, "scope_usage": {"input_tokens": 500, "output_tokens": 10},
         "agent": {"model_calls": 2, "input_tokens": 3000, "output_tokens": 20}}
    assert ev.turn_cost(t) == {"calls": 4, "input_tokens": 4500, "output_tokens": 80}
    assert ev.dollars(1_000_000, 1_000_000) == pytest.approx(0.33 + 2.75)


# ---------- one question ----------

def test_correct_scoped_answer():
    s = score(question(), turn("LOD samples must be taken every 20 minutes (3 x 10 g).", ["SOP-1202@2#5.5"]))
    assert s["correct"] and s["citation_ok"] and s["scope_ok"] and s["version_ok"] and s["modality_ok"]
    assert s["forbidden"] == [] and s["recall5"] == 1.0 and s["citation_precision"] == 1.0
    assert s["cost"] == pytest.approx(ev.dollars(2000, 100))


def test_retired_citation_is_a_version_and_forbidden_error():
    s = score(question(), turn("Every 45 min, 2 × 10 g.", ["SOP-1202@1#5.5"]))
    assert not s["correct"] and s["missing"] == ["every 20 min", "3 × 10 g"]
    assert s["version_ok"] is False and s["forbidden"] == ["SOP-1202 v1 §5.5"]
    assert "cited a retired or draft version" in ev.failure_reasons(s, question())


def test_history_questions_may_cite_the_expected_old_version():
    q = question("q19", "history", expected=[{"doc_number": "SOP-1202", "version": "1", "section": "5.5"}],
                 must_contain=["every 45 min"], forbidden=[], scope_given={"site": None, "product": None}, modality=None)
    s = score(q, turn("Version 1 said every 45 min.", ["SOP-1202@1#5.5"]))
    assert s["correct"] and s["version_ok"] and "scope_ok" not in s and "modality_ok" not in s


def test_wrong_site_is_a_scope_error_and_extra_citations_lower_precision():
    s = score(question(), turn("Every 20 min, 3 × 10 g.", ["SOP-1202@2#5.5", "SOP-1102@1#5.5"]))
    assert s["scope_ok"] is False and s["citation_precision"] == 0.5


def test_citations_must_carry_the_facts():
    s = score(question(), turn("Every 20 min, 3 × 10 g.", ["SOP-1202@2#7"], retrieved=["SOP-1202@2#5.5", "SOP-1202@2#7"]))
    assert s["correct"] and s["citation_ok"] is False  # the revision history lacks "3 × 10 g" and isn't expected


CLARIFY = dict(category="clarify", needs_clarification=True, clarify_on=["site"],
               valid_options={"site": ["Nordhavn", "Riverton"]}, clarification_reply={"site": "Riverton"},
               scope_given={"site": None, "product": "Gen2"})


def test_graph_clarify_then_answer_sums_both_turns():
    ask = turn(None, status="clarify", options={"site": ["Riverton", "Nordhavn"]}, latency=900, usage=None,
               scope_usage={"input_tokens": 400, "output_tokens": 10})
    s = score(question("q30", **CLARIFY), ask, turn("Every 20 min, 3 × 10 g, must.", ["SOP-1202@2#5.5"], latency=3000))
    assert s["asked"] and s["clarify_ok"] and s["correct"] and s["scope_ok"]
    assert s["latency_ms"] == 3900 and s["calls"] == 2 and s["input_tokens"] == 2400


def test_asking_with_wrong_options_or_never_asking_fails_clarification():
    ask = turn(None, status="clarify", options={"site": ["Lakeshore", "Nordhavn", "Riverton"]}, usage=None)
    assert not score(question("q30", **CLARIFY), ask, turn("x", ["SOP-1202@2#5.5"]))["clarify_ok"]
    never = score(question("q30", **CLARIFY), turn("Every 20 min, 3 × 10 g.", ["SOP-1202@2#5.5"]))
    assert not never["clarify_ok"] and "did not ask" in ev.failure_reasons(never, question("q30", **CLARIFY))


def test_asking_when_not_needed_leaves_the_question_unanswered():
    s = score(question(), turn(None, status="clarify", options={"site": ["Nordhavn"]}, usage=None))
    assert not s["clarify_ok"] and not s["correct"] and s["missing"] == ["every 20 min", "3 × 10 g"]
    assert "asked when not needed" in ev.failure_reasons(s, question())


def test_refusals():
    unanswerable = question("q38", "unanswerable", answerable=False, expected=[], must_contain=[], modality=None)
    assert score(unanswerable, turn(NOT_FOUND))["correct"]
    assert not score(unanswerable, turn("65 °C.", ["SOP-1202@2#5.5"]))["correct"]
    s = score(question(), turn(NOT_FOUND))
    assert s["false_refusal"] and not s["correct"] and "said not found" in ev.failure_reasons(s, question())


def test_requirement_word_must_be_kept_and_not_negated():
    assert not score(question(), turn("Samples should be taken every 20 min, 3 × 10 g.", ["SOP-1202@2#5.5"]))["modality_ok"]
    assert not score(question(), turn("Samples must not be skipped: every 20 min, 3 × 10 g.", ["SOP-1202@2#5.5"]))["modality_ok"]
    q = question(modality="must not", must_contain=["must not"])
    assert score(q, turn("The press must not run.", ["SOP-1202@2#5.5"]))["modality_ok"]


def test_errors_score_as_wrong():
    s = score(question(), error="RuntimeError: boom")
    assert not s["correct"] and s["error"] == "RuntimeError: boom" and s["latency_ms"] == 0


# ---------- run, resume and report ----------

@pytest.fixture
def settings(tmp_path):
    return replace(S, results_dir=tmp_path / "results")


def test_run_resume_and_report(tmp_path, settings, monkeypatch):
    monkeypatch.setattr(ev.BM25Index, "load", classmethod(lambda cls, path: INDEX))
    questions = [question(), question("q38", "unanswerable", answerable=False, expected=[], must_contain=[], modality=None)]
    calls = []

    def good(q):
        calls.append(q["id"])
        if q["id"] == "q38":
            return [turn(NOT_FOUND)]
        return [turn("Samples must be taken every 20 min, 3 × 10 g.", ["SOP-1202@2#5.5"])]

    def broken(q):
        raise RuntimeError("throttled")

    run_dir = settings.results_dir / "runs" / "test"
    ev.run_eval(questions, ["vector", "graph"], run_dir, {"vector": good, "graph": broken})
    ev.run_eval(questions, ["vector", "graph"], run_dir, {"vector": good, "graph": broken})  # resume: nothing new
    assert calls == ["q15", "q38"] and len(ev.load_raw(run_dir / "raw.jsonl")) == 4

    md = ev.write_report(run_dir, settings, questions)
    data = json.loads(md.with_suffix(".json").read_text())
    assert data["summary"]["vector"]["correct"] == {"hits": 2, "total": 2, "pct": 100.0}
    assert data["summary"]["graph"]["errors"] == 2 and data["summary"]["graph"]["correct"]["hits"] == 0
    text = md.read_text()
    assert "| vector | 2/2 |" in text and "### graph" in text and "error: RuntimeError: throttled" in text
    assert "| version | 1 | 1 | 0 |" in text
