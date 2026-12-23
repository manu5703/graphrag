"""Search, fusion, answer and audit-log tests. Fakes only: no AWS, no model download."""

import json
from dataclasses import replace

import pytest
from botocore.exceptions import ClientError

import filtered_rag
import vector_rag
from config import load_settings
from retrieval import (
    NOT_FOUND,
    BM25Index,
    Candidate,
    LocalVectorStore,
    Retriever,
    answer_schema,
    generate_answer,
    make_reranker,
    matches,
    rrf_fuse,
    scope_filter,
    tokenize,
)

S = load_settings(environ={})

# A tiny corpus with the traps that matter: a retired version, a draft, two sites.
# The vector is chosen so plain vector search ranks the retired and draft chunks first.
CORPUS = [
    ("SOP-1202@1#5.5", "retired", ["Riverton"], ["Gen2"], [1.0, 0.0], "LOD samples are taken at the TSG-30 outlet every 45 min."),
    ("SOP-1090@0.3#5.1", "draft", ["Nordhavn"], ["Gen2"], [1.0, 0.1], "NIR pilot: LOD samples at the TSG-30 outlet are optional."),
    ("SOP-1102@1#5.5", "effective", ["Nordhavn"], ["Gen2"], [1.0, 0.3], "LOD samples are taken at the TSG-30 outlet every 15 min."),
    ("SOP-1202@2#5.5", "effective", ["Riverton"], ["Gen2"], [1.0, 0.5], "LOD samples must be taken at the TSG-30 outlet every 20 min."),
    ("SOP-1101@1#5.5", "effective", ["Nordhavn"], ["Gen1"], [1.0, 0.8], "Take 3 samples from the HSG-200 granulator bowl."),
    ("SOP-1080@2#5.1", "effective", ["Nordhavn", "Riverton", "Lakeshore"], ["Gen1", "Gen2"], [0.0, 1.0],
     "Report every deviation to QA."),
]


def meta(chunk_id, status, sites, products):
    doc_id, section = chunk_id.split("#")
    number, version = doc_id.split("@")
    return {"chunk_id": chunk_id, "doc_id": doc_id, "doc_number": number, "version": version, "status": status,
            "sites": sites, "products": products, "process_node": "tablet.granulation.wet_granulation",
            "equipment": [], "section": section, "heading_path": f"{number} v{version} > {section}"}


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, text, purpose="embed"):
        self.calls += 1
        return [1.0, 0.0]


class FakeReranker:
    name = "fake"

    def __init__(self, prefer):
        self.prefer = prefer  # chunk text substring -> score

    def score(self, question, texts):
        return [next((v for k, v in self.prefer.items() if k in t), 0.0) for t in texts]


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        name = kwargs["toolConfig"]["toolChoice"]["tool"]["name"]
        return {"stopReason": "tool_use", "usage": {"inputTokens": 900, "outputTokens": 60},
                "output": {"message": {"content": [{"toolUse": {"toolUseId": "t", "name": name, "input": reply}}]}}}


@pytest.fixture
def settings(tmp_path):
    return replace(S, llm_log_path=tmp_path / "llm.jsonl", answers_log_path=tmp_path / "answers.jsonl")


@pytest.fixture
def store(tmp_path):
    s = LocalVectorStore(tmp_path / "vs.json")
    s.put([{"key": cid, "data": {"float32": vec}, "metadata": {**meta(cid, st, si, pr), "text": text}}
           for cid, st, si, pr, vec, text in CORPUS])
    return s


@pytest.fixture
def bm25():
    return BM25Index(
        [c[0] for c in CORPUS], [tokenize(c[5]) for c in CORPUS], [c[5] for c in CORPUS],
        [meta(*c[:4]) for c in CORPUS],
    )


def retriever(store, bm25=None, reranker=None, top_k=2):
    return Retriever(store=store, embedder=FakeEmbedder(), bm25=bm25, reranker=reranker, top_k=top_k, candidates=6, rrf_k=60)


# ---------- RRF ----------

def test_rrf_scores_match_hand_calculation():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)
    assert [cid for cid, _ in rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)] == ["b", "a", "d", "c"]


def test_rrf_ties_break_on_chunk_id_and_k_matters():
    assert [cid for cid, _ in rrf_fuse([["y"], ["x"]])] == ["x", "y"]
    assert rrf_fuse([["a"]], k=1)[0][1] == pytest.approx(0.5)
    assert rrf_fuse([]) == []


# ---------- scope filter ----------

@pytest.mark.parametrize(
    "args, expected",
    [
        ({}, {"status": {"$eq": "effective"}}),
        ({"site": "Riverton"}, {"$and": [{"status": {"$eq": "effective"}}, {"sites": {"$eq": "Riverton"}}]}),
        ({"product": "Gen2"}, {"$and": [{"status": {"$eq": "effective"}}, {"products": {"$eq": "Gen2"}}]}),
        ({"site": "Riverton", "product": "Gen2", "history": True},
         {"$and": [{"status": {"$in": ["effective", "retired"]}}, {"sites": {"$eq": "Riverton"}}, {"products": {"$eq": "Gen2"}}]}),
    ],
)
def test_scope_filter_structure(args, expected):
    assert scope_filter(**args) == expected


def test_scope_filter_semantics():
    retired, draft, effective = (meta(*c[:4]) for c in CORPUS[:3])
    assert not matches(retired, scope_filter())
    assert matches(retired, scope_filter(history=True))
    assert not matches(draft, scope_filter(history=True))  # drafts are never in scope
    assert matches(effective, scope_filter("Nordhavn", "Gen2"))
    assert not matches(effective, scope_filter("Riverton", "Gen2"))


# ---------- BM25 ----------

def test_bm25_filters_before_ranking(bm25):
    hits = bm25.search("LOD samples TSG-30 outlet", top_k=5, flt=scope_filter("Riverton", "Gen2"))
    assert [h.chunk_id for h in hits] == ["SOP-1202@2#5.5"]  # the retired v1 scores as high but is filtered out
    assert hits[0].scores["bm25_rank"] == 1 and hits[0].scores["bm25_score"] > 0


def test_bm25_returns_a_full_top_k_inside_the_scope(bm25):
    hits = bm25.search("LOD samples TSG-30 outlet", top_k=2, flt=scope_filter())
    assert len(hits) == 2
    assert all(h.metadata["status"] == "effective" for h in hits)


def test_bm25_drops_chunks_with_no_shared_terms(bm25):
    hits = bm25.search("deviation", top_k=5)
    assert [h.chunk_id for h in hits] == ["SOP-1080@2#5.1"]


def test_bm25_load_needs_the_index(tmp_path):
    with pytest.raises(FileNotFoundError, match="index.py"):
        BM25Index.load(tmp_path / "missing.pkl")


# ---------- vector and hybrid search ----------

def test_vector_search_has_no_filter_by_default(store):
    hits = retriever(store).vector_search("LOD frequency")
    assert [h.chunk_id for h in hits] == ["SOP-1202@1#5.5", "SOP-1090@0.3#5.1"]  # the baseline's traps
    assert hits[0].text.startswith("LOD samples")
    assert hits[0].metadata["chunk_id"] == "SOP-1202@1#5.5" and "text" not in hits[0].metadata


def test_hybrid_fuses_reranks_and_keeps_every_score(store, bm25):
    reranker = FakeReranker({"every 15 min": 0.9, "3 samples": 0.5})
    hits = retriever(store, bm25, reranker).hybrid_search("LOD samples TSG-30 outlet", scope_filter(site="Nordhavn"))
    assert [h.chunk_id for h in hits] == ["SOP-1102@1#5.5", "SOP-1101@1#5.5"]
    top = hits[0].scores
    assert {"vector_rank", "vector_distance", "bm25_rank", "bm25_score", "rrf_rank", "rrf_score", "rerank_score"} <= set(top)
    assert top["rrf_score"] == pytest.approx(1 / (60 + top["vector_rank"]) + 1 / (60 + top["bm25_rank"]))


def test_hybrid_without_reranker_uses_rrf_order(store, bm25):
    hits = retriever(store, bm25, None, top_k=3).hybrid_search("LOD samples TSG-30 outlet", scope_filter())
    assert [h.scores["rrf_rank"] for h in hits] == [1, 2, 3]
    assert all("rerank_score" not in h.scores for h in hits)
    assert all(h.metadata["status"] == "effective" for h in hits)


def test_hybrid_needs_bm25(store):
    with pytest.raises(ValueError, match="BM25"):
        retriever(store).hybrid_search("x")


def test_make_reranker_backends(settings):
    assert make_reranker(replace(settings, rerank_backend="none")) is None
    with pytest.raises(ValueError, match="Free Plan"):
        make_reranker(replace(settings, rerank_backend="bedrock"))


# ---------- answers ----------

def hits_for(*chunk_ids):
    rows = {c[0]: c for c in CORPUS}
    return [Candidate(cid, rows[cid][5], meta(*rows[cid][:4])) for cid in chunk_ids]


def test_answer_schema_limits_citations_to_retrieved_chunks():
    schema = answer_schema(["A#1", "B#2"])
    assert schema["properties"]["citations"]["items"]["enum"] == ["A#1", "B#2"]
    assert schema["additionalProperties"] is False


def test_generate_answer_cites_from_metadata_and_drops_unknown_ids(settings):
    client = FakeClient([{"found": True, "answer": "Every 20 min.", "citations": ["SOP-1202@2#5.5", "SOP-9999@1#1"]}])
    out = generate_answer(client, settings, "How often?", hits_for("SOP-1202@2#5.5", "SOP-1102@1#5.5"))
    assert out["answer"] == "Every 20 min."
    assert [c["label"] for c in out["citations"]] == ["SOP-1202 v2 §5.5"]
    assert out["dropped_citations"] == ["SOP-9999@1#1"]
    assert out["usage"]["input_tokens"] == 900 and out["usage"]["output_tokens"] == 60
    assert client.requests[0]["inferenceConfig"]["temperature"] == 0
    enum = client.requests[0]["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]["properties"]["citations"]["items"]["enum"]
    assert enum == ["SOP-1202@2#5.5", "SOP-1102@1#5.5"]


def test_not_found_is_the_exact_sentence(settings):
    client = FakeClient([{"found": False, "answer": "I think it is 60 °C.", "citations": ["SOP-1102@1#5.5"]}])
    out = generate_answer(client, settings, "Drying temperature at Lakeshore?", hits_for("SOP-1102@1#5.5"))
    assert out["answer"] == NOT_FOUND == "Not found in approved documents."
    assert out["citations"] == [] and out["found"] is False


def test_no_hits_means_no_llm_call(settings):
    client = FakeClient([])
    assert generate_answer(client, settings, "q", [])["answer"] == NOT_FOUND
    assert client.requests == []


# ---------- the two scripts, end to end with fakes ----------

def read_log(settings):
    return [json.loads(line) for line in settings.answers_log_path.read_text().splitlines()]


def test_vector_rag_run_logs_the_audit_line(store, settings):
    client = FakeClient([{"found": True, "answer": "Every 45 min.", "citations": ["SOP-1202@1#5.5"]}])
    result = vector_rag.run("How often are LOD samples taken?", retriever=retriever(store), client=client, settings=settings)
    assert result["citations"][0]["status"] == "retired"  # the baseline happily cites a retired version
    [line] = read_log(settings)
    assert line["mode"] == "vector" and line["scope"]["filter"] is None
    assert [r["chunk_id"] for r in line["retrieved"]] == ["SOP-1202@1#5.5", "SOP-1090@0.3#5.1"]
    assert {r["version"] for r in line["retrieved"]} == {"1", "0.3"}
    assert line["usage"]["model"] == settings.llm_model_id
    assert set(line["latency_ms"]) == {"retrieve", "generate", "total"}
    assert line["error"] is None


def test_filtered_rag_run_stays_in_scope(store, bm25, settings):
    client = FakeClient([{"found": True, "answer": "Every 20 min.", "citations": ["SOP-1202@2#5.5"]}])
    result = filtered_rag.run("How often are LOD samples taken at the TSG-30 outlet?", site="Riverton", product="Gen2",
                              retriever=retriever(store, bm25, FakeReranker({})), client=client, settings=settings)
    assert [c["label"] for c in result["citations"]] == ["SOP-1202 v2 §5.5"]
    [line] = read_log(settings)
    assert line["mode"] == "filtered"
    assert line["scope"]["site"] == "Riverton" and line["scope"]["filter"] == scope_filter("Riverton", "Gen2")
    assert all(r["status"] == "effective" for r in line["retrieved"])
    assert [c["chunk_id"] for c in line["citations"]] == ["SOP-1202@2#5.5"]


def test_llm_error_is_logged_not_raised(store, bm25, settings):
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Converse")
    result = filtered_rag.run("q about LOD samples", retriever=retriever(store, bm25), client=FakeClient([denied]), settings=settings)
    assert result["answer"] is None and "AccessDeniedException" in result["error"]
    [line] = read_log(settings)
    assert line["error"] == result["error"] and line["retrieved"]
