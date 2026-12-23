import io
import json
from dataclasses import replace

import pytest

import index
from chunk import read_chunks
from config import load_settings

S = load_settings(environ={})


def chunk(doc_id, section, text="Some text.", content_hash="h1", sites=("Nordhavn",), equipment=()):
    number, version = doc_id.split("@")
    return {
        "text": text,
        "content_hash": content_hash,
        "metadata": {
            "chunk_id": f"{doc_id}#{section}", "doc_id": doc_id, "doc_number": number, "version": version,
            "status": "effective", "sites": list(sites), "products": ["Gen1"],
            "process_node": "tablet.granulation.wet_granulation", "equipment": list(equipment),
            "section": section, "heading_path": f"{number} v{version} T > {section} X",
        },
    }


class FakeBedrock:
    def __init__(self, dim, returned_dim=None):
        self.dim, self.returned_dim, self.calls = dim, returned_dim or dim, 0

    def invoke_model(self, **kwargs):
        self.calls += 1
        body = json.loads(kwargs["body"])
        assert body["dimensions"] == self.dim and body["normalize"] is True
        vec = [0.1] * self.returned_dim
        return {"body": io.BytesIO(json.dumps({"embedding": vec, "inputTextTokenCount": 7}).encode())}


@pytest.fixture
def settings(tmp_path):
    return replace(S, vector_bucket="b", embed_dim=256,
                   embeddings_cache_path=tmp_path / "emb.jsonl", embed_log_path=tmp_path / "embed.jsonl")


def test_tokenizer_keeps_codes_whole():
    tokens = index.tokenize("See SOP-1042, section 5.2: HSG-200 at ±0.5 % and TSG-30; in-process LOD.")
    for t in ["sop-1042", "5.2", "hsg-200", "0.5", "tsg-30", "in", "process", "lod"]:
        assert t in tokens


def test_plan_new_changed_removed_unchanged(settings):
    first = [chunk("SOP-1@1", "1"), chunk("SOP-1@1", "2"), chunk("SOP-2@1", "1"), chunk("SOP-3@1", "1")]
    plan = index.plan_changes(first, {}, settings, reindex_all=False)
    assert plan.new == ["SOP-1@1", "SOP-2@1", "SOP-3@1"] and len(plan.put) == 4 and not plan.delete

    second = [
        chunk("SOP-1@1", "1", content_hash="h2"),           # changed text, section 2 removed
        chunk("SOP-2@1", "1", sites=("Riverton",)),         # tags changed only
        chunk("SOP-4@1", "1"),                              # new; SOP-3 removed
    ]
    plan2 = index.plan_changes(second, plan.new_state, settings, reindex_all=False)
    assert plan2.changed == ["SOP-1@1", "SOP-2@1"] and plan2.new == ["SOP-4@1"] and plan2.removed == ["SOP-3@1"]
    assert sorted(plan2.delete) == ["SOP-1@1#2", "SOP-3@1#1"]
    assert index.plan_changes(second, plan2.new_state, settings, False).put == []


def test_model_and_dim_changes(settings):
    state = index.plan_changes([chunk("SOP-1@1", "1")], {}, settings, False).new_state
    with pytest.raises(index.IndexingError, match="reindex-all"):
        index.plan_changes([chunk("SOP-1@1", "1")], state, replace(settings, embed_model_id="other"), False)
    assert len(index.plan_changes([chunk("SOP-1@1", "1")], state, replace(settings, embed_model_id="other"), True).put) == 1
    with pytest.raises(index.IndexingError, match="dimension"):
        index.plan_changes([chunk("SOP-1@1", "1")], state, replace(settings, embed_dim=512), False)
    # A new index name starts from scratch, so a new dimension is fine there.
    fresh = index.plan_changes([chunk("SOP-1@1", "1")], state, replace(settings, embed_dim=512, vector_index="v2"), False)
    assert fresh.new == ["SOP-1@1"]


def test_vector_metadata_split_and_limits():
    meta = index.vector_metadata(chunk("SOP-1@1", "5.2", text="Body"))
    assert meta["text"] == "Body" and "heading_path" in meta
    assert "equipment" not in meta and "chunk_id" not in meta  # empty list dropped; key is the chunk id
    assert meta["sites"] == ["Nordhavn"] and meta["status"] == "effective"
    with pytest.raises(index.IndexingError, match="filterable"):
        index.vector_metadata(chunk("SOP-1@1", "1", sites=tuple(f"Site{i:04d}" for i in range(300))))


def test_embedder_caches_and_logs(settings):
    fake = FakeBedrock(settings.embed_dim)
    emb = index.Embedder(fake, settings.embed_model_id, settings.embed_dim, settings.embeddings_cache_path, settings.embed_log_path)
    emb.embed("hello")
    emb.embed("hello")
    assert fake.calls == 1
    again = index.Embedder(fake, settings.embed_model_id, settings.embed_dim, settings.embeddings_cache_path, settings.embed_log_path)
    again.embed("hello")  # cache survives a restart
    assert fake.calls == 1
    log = json.loads(settings.embed_log_path.read_text().splitlines()[0])
    assert log["input_tokens"] == 7 and log["model"] == settings.embed_model_id


def test_embedder_rejects_wrong_dimension(settings):
    emb = index.Embedder(FakeBedrock(256, returned_dim=8), settings.embed_model_id, 256, settings.embeddings_cache_path, settings.embed_log_path)
    with pytest.raises(index.EmbeddingError, match="dimensions"):
        emb.embed("x")


def test_apply_plan_puts_and_deletes(settings, tmp_path):
    from retrieval import LocalVectorStore

    store = LocalVectorStore(tmp_path / "vs.json")
    emb = index.Embedder(FakeBedrock(settings.embed_dim), settings.embed_model_id, settings.embed_dim,
                         settings.embeddings_cache_path, settings.embed_log_path)
    first = index.plan_changes([chunk("SOP-1@1", "1"), chunk("SOP-1@1", "2")], {}, settings, False)
    index.apply_plan(first, store, emb)
    assert sorted(store.records) == ["SOP-1@1#1", "SOP-1@1#2"]
    second = index.plan_changes([chunk("SOP-1@1", "1", content_hash="h2")], first.new_state, settings, False)
    index.apply_plan(second, store, emb)
    assert sorted(store.records) == ["SOP-1@1#1"]
    assert LocalVectorStore(tmp_path / "vs.json").records.keys() == store.records.keys()  # persisted


def test_backend_change_reindexes_from_scratch(settings):
    state = index.plan_changes([chunk("SOP-1@1", "1")], {}, settings, False).new_state
    moved = index.plan_changes([chunk("SOP-1@1", "1")], state, replace(settings, vector_backend="s3vectors"), False)
    assert moved.new == ["SOP-1@1"]


def test_bm25_file_round_trip(tmp_path):
    import pickle

    from rank_bm25 import BM25Okapi

    # Three documents: with two, a term in one of them has an IDF of exactly 0 in BM25Okapi.
    chunks = [chunk("SOP-1@1", "1", text="sampling locations batch"), chunk("SOP-2@1", "1", text="HSG-200 cleaning"),
              chunk("SOP-3@1", "1", text="film coating")]
    path = tmp_path / "bm25.pkl"
    index.build_bm25(chunks, path)
    data = pickle.loads(path.read_bytes())
    scores = BM25Okapi(data["tokens"]).get_scores(index.tokenize("hsg-200"))
    assert data["chunk_ids"][max(range(3), key=lambda i: scores[i])] == "SOP-2@1#1"


def test_real_chunks_fit_vector_metadata():
    chunks = read_chunks(S.chunks_path)
    if not chunks:
        pytest.skip("run chunk.py first")
    for c in chunks:
        index.vector_metadata(c)
