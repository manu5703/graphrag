import json

import pytest

from chunk import ChunkError, chunk_doc, run
from config import load_settings
from parse import ParsedDoc, Section, parse_file
from tag import GoldTagger, registry_entry

S = load_settings(environ={})
LABELS = json.loads(S.doc_labels_path.read_text())["documents"]
TAGS = {"sites": ["Nordhavn"], "product_generations": ["Gen1"], "process_node": "tablet.granulation.wet_granulation", "equipment": ["HSG-200"]}

TABLE = "| Parameter | Setting |\n| --- | --- |\n| Impeller speed | 150 rpm |"
DOC = ParsedDoc(
    doc_id="SOP-9001@1", doc_number="SOP-9001", title="Wet granulation", version="1",
    status="effective", effective_date="2026-01-01", supersedes=None, source_path="x",
    content_hash="h1", preamble="# SOP-9001",
    sections=[
        Section("1", "Purpose", 2, None, "Granulate.", False),
        Section("5", "Procedure", 2, None, "", False),
        Section("5.1", "Parameters", 3, "5", TABLE, True),
    ],
    references=[],
)


def entry(doc=DOC, tags=TAGS):
    return registry_entry(doc, tags, "gold", None)


def test_one_chunk_per_section_with_text():
    chunks = chunk_doc(DOC, entry(), 512)
    assert [c["metadata"]["chunk_id"] for c in chunks] == ["SOP-9001@1#1", "SOP-9001@1#5.1"]


def test_heading_path_prepended_and_table_whole():
    c = chunk_doc(DOC, entry(), 512)[1]
    assert c["text"].startswith("SOP-9001 v1 Wet granulation > 5 Procedure > 5.1 Parameters\n\n")
    assert TABLE in c["text"]
    assert c["metadata"]["heading_path"] == "SOP-9001 v1 Wet granulation > 5 Procedure > 5.1 Parameters"
    assert c["metadata"]["products"] == ["Gen1"] and c["metadata"]["status"] == "effective"


def test_oversize_section_raises():
    with pytest.raises(ChunkError, match="tokens"):
        chunk_doc(DOC, entry(), 10)


def test_flagged_or_stale_registry_raises():
    with pytest.raises(ChunkError, match="flagged"):
        chunk_doc(DOC, registry_entry(DOC, None, "llm", "bad reply"), 512)
    stale = {**entry(), "content_hash": "old"}
    with pytest.raises(ChunkError, match="out of date"):
        chunk_doc(DOC, stale, 512)


def test_changed_only_keeps_unchanged_chunks():
    registry = {DOC.doc_id: entry()}
    first, rebuilt = run([DOC], registry, [], 512, changed_only=False)
    assert rebuilt == 1
    again, rebuilt = run([DOC], registry, first, 512, changed_only=True)
    assert rebuilt == 0 and again == first


def test_whole_corpus_chunks_validate_and_are_unique():
    docs = [parse_file(p) for p in sorted(S.docs_dir.glob("*.md"))]
    gold = GoldTagger(LABELS)
    registry = {d.doc_id: registry_entry(d, gold.tag(d), "gold", None) for d in docs}
    chunks, _ = run(docs, registry, [], S.chunk_max_tokens, changed_only=False)
    ids = [c["metadata"]["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)) > 150
    # Every section with text became exactly one chunk.
    assert len(chunks) == sum(1 for d in docs for s in d.sections if s.body)
    assert not any(c["metadata"]["section"] == "5" for c in chunks)
