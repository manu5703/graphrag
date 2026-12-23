"""Split strategy (real corpus): paragraph packing, overlap, tables. No AWS."""

import pytest

import chunk as ck
from parse import ParsedDoc, Section
from tag import registry_entry

TAGS = {"sites": [], "product_generations": ["Dulaglutide"], "process_node": "endocrinology.type_2_diabetes", "equipment": []}
CFG = ck.SplitConfig(target=100, overlap=30, table_max=200)


def para(i, words=30):
    return f"P{i} " + " ".join(["word"] * words) + "."


def doc(sections, preamble=""):
    return ParsedDoc(doc_id="H9X-MC-GBGE@2", doc_number="H9X-MC-GBGE", title="Dulaglutide study", version="2",
                     status="effective", effective_date="2016-03-28", supersedes="H9X-MC-GBGE@1", source_path="x",
                     content_hash="h", preamble=preamble, sections=sections, references=[])


def chunks_of(d):
    return ck.chunk_doc_split(d, registry_entry(d, TAGS, "gold", None), CFG)


def table(rows, cell="value"):
    return "\n".join(["| A | B |", "| --- | --- |"] + [f"| {i} | {cell} {i} |" for i in range(rows)])


def test_short_section_is_one_chunk_with_the_plain_section_id():
    out = chunks_of(doc([Section("5.1", "Inclusion", 3, None, "- [1] Adults", False)]))
    assert [c["metadata"]["chunk_id"] for c in out] == ["H9X-MC-GBGE@2#5.1"]
    assert out[0]["text"].startswith("H9X-MC-GBGE v2 Dulaglutide study > 5.1 Inclusion\n\n- [1] Adults")


def test_long_section_packs_paragraphs_with_overlap_and_keeps_its_section():
    body = "\n\n".join(para(i, words=18) for i in range(10))  # ~25 tokens each: whole ones fit the overlap
    out = chunks_of(doc([Section("6", "Treatment", 2, None, body, False)]))
    ids = [c["metadata"]["chunk_id"] for c in out]
    assert len(out) > 2 and ids == [f"H9X-MC-GBGE@2#6~{i}" for i in range(1, len(out) + 1)]
    assert {c["metadata"]["section"] for c in out} == {"6"}
    bodies = [c["text"].split("\n\n", 1)[1] for c in out]
    assert all(ck.estimate_tokens(b) <= CFG.target for b in bodies)
    for prev, nxt in zip(bodies, bodies[1:]):
        assert nxt.split("\n\n")[0] == prev.split("\n\n")[-1]  # last paragraph repeated
    seen = {p for b in bodies for p in b.split("\n\n")}
    assert seen == {para(i, words=18) for i in range(10)}  # nothing lost


def test_tables_are_never_split_or_repeated_as_overlap():
    t = table(8)  # ~60 tokens: whole, though it pushes a chunk past the target
    body = "\n\n".join([para(0), t, para(1), para(2)])
    bodies = [c["text"].split("\n\n", 1)[1] for c in chunks_of(doc([Section("9", "Visits", 2, None, body, True)]))]
    assert sum(t in b for b in bodies) == 1  # the table appears exactly once, whole
    assert all(b.count("| A | B |") <= 1 for b in bodies)


def test_table_over_the_cap_is_split_by_rows_with_its_header():
    pieces = ck.split_table(table(60), CFG.table_max)
    assert len(pieces) > 1
    assert all(p.startswith("| A | B |\n| --- | --- |\n") and ck.estimate_tokens(p) <= CFG.table_max for p in pieces)
    assert sum(p.count("| value ") for p in pieces) == 60


def test_long_paragraph_splits_at_sentence_ends():
    text = " ".join(f"Sentence {i} has a few words in it." for i in range(40))
    parts = ck.split_long_text(text, CFG.target)
    assert len(parts) > 1 and all(ck.estimate_tokens(p) <= CFG.target for p in parts)
    assert all(p.endswith(".") for p in parts) and " ".join(parts) == text


def test_preamble_and_empty_parents():
    out = chunks_of(doc([Section("5", "Population", 2, None, "", False), Section("5.1", "Inclusion", 3, "5", "Adults", False)],
                        preamble="Synopsis: a Phase 3b study."))
    assert [c["metadata"]["chunk_id"] for c in out] == ["H9X-MC-GBGE@2#preamble", "H9X-MC-GBGE@2#5.1"]
    assert out[0]["metadata"]["heading_path"].endswith("> Synopsis and front matter")
    assert out[1]["metadata"]["heading_path"] == "H9X-MC-GBGE v2 Dulaglutide study > 5 Population > 5.1 Inclusion"


def test_run_uses_the_strategy():
    d = doc([Section("6", "Treatment", 2, None, "\n\n".join(para(i) for i in range(8)), False)])
    registry = {d.doc_id: registry_entry(d, TAGS, "gold", None)}
    split, _ = ck.run([d], registry, [], 512, False, "split", CFG)
    assert len(split) > 1
    with pytest.raises(ck.ChunkError, match="tokens >"):
        ck.run([d], registry, [], 100, False, "section", CFG)  # section strategy refuses, as before


def test_overlap_falls_back_to_the_last_sentences_of_a_long_paragraph():
    long_para = " ".join(f"Sentence {i} is here." for i in range(12))  # ~60 tokens, over the 30 budget
    assert ck.overlap_tail(["P0 short.", long_para], 30) == [" ".join(f"Sentence {i} is here." for i in range(7, 12))]
    assert ck.overlap_tail(["P0 short.", table(3)], 30) == []  # never a table
