"""PDF parsing rules for the real corpus, on hand-built Blocks: no Docling, no PDFs, no AWS."""

import json

import pytest

import pdf_parse as pp
from pdf_parse import Block


def text(page, s, top=0.5, kind="text"):
    return Block(page, kind, s, top)


def heading(page, s, top=0.3):
    return Block(page, "heading", s, top)


def table(page, rows, top=0.3):
    return Block(page, "table", pp.rows_to_markdown(rows), top, rows)


# ---------- Docling dict -> Blocks ----------

def test_blocks_follow_reading_order_and_flatten_groups():
    def prov(page, t):
        return [{"page_no": page, "bbox": {"l": 0, "t": t, "r": 1, "b": t - 10, "coord_origin": "BOTTOMLEFT"}}]
    doc = {
        "pages": {"1": {"size": {"width": 600, "height": 800}}},
        "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/groups/0"}, {"$ref": "#/tables/0"}, {"$ref": "#/texts/2"}]},
        "groups": [{"self_ref": "#/groups/0", "children": [{"$ref": "#/texts/1"}]}],
        "texts": [
            {"self_ref": "#/texts/0", "label": "section_header", "content_layer": "body", "text": "1. Intro", "prov": prov(1, 760)},
            {"self_ref": "#/texts/1", "label": "list_item", "content_layer": "body", "text": "a  point", "prov": prov(1, 700),
             "enumerated": True, "marker": "[3]"},
            {"self_ref": "#/texts/2", "label": "page_footer", "content_layer": "furniture", "text": "Page 1", "prov": prov(1, 40)},
        ],
        "tables": [{"self_ref": "#/tables/0", "label": "document_index", "children": [], "prov": prov(1, 600),
                    "data": {"grid": [[{"text": "1. Intro"}, {"text": "5"}]]}}],
        "pictures": [],
    }
    blocks = pp.blocks_from_docling(doc)
    assert [(b.kind, b.text) for b in blocks] == [
        ("heading", "1. Intro"), ("list_item", "[3] a point"), ("toc", "| 1. Intro | 5 |\n| --- | --- |"), ("furniture", "Page 1")]
    assert blocks[0].top == 0.05  # BOTTOMLEFT bbox turned into distance from the top


# ---------- furniture ----------

def test_repeated_header_lines_are_removed_even_with_changing_page_numbers():
    blocks = []
    for p in range(1, 11):
        blocks += [text(p, f"I4V-MC-JAHG(d) Clinical Protocol Page {p}", top=0.18),
                   text(p, "LY3009104", top=0.87),
                   text(p, f"Body text on page {p}.", top=0.5)]
    blocks.append(text(11, "I4V-MC-JAHG(d) Clinical Protocol", top=0.18))  # header without the page number
    content, furniture = pp.strip_furniture(blocks)
    assert [b.text for b in content] == [f"Body text on page {p}." for p in range(1, 11)]
    assert len(furniture) == 21


def test_furniture_rules_leave_mid_page_and_rare_lines_alone():
    blocks = [Block(1, "furniture", "Confidential", 0.95)]
    blocks += [text(p, "Not applicable.", top=0.5) for p in range(1, 9)]  # repeated, but body text
    blocks += [text(1, "Shire CONFIDENTIAL", top=0.05)]  # band line, but on one page only
    blocks += [text(2, "12", top=0.96), text(3, "12", top=0.5)]  # a page number only in the band
    content, furniture = pp.strip_furniture(blocks)
    assert [b.text for b in furniture] == ["Confidential", "12"]
    assert sum(b.text == "Not applicable." for b in content) == 8 and any(b.text == "12" for b in content)


# ---------- pages ----------

def test_front_matter_toc_and_body_pages():
    blocks = [heading(1, "CLINICAL STUDY PROTOCOL"), text(1, "Protocol ID: X-1"),
              heading(2, "NAMES AND ADDRESSES"), text(2, "Sponsor Name: Acme"),
              heading(3, "INVESTIGATOR AGREEMENT FORM"), text(3, "Signature Date"),
              heading(4, "TABLE OF CONTENTS"), Block(4, "toc", "| 1. Intro .......... 6 |", 0.2),
              text(5, "2. Methods ............................ 9"),
              heading(6, "1. Introduction"), text(6, "Body."),
              heading(7, "10.1.5. Protocol Signatures"), text(7, "The investigator will sign the protocol signature page."),
              heading(8, "Appendix 5. Protocol Signature Page"), text(8, "Signature of Investigator Date"),
              text(9, "Approver: A Person (AM\\123) Approval Date & Time: 28-Mar-2016 Signature meaning: Approved")]
    assert pp.classify_pages(blocks) == {1: "cover", 2: "contact", 3: "signature", 4: "toc", 5: "toc",
                                         8: "signature", 9: "signature"}  # 7 is a body section: kept


def test_synopsis_before_the_contents_is_kept():
    blocks = [heading(1, "CLINICAL STUDY PROTOCOL"), heading(2, "SYNOPSIS"), table(2, [["Title", "X"]]),
              heading(3, "Table 1: Schedule of Events"), heading(4, "TABLE OF CONTENTS"),
              Block(4, "toc", "| 1 ..... 5 |", 0.2), heading(5, "1 INTRODUCTION")]
    assert pp.classify_pages(blocks) == {1: "cover", 4: "toc"}


def test_personnel_page_with_degrees_is_dropped():
    blocks = [heading(1, "1. Introduction"), text(1, "Body"),
              text(2, "Coordinating investigator: A. Person MD PhD"), text(2, "Statistician: B. Person PhD")]
    assert pp.classify_pages(blocks) == {2: "personnel"}


# ---------- amendment summaries ----------

def test_appendix_summary_runs_to_the_next_non_summary_appendix():
    blocks = [heading(10, "Appendix 4. Lab Tests"), text(10, "keep"),
              text(11, "Appendix 6. Protocol Amendment I4V-MC-JAHG(c) Summary [title]", top=0.1),
              heading(12, "10.1.6 Final Report Signature"), text(12, "changed wording"),  # quoted text, not a stop
              text(13, "Appendix 7. Protocol Amendment I4V-MC-JAHG(d) Summary [title]", top=0.1),
              heading(14, "Appendix 8. Glossary"), text(14, "keep too")]
    kept, pages = pp.drop_amendment_summaries(blocks)
    assert [b.text for b in kept] == ["Appendix 4. Lab Tests", "keep", "Appendix 8. Glossary", "keep too"]
    assert pages == {11, 12, 13}


def test_body_summary_runs_to_the_next_top_level_heading():
    blocks = [heading(3, "SUMMARY OF CHANGES"), text(3, "Section 5.2: window changed"),
              heading(4, "5.2 Dosing"), text(4, "old text"), heading(5, "1. Introduction"), text(5, "keep")]
    kept, pages = pp.drop_amendment_summaries(blocks)
    assert [b.text for b in kept] == ["1. Introduction", "keep"] and pages == {3, 4}


# ---------- tables ----------

def test_table_continued_on_next_page_is_joined_without_repeated_header():
    header = ["Visit", "Day"]
    blocks = [table(5, [header, ["1", "0"], ["2", "7"]], top=0.6), table(6, [header, ["3", "14"]], top=0.12)]
    joined, n = pp.join_tables(blocks)
    assert n == 1 and len(joined) == 1 and joined[0].rows == [header, ["1", "0"], ["2", "7"], ["3", "14"]]
    assert joined[0].text.count("| Visit |") == 1


@pytest.mark.parametrize("second", [
    table(6, [["A", "B", "C"]], top=0.12),   # different column count
    table(7, [["Visit", "Day"]], top=0.12),  # not the next page
    table(6, [["Visit", "Day"]], top=0.6),   # not at the top of the page
])
def test_tables_that_are_not_continuations_stay_apart(second):
    joined, n = pp.join_tables([table(5, [["Visit", "Day"], ["1", "0"]]), second])
    assert n == 0 and len(joined) == 2


# ---------- sections ----------

def test_sections_numbering_parents_and_unnumbered_subheadings():
    blocks = [text(1, "Synopsis text"), heading(2, "1. Introduction"), heading(2, "Background"), text(2, "intro"),
              heading(3, "5.2.1 Timing"), text(3, "detail"),  # no 5 or 5.2 heading: parent is the nearest that exists
              heading(4, "3.1 Cross-reference Docling took for a heading"),  # goes backwards: kept as text
              Block(4, "list_item", "a point", 0.4), table(4, [["x", "y"], ["1", "2"]])]
    preamble, sections, rejected = pp.split_sections(blocks)
    assert preamble == "Synopsis text"
    assert [(s.number, s.parent) for s in sections] == [("1", None), ("5.2.1", None)]
    assert sections[0].parts == ["**Background**", "intro"]
    assert sections[1].parts[1:] == ["**3.1 Cross-reference Docling took for a heading**", "- a point",
                                     "| x | y |\n| --- | --- |\n| 1 | 2 |"]
    assert sections[1].has_table and rejected == ["3.1 Cross-reference Docling took for a heading"]


def test_appendix_numbering_and_restart_for_a_second_document():
    blocks = [heading(1, "11. References"), heading(2, "APPENDIX 2SCALES AND ASSESSMENTS"), text(2, "scales"),
              heading(3, "APPENDIX 3 BIOANALYSIS"), heading(3, "1.1 Blood Sample Collection"), text(3, "1.25 mL"),
              heading(4, "Appendix 8 Package Insert"), heading(4, "1 INDICATIONS"), Block(4, "list_item", "dry eye", 0.4),
              heading(4, "2 DOSAGE"), heading(5, "1 INDICATIONS"), text(5, "Indicated for..."), heading(5, "2 DOSAGE"), text(5, "1 drop")]
    _, sections, rejected = pp.split_sections(blocks)
    numbers = [s.number for s in sections]
    assert numbers == ["11", "A2", "A3", "A3.1.1", "A8", "A8.1", "A8.2"] and rejected == []
    a8 = next(s for s in sections if s.number == "A8")
    assert a8.parts == ["**1 INDICATIONS**", "- dry eye", "**2 DOSAGE**"]  # the contents list, kept as text
    assert next(s for s in sections if s.number == "A3.1.1").parent == "A3"


# ---------- personal data ----------

def test_redact_contacts_but_not_trial_numbers_or_doses():
    s = ("Contact a.person@example.com, Telephone: +1 (650) 555-0100, Fax: 650 555 0101. "
         "EudraCT 2016-000417-73. Take 1000 or 1200 mg daily.")
    out, n = pp.redact(s)
    assert n == 3 and "example.com" not in out and "555" not in out
    assert "2016-000417-73" in out and "1000 or 1200 mg" in out


def test_person_lines_and_cover_text_drop_names():
    assert pp.person_lines("Medical Monitor: Jane Smith, MD\nThe Medical Monitor must be consulted.") == ["Medical Monitor: Jane Smith, MD"]
    content = [text(1, "Protocol ID: GS-US-1"), text(1, "Name:"), text(1, "Jane Smith, MD"),
               text(1, "Telephone: PPD"), text(1, "Amendment 1: 04 April 2016")]
    furniture = [Block(1, "furniture", "Final Amendment 1", 0.95)]
    cover = pp.cover_text(content, furniture, {1: "cover"})
    assert "Jane" not in cover and "Telephone" not in cover and "Name:" not in cover
    assert "GS-US-1" in cover and "04 April 2016" in cover and "[page 1 header/footer] Final Amendment 1" in cover


# ---------- cover metadata ----------

@pytest.mark.parametrize("kind, number, version, label", [
    ("original", "", "0", "Original protocol"),
    ("original", "1.0", "1", "Version 1.0"),
    ("amendment", "(d)", "4", "Amendment (d)"),
    ("amendment", "3", "3", "Amendment 3"),
    ("version", "3.0", "3", "Version 3.0"),
    ("version", "4.4", "4.4", "Version 4.4"),
])
def test_versions_normalize_to_one_comparable_form(kind, number, version, label):
    assert pp.normalize_version(kind, number) == version and pp.version_label(kind, number) == label


def meta(**kw):
    return {"protocol_id": "X-1", "nct_id": "NCT01234567", "title": "T", "short_title": "", "version_kind": "amendment",
            "version_number": "2", "version_date": "2016-04-04", **kw}


def test_check_cover_validates_and_fills_from_the_file_name():
    out = pp.check_cover(meta(protocol_id="H9X-MC-GBGE(b)", nct_id="Not Available"), "NCT01234567")
    assert out["protocol_id"] == "H9X-MC-GBGE" and out["nct_id"] == "NCT01234567" and out["version"] == "2"
    with pytest.raises(pp.CoverError, match="NCT"):
        pp.check_cover(meta(nct_id="NCT99999999"), "NCT01234567")
    with pytest.raises(pp.CoverError, match="YYYY-MM-DD"):
        pp.check_cover(meta(version_date="04 April 2016"), "NCT01234567")
    with pytest.raises(pp.CoverError, match="version"):
        pp.check_cover(meta(version_number="final"), "NCT01234567")


def test_assign_versions_orders_by_date_within_a_trial():
    def doc(nct, pid, version, date):
        return {"cover": {"nct_id": nct, "protocol_id": pid, "version": version, "version_date": date}}
    docs = [doc("NCT1", "P", "3", "2017-12-18"), doc("NCT1", "P", "0", "2017-03-20"), doc("NCT2", "Q", "1", "2016-01-01")]
    pp.assign_versions(docs)
    assert [(d["status"], d["supersedes"]) for d in docs] == [("effective", "P@0"), ("retired", None), ("effective", None)]
    with pytest.raises(pp.CoverError, match="disagree"):
        pp.assign_versions([doc("NCT1", "P", "0", "2017-01-01"), doc("NCT1", "P2", "1", "2018-01-01")])


class FakeBedrock:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def converse(self, **kw):
        self.calls.append(kw)
        return {"stopReason": "tool_use", "usage": {"inputTokens": 10, "outputTokens": 5},
                "output": {"message": {"content": [{"toolUse": {"name": "record_result", "input": self.reply}}]}}}


def test_extract_cover_uses_structured_output_and_the_cache(tmp_path):
    from dataclasses import replace

    from config import load_settings

    s = replace(load_settings(environ={"CORPUS": "real"}), llm_log_path=tmp_path / "llm.jsonl")
    fake, cache = FakeBedrock(meta()), {}
    get = lambda: fake  # noqa: E731
    assert pp.extract_cover(get, s, "cover text", cache, "NCT01234567_Prot_000") == meta()
    assert pp.extract_cover(get, s, "cover text", cache, "NCT01234567_Prot_000") == meta()  # cached
    assert len(fake.calls) == 1
    assert fake.calls[0]["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"] == pp.COVER_SCHEMA
    pp.extract_cover(get, s, "changed cover text", cache, "NCT01234567_Prot_000")
    assert len(fake.calls) == 2  # new text, new call
    assert json.loads((tmp_path / "llm.jsonl").read_text().splitlines()[0])["purpose"] == "cover_metadata"


def test_score_covers_counts_normalized_versions_as_equal():
    labels = {"a": {"protocol_id": "P", "version_kind": "version", "version_number": "3.0", "version_date": "2020-01-01"}}
    cache = {"a": {"meta": {"protocol_id": "P", "version_kind": "version", "version_number": "3", "version_date": "2020-01-01"}}}
    acc, misses = pp.score_covers(cache, labels)
    assert acc == {"protocol_id": 1.0, "version": 1.0, "version_date": 1.0} and misses == []


# ---------- the parsed real corpus (skipped until CORPUS=real python parse.py has run) ----------

def _real_docs():
    from config import load_settings
    from parse import load_all_parsed

    s = load_settings(environ={"CORPUS": "real"})
    docs = load_all_parsed(s.parsed_dir) if s.parsed_dir.exists() else []
    if not docs:
        pytest.skip("real corpus not parsed: run CORPUS=real python parse.py")
    return docs


def test_parsed_real_corpus_holds_no_contact_or_signature_text():
    for doc in _real_docs():
        text = doc.preamble + "\n".join(f"{s.title}\n{s.body}" for s in doc.sections)
        assert pp.person_lines(text) == [], doc.doc_id
        assert not pp.EMAIL.search(text), doc.doc_id
        assert "Signature meaning" not in text and "Signature of Investigator" not in text, doc.doc_id


def test_parsed_real_corpus_versions_and_structure():
    from fetch_real import SOURCES_PATH, read_sources

    docs = _real_docs()
    assert len(docs) == len(read_sources(SOURCES_PATH.read_text()))
    ids = {d.doc_id for d in docs}
    assert len(ids) == len(docs)
    for d in docs:
        assert len([s for s in d.sections if s.body]) >= 20, d.doc_id
        assert d.supersedes is None or d.supersedes in ids, d.doc_id
    by_number: dict[str, list] = {}
    for d in docs:
        by_number.setdefault(d.doc_number, []).append(d)
    for number, versions in by_number.items():
        assert [v.status for v in versions].count("effective") == 1, number
