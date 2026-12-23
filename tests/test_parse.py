import json
from pathlib import Path

import pytest

from config import load_settings
from parse import ParseError, find_references, parse_file, run, split_sections

S = load_settings(environ={})
LABELS = json.loads(S.doc_labels_path.read_text())["documents"]

GOOD = """---
doc_number: SOP-9001
title: Test procedure
version: "2"
status: effective
effective_date: 2026-01-05
supersedes: SOP-9001 v1
---

# SOP-9001 Test procedure

## 1 Purpose

Purpose text. See SOP-9001 for itself and SOP-1080, section 5.1.

## 5 Procedure

### 5.1 Step one

| A | B |
| --- | --- |
| 1 | 2 |

Use SOP-1042.

### 5.2 Step two

Text.
"""


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_parse_good_document(tmp_path):
    doc = parse_file(write(tmp_path, "SOP-9001_v2.md", GOOD))
    assert doc.doc_id == "SOP-9001@2"
    assert doc.effective_date == "2026-01-05"  # date object back to ISO string
    assert doc.supersedes == "SOP-9001@1"
    assert [s.number for s in doc.sections] == ["1", "5", "5.1", "5.2"]
    sec = {s.number: s for s in doc.sections}
    assert sec["5"].body == "" and sec["5.1"].parent == "5" and sec["5.1"].level == 3
    assert sec["5.1"].has_table and "| 1 | 2 |" in sec["5.1"].body
    assert not sec["5.2"].has_table
    refs = {(r.ref_number, r.ref_section, r.from_section) for r in doc.references}
    assert refs == {("SOP-1080", "5.1", "1"), ("SOP-1042", None, "5.1")}  # self-reference dropped


def test_null_effective_date_and_float_version(tmp_path):
    text = GOOD.replace('version: "2"', "version: 0.3").replace("effective_date: 2026-01-05", "effective_date: null")
    text = text.replace("supersedes: SOP-9001 v1\n", "").replace("status: effective", "status: draft")
    doc = parse_file(write(tmp_path, "SOP-9001_v0.3.md", text))
    assert doc.version == "0.3" and doc.effective_date is None


@pytest.mark.parametrize(
    "name, text, message",
    [
        ("SOP-9001_v2.md", GOOD.replace("title: Test procedure\n", ""), "missing"),
        ("SOP-9001_v3.md", GOOD, "file name"),
        ("SOP-9001_v2.md", GOOD.replace("status: effective", "status: obsolete"), "status"),
        ("SOP-9001_v2.md", GOOD.replace("SOP-9001 v1", "the old one"), "supersedes"),
        ("SOP-9001_v2.md", GOOD.split("---\n", 2)[2], "front matter"),
    ],
)
def test_bad_documents_raise(tmp_path, name, text, message):
    with pytest.raises(ParseError, match=message):
        parse_file(write(tmp_path, name, text))


def test_duplicate_section_numbers_raise():
    with pytest.raises(ParseError):
        split_sections("## 1 A\n\nx\n\n## 1 B\n\ny\n")


def test_hash_is_stable_and_changed_skips(tmp_path):
    docs, out = tmp_path / "docs", tmp_path / "parsed"
    docs.mkdir()
    write(docs, "SOP-9001_v2.md", GOOD)
    assert run(docs, out, changed_only=False) == (1, 0)
    assert run(docs, out, changed_only=True) == (0, 1)
    write(docs, "SOP-9001_v2.md", GOOD + "\nMore text.\n")
    assert run(docs, out, changed_only=True) == (1, 0)


def test_corpus_references_match_ground_truth():
    for path in sorted(S.docs_dir.glob("*.md")):
        doc = parse_file(path)
        found = sorted({r.ref_number for r in doc.references})
        assert found == sorted(LABELS[path.stem]["references"]), path.name
        assert doc.sections[0].number == "1"
