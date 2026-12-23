"""Tagging with the real-corpus taxonomy (no sites, no equipment). Bedrock is faked."""

import json
from dataclasses import replace

import pytest

import schema
import tag
from config import load_settings
from parse import ParsedDoc, Section

S = load_settings(environ={"CORPUS": "real"})
TAXONOMY = json.loads(S.taxonomy_path.read_text())
GOOD = {"sites": [], "product_generations": ["Dulaglutide"], "process_node": "endocrinology.type_2_diabetes", "equipment": []}
DOC = ParsedDoc(doc_id="H9X-MC-GBGE@2", doc_number="H9X-MC-GBGE", title="Dulaglutide added to SGLT2 inhibitors",
                version="2", status="effective", effective_date="2016-03-28", supersedes=None, source_path="x",
                content_hash="h", preamble="Synopsis: type 2 diabetes.", references=[],
                sections=[Section("1", "Protocol Synopsis", 2, None, "Phase 3b.", False)])


def test_unused_fields_must_stay_empty():
    out = schema.tag_output_schema(TAXONOMY)["properties"]
    assert out["sites"] == {"type": "array", "items": {"type": "string"}, "maxItems": 0}
    assert out["equipment"]["maxItems"] == 0
    assert tag.check_tags(GOOD, TAXONOMY)["process_node"] == "endocrinology.type_2_diabetes"
    with pytest.raises(tag.TaggingError):
        tag.check_tags({**GOOD, "sites": ["Nordhavn"]}, TAXONOMY)
    with pytest.raises(tag.TaggingError, match="at least one"):
        tag.check_tags({**GOOD, "product_generations": []}, TAXONOMY)  # a used field still needs a value


def test_gold_labels_are_found_by_doc_id():
    labels = json.loads(S.doc_labels_path.read_text())["documents"]
    assert tag.GoldTagger(labels).tag(replace(DOC, doc_id="H9X-MC-GBGE@2")) == GOOD
    assert tag.find_label(labels, "H9X-MC-GBGE", "9") is None


class FakeBedrock:
    def __init__(self):
        self.calls = []

    def converse(self, **kw):
        self.calls.append(kw)
        return {"stopReason": "tool_use", "usage": {},
                "output": {"message": {"content": [{"toolUse": {"name": "record_result", "input": GOOD}}]}}}


def test_llm_tagger_uses_the_protocol_prompt(tmp_path):
    fake = FakeBedrock()
    tagger = tag.LLMTagger(fake, replace(S, llm_log_path=tmp_path / "l.jsonl"), TAXONOMY)
    assert tagger.tag(DOC) == GOOD
    call = fake.calls[0]
    assert "clinical trial protocols" in call["system"][0]["text"]
    user = call["messages"][0]["content"][0]["text"]
    assert "Protocol: H9X-MC-GBGE version 2" in user and "Synopsis: type 2 diabetes." in user
    assert "Sites: (none)" in user
