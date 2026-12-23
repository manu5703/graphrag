import json
from dataclasses import replace

import pytest

from config import load_settings
from parse import Reference, Section, ParsedDoc
from tag import GoldTagger, LLMTagger, RuleTagger, TaggingError, check_tags, run, score

S = load_settings(environ={})
TAXONOMY = json.loads(S.taxonomy_path.read_text())

DOC = ParsedDoc(
    doc_id="SOP-9001@1", doc_number="SOP-9001", title="Wet granulation on the TSG-30, Riverton, Gen2",
    version="1", status="effective", effective_date="2026-01-01", supersedes=None,
    source_path="x", content_hash="h1", preamble="",
    sections=[
        Section("1", "Purpose", 2, None, "Granulate.", False),
        Section("2", "Scope", 2, None, "Riverton only. Gen2 on the twin-screw granulator TSG-30. Gen1 is in SOP-1201.", False),
    ],
    references=[Reference("SOP-1201", None, "2")],
)
GOOD_TAGS = {"sites": ["Riverton"], "product_generations": ["Gen2"], "process_node": "tablet.granulation.wet_granulation", "equipment": ["TSG-30"]}


class ClientError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeClient:
    """Stands in for bedrock-runtime: each reply is a dict (tool input), an exception, or a stopReason string."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = {"inputTokens": 500, "outputTokens": 40}
        if isinstance(reply, str):
            return {"stopReason": reply, "usage": usage, "output": {"message": {"content": []}}}
        name = kwargs["toolConfig"]["toolChoice"]["tool"]["name"]
        content = [{"toolUse": {"toolUseId": "t1", "name": name, "input": reply}}]
        return {"stopReason": "tool_use", "usage": usage, "output": {"message": {"content": content}}}


@pytest.fixture
def settings(tmp_path):
    return replace(S, llm_log_path=tmp_path / "llm.jsonl")


def test_rule_tagger_is_naive_about_scope():
    tags = RuleTagger(TAXONOMY).tag(DOC)
    assert tags["sites"] == ["Riverton"]
    assert tags["process_node"] == "tablet.granulation.wet_granulation"
    assert tags["equipment"] == ["TSG-30"]
    assert tags["product_generations"] == ["Gen1", "Gen2"]  # "Gen1 is in SOP-1201" fools it


def test_gold_tagger_and_missing_label():
    gold = GoldTagger({"SOP-9001_v1": {**GOOD_TAGS, "status": "effective"}})
    assert gold.tag(DOC) == GOOD_TAGS
    with pytest.raises(TaggingError):
        GoldTagger({}).tag(DOC)


def test_check_tags_rejects_values_outside_taxonomy():
    assert check_tags(GOOD_TAGS, TAXONOMY) == GOOD_TAGS
    for bad in [
        {**GOOD_TAGS, "sites": ["Atlantis"]},
        {**GOOD_TAGS, "sites": []},
        {**GOOD_TAGS, "process_node": "tablet.granulation"},
        {**GOOD_TAGS, "equipment": "TSG-30"},
        {k: v for k, v in GOOD_TAGS.items() if k != "equipment"},
    ]:
        with pytest.raises(TaggingError):
            check_tags(bad, TAXONOMY)


def test_llm_tagger_sends_schema_and_logs(settings):
    client = FakeClient([GOOD_TAGS])
    tags = LLMTagger(client, settings, TAXONOMY).tag(DOC)
    assert tags == GOOD_TAGS
    req = client.requests[0]
    assert req["modelId"] == settings.llm_model_id and req["inferenceConfig"]["maxTokens"] == settings.llm_max_tokens
    tool = req["toolConfig"]["tools"][0]["toolSpec"]
    assert req["toolConfig"]["toolChoice"] == {"tool": {"name": tool["name"]}}
    assert tool["inputSchema"]["json"]["properties"]["sites"]["items"]["enum"] == TAXONOMY["sites"]
    assert "2 Scope" in req["messages"][0]["content"][0]["text"]
    log = [json.loads(l) for l in settings.llm_log_path.read_text().splitlines()]
    assert log[0]["ok"] and log[0]["input_tokens"] == 500 and "latency_ms" in log[0]


def test_llm_tagger_retries_once_then_flags(settings):
    bad = {**GOOD_TAGS, "sites": ["Atlantis"]}
    assert LLMTagger(FakeClient([bad, GOOD_TAGS]), settings, TAXONOMY).tag(DOC) == GOOD_TAGS
    with pytest.raises(TaggingError):
        LLMTagger(FakeClient([bad, "max_tokens"]), settings, TAXONOMY).tag(DOC)
    assert len(settings.llm_log_path.read_text().splitlines()) == 4


def test_llm_tagger_retries_throttling_but_not_access_denied(settings):
    assert LLMTagger(FakeClient([ClientError("ThrottlingException"), GOOD_TAGS]), settings, TAXONOMY).tag(DOC) == GOOD_TAGS
    client = FakeClient([ClientError("AccessDeniedException"), GOOD_TAGS])
    with pytest.raises(TaggingError, match="AccessDenied"):
        LLMTagger(client, settings, TAXONOMY).tag(DOC)
    assert len(client.requests) == 1


def test_run_flags_failures_and_skips_unchanged():
    class Boom:
        name = "rule"

        def tag(self, doc):
            raise TaggingError("nope")

    registry = {}
    assert run([DOC], Boom(), TAXONOMY, registry, changed_only=False)["flagged"] == 1
    assert registry["SOP-9001@1"]["flagged"]
    gold = GoldTagger({"SOP-9001_v1": GOOD_TAGS})
    gold.name = "rule"
    run([DOC], gold, TAXONOMY, registry, changed_only=True)  # flagged entries are retried
    assert not registry["SOP-9001@1"]["flagged"]
    assert run([DOC], gold, TAXONOMY, registry, changed_only=True)["skipped"] == 1


def test_score():
    entry = {"doc_id": "SOP-9001@1", "doc_number": "SOP-9001", "version": "1", "tagger": "rule",
             "tags": {**GOOD_TAGS, "product_generations": ["Gen1", "Gen2"]}}
    acc, misses = score({"SOP-9001@1": entry}, {"SOP-9001_v1": GOOD_TAGS})
    assert acc["sites"] == 1.0 and acc["product_generations"] == 0.0 and acc["all_fields"] == 0.0
    assert len(misses) == 1
