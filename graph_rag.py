"""Guided GraphRAG: scope check, one clarifying question, graph-scoped search, answer.

How one question is handled:
  1. Scope check: the process step is the majority step of the top search hits (measured
     33/35 on the eval, against 6/10 when Nova picked it from the taxonomy list). Equipment
     and SOP numbers are matched in the text. One structured LLM call reads the site, product
     and whether history is asked for; a site or product is kept only if the question names it.
  2. Scope resolution, in code, from the graph only: ask one clarifying question, fill in
     a value the graph allows only one of, or stop with "not found" when nothing is in scope.
  3. Evidence: the code always runs the first search, with the question itself, inside the
     resolved scope (the in-scope SOPs plus those they reference, cross-references followed).
     A Strands agent sees those results and calls tools only for what is missing: a cited
     section, an older version, a graph lookup. Left to itself, Nova browsed documents
     section by section instead of searching.
  4. Answer: the same generate_answer as the other two modes, over the evidence collected,
     so the eval compares retrieval and scoping, not prompts.

    python graph_rag.py "Which samples are taken on the granulator?"     # asks, then waits for your choice
    python graph_rag.py "Which samples are taken on the granulator?" --site Nordhavn --product Gen2
    CORPUS=real python graph_rag.py "How long is the screening window?" --trial GS-US-342-1522

CORPUS=real has no sites and its product names don't separate trials (two voclosporin and two
sofosbuvir/velpatasvir protocols), so there the one clarifying question is "which trial?". It is
asked only if one structured call, over each trial's top sections, finds their answers differ.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable

from config import Settings, aws_retry_config, aws_session, get_settings
from llm import LLMError, log_call, make_bedrock_client, structured_call_with_usage
from parse import REFERENCE
from retrieval import (
    NOT_FOUND,
    BM25Index,
    Candidate,
    Retriever,
    answer_question,
    docs_in_scope,
    format_excerpts,
    make_retriever,
    matches,
    print_result,
    referenced_by,
    refers_to,
    scope_filter,
    scope_options,
    superseded_by,
)
from schema import split_doc_id

MODE = "graph"
NONE = "none"  # enum value for "the question doesn't say"; plain strings suit small models better than null
DOC_NUMBER = re.compile(r"\bSOP-\d{4}\b")
MAX_TOOL_CALLS = 4
MAX_MODEL_CALLS = MAX_TOOL_CALLS + 2  # hard stop for the agent loop, whatever the model does
MAX_EVIDENCE = 12
MAX_EXPANSIONS = 4
# Below this top rerank score nothing in the corpus is about the question: answer "not found"
# before scoping, instead of asking a clarifying question about an unrelated step. Chosen from
# the eval: unanswerable questions scored 0.001-0.061, the lowest answerable one 0.204. One
# unanswerable question (TSG-30 cleaning, 0.271) is above it: a cut-off can't catch that one.
MIN_RELEVANCE = 0.1
DIMENSIONS = (("site", "sites"), ("product", "products"))
TRIAL = "trial"  # the real corpus's clarification dimension: a protocol number


# ---------- 1. scope check ----------

SCOPE_SYSTEM = """You read one question about tablet manufacturing SOPs and record the scope it states.

Rules:
- site and product: only if the question names them. Never infer them. Otherwise "none".
- history: true only if the question asks about an older or retired version, a specific version number, or what changed between versions."""


REAL_SCOPE_SYSTEM = """You read one question about clinical trial protocols and record the scope it states.

Rules:
- product: only if the question names it. Never infer it. Otherwise "none".
- history: true only if the question asks about an older or superseded protocol version, an amendment, a specific version number, or what changed between versions.
- topic: the subject of the question as a short search query of 2 to 6 words, without protocol numbers, versions, amendments or words about change, such as "inclusion criteria HbA1c"."""


def scope_schema(taxonomy: dict[str, Any], topic: bool = False) -> dict[str, Any]:
    def choice(values: list[str]) -> dict[str, Any]:
        return {"type": "string", "enum": values + [NONE]}

    # A dimension with no values (the real corpus has no sites) is left out, not offered as "none" only.
    props = {k: choice(taxonomy[t]) for k, t in (("site", "sites"), ("product", "product_generations")) if taxonomy[t]}
    props["history"] = {"type": "boolean"}
    if topic:
        props["topic"] = {"type": "string", "maxLength": 80}
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def scope_prompt(taxonomy: dict[str, Any], question: str) -> str:
    lines = [f"{label}: {', '.join(taxonomy[t])}" for label, t in
             (("Sites", "sites"), ("Product generations", "product_generations")) if taxonomy[t]]
    return "\n".join(lines) + f"\n\nQuestion: {question}"


def named(value: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(value)}\b", text, re.IGNORECASE) is not None


def find_doc_numbers(known: list[str], question: str) -> list[str]:
    """Protocol numbers named in the question, in the order they appear.

    Real protocol numbers have no common shape (H9X-MC-GBGE, NL75112.091.20), so the
    question is matched against the numbers the index holds instead of a pattern.
    """
    found = [(m.start(), n) for n in known
             if (m := re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w-])", question, re.IGNORECASE))]
    return [n for _, n in sorted(found)]


def find_equipment(taxonomy: dict[str, Any], question: str) -> str | None:
    """Equipment named by code or full name ("twin-screw granulator"); a bare "granulator" is not enough.

    Matched in code, not by the model: in testing Nova read a plain "granulator" as HSG-200
    or TSG-30, and the graph then filled in the wrong product.
    """
    found = [(m.start(), e["id"]) for e in taxonomy["equipment"] for term in (e["id"], e["name"])
             if (m := re.search(rf"\b{re.escape(term)}\b", question, re.IGNORECASE))]
    return min(found)[1] if found else None


@dataclass
class ScopeCheck:
    process_node: str | None
    site: str | None
    product: str | None
    equipment: str | None
    history: bool
    doc_numbers: list[str] = field(default_factory=list)
    topic: str | None = None  # real corpus: the question without version wording, searched for history questions

    @classmethod
    def from_reply(cls, data: dict[str, Any], taxonomy: dict[str, Any], question: str,
                   process_node: str | None = None, known_numbers: list[str] | None = None) -> ScopeCheck:
        allowed = scope_schema(taxonomy)["properties"]

        def pick(key: str) -> str | None:
            # Outside the enum, or not actually named in the question (the model guessed): not stated.
            value = data.get(key)
            if key not in allowed or value not in allowed[key]["enum"] or value == NONE:
                return None
            return value if named(value, question) else None

        return cls(
            process_node=process_node,
            site=pick("site"),
            product=pick("product"),
            equipment=find_equipment(taxonomy, question),
            history=data.get("history") is True,
            # SOP numbers are read with a regex: exact, and no reason to ask a model.
            doc_numbers=(list(dict.fromkeys(DOC_NUMBER.findall(question))) if known_numbers is None
                         else find_doc_numbers(known_numbers, question)),
            topic=topic.strip() or None if isinstance(topic := data.get("topic"), str) else None,
        )


def detect_step(retriever: Retriever, question: str, votes: int = 3) -> tuple[str | None, dict[str, int], float | None]:
    """The process step most of the top hits belong to, searching every effective SOP.

    Also returns the top rerank score (None without a reranker), used as a relevance check.

    No site or product filter on purpose: a site with no SOP for this step (Lakeshore
    drying) must still find the step, so the graph can say "not found" for that site.
    """
    hits = retriever.hybrid_search(question, scope_filter())[:votes]
    counts = Counter(h.metadata["process_node"] for h in hits)
    top = hits[0].scores.get("rerank_score") if hits else None
    # Ties go to the higher-ranked hit: Counter keeps first-seen order among equal counts.
    return (counts.most_common(1)[0][0] if counts else None), dict(counts), top


def check_scope(client: Any, settings: Settings, taxonomy: dict[str, Any], question: str,
                process_node: str | None = None, known_numbers: list[str] | None = None) -> tuple[ScopeCheck, dict[str, Any]]:
    data, record = structured_call_with_usage(
        client,
        model=settings.llm_model_id,
        system=profile(settings).scope_system,
        user=scope_prompt(taxonomy, question),
        schema=scope_schema(taxonomy, topic=profile(settings).topic_search),
        max_tokens=256,
        purpose="scope:graph",
        log_path=settings.llm_log_path,
        tool_name="record_scope",
        tool_description="Record the process step and the scope the question states.",
    )
    return ScopeCheck.from_reply(data, taxonomy, question, process_node, known_numbers), record


# ---------- 2. scope resolution (graph only, no LLM) ----------

@dataclass
class Resolution:
    action: str  # "search", "ask" or "not_found"
    site: str | None
    product: str | None
    equipment: str | None
    doc_numbers: list[str] | None  # search only these SOP numbers; None means the metadata filter
    ask: dict[str, list[str]] = field(default_factory=dict)
    # One SOP is in scope but covers several products: ask only if the top section splits by product.
    open: dict[str, list[str]] = field(default_factory=dict)
    filled: dict[str, str] = field(default_factory=dict)  # values the graph allowed only one of
    from_reply: dict[str, str] = field(default_factory=dict)
    note: str | None = None


def resolve_scope(graph: Any, check: ScopeCheck, reply: dict[str, str] | None = None,
                  prof: CorpusProfile | None = None) -> Resolution:
    """Decide whether to ask, fill in, stop or search. Options always come from the graph.

    For each missing site or product: fill it in if the graph offers one value. If it offers
    several, ask when several SOPs are still in scope (the answer depends on which SOP).
    When only one SOP is left, the product stays "open": run() asks only if the top
    search hit gives different values per product (q33 asks; q08, the same rule for
    both generations, doesn't).
    """
    reply = reply or {}
    prof = prof or SYNTHETIC
    res = Resolution("search", check.site, check.product, check.equipment, None)
    if check.doc_numbers:  # a named SOP fixes the scope
        res.doc_numbers = check.doc_numbers
        return res
    node = check.process_node
    all_docs = docs_in_scope(graph, node) if node else {}
    if not all_docs:  # no step, or a step with no effective SOP: fall back to the metadata filter
        res.equipment = None
        return res
    if res.equipment and not docs_in_scope(graph, node, res.site, res.product, res.equipment):
        # Equipment no SOP in the stated scope uses would wrongly empty it; the site and product win.
        res.equipment = None

    pending: dict[str, list[str]] = {}
    for dim, key in prof.dimensions:
        if getattr(res, dim) is not None:
            continue
        # Recomputed per dimension, so a chosen site narrows the products offered.
        values = scope_options(graph, node, res.site, res.product, res.equipment)[key]
        if len(values) == 1:
            setattr(res, dim, values[0])
            res.filled[dim] = values[0]
        elif reply.get(dim) in values:
            setattr(res, dim, reply[dim])
            res.from_reply[dim] = reply[dim]
        elif values:
            pending[dim] = values
    if pending:
        if len(docs_in_scope(graph, node, res.site, res.product, res.equipment)) > 1:
            res.action, res.ask = "ask", pending
            return res
        # Sites differ by document in this corpus, so only the product is left to the content check.
        res.open = {d: v for d, v in pending.items() if d == "product"}

    scoped = docs_in_scope(graph, node, res.site, res.product, res.equipment)
    if scoped and prof.ask_trial:
        trials = sorted({split_doc_id(d)[0] for d in scoped})
        if reply.get(TRIAL) in trials:
            res.from_reply[TRIAL] = reply[TRIAL]
            scoped = {d: refs for d, refs in scoped.items() if split_doc_id(d)[0] == reply[TRIAL]}
        elif len(trials) > 1:
            # Left open: run() asks only if the trials' top sections give different answers.
            res.open = {TRIAL: trials}
    if not scoped and prof.ask_trial:
        trials = sorted({split_doc_id(d)[0] for d in all_docs})
        res.action = "not_found"
        res.note = f"Effective protocols for this indication: {', '.join(trials)}."
        return res
    if not scoped:
        opts = scope_options(graph, node, equipment=res.equipment)
        res.action = "not_found"
        res.note = (f"Effective SOPs for this step cover sites {', '.join(opts['sites'])} "
                    f"and products {', '.join(opts['products'])}.")
        return res
    numbers = {split_doc_id(d)[0] for d in scoped} | {split_doc_id(r)[0] for refs in scoped.values() for r in refs}
    res.doc_numbers = sorted(numbers)
    return res


TRIAL_CHECK_SYSTEM = """You compare excerpts from several clinical trial protocols and decide whether the answer to a question depends on which trial is meant.

Rules:
- same_answer: true only if the excerpts of every trial give the same answer: the same values, doses, limits, times and rules.
- Compare conditions and exceptions too: "28 days, extendable to 42 with sponsor approval" and "28 days, extendable to 42 for a liver biopsy" are different answers.
- false if any trial gives a different value, a different rule or an extra condition, or if one trial's excerpts answer the question and another's do not.
- When unsure, answer false."""

TRIAL_CHECK_SCHEMA = {
    "type": "object",
    "properties": {"same_answer": {"type": "boolean"}},
    "required": ["same_answer"],
    "additionalProperties": False,
}
TRIAL_CHECK_HITS = 4  # 2 missed the 2097 screening-extension rule (it is in 6.2.1~0)


def trials_agree(client: Any, settings: Settings, retriever: Retriever, question: str, trials: list[str],
                 history: bool) -> tuple[bool, dict[str, Any], dict[str, list[str]]]:
    """Search each trial on its own, then one structured call: do their top sections give the same answer?

    Asking whenever an indication has two trials was wrong for questions both protocols answer
    the same way (SOF/VEL storage temperature, the Schirmer range in both voclosporin trials).
    Any failure counts as "different", so the question is asked.
    """
    per_trial = {t: retriever.hybrid_search(question, {"$and": [scope_filter(history=history), {"doc_number": {"$eq": t}}]})
                 [:TRIAL_CHECK_HITS] for t in trials}
    seen = {t: [c.chunk_id for c in hits] for t, hits in per_trial.items()}
    if not all(per_trial.values()):
        return False, {}, seen
    user = f"Question: {question}\n\n" + "\n\n".join(f"Trial {t}:\n{format_excerpts(hits)}" for t, hits in per_trial.items())
    try:
        data, record = structured_call_with_usage(
            client, model=settings.llm_model_id, system=TRIAL_CHECK_SYSTEM, user=user, schema=TRIAL_CHECK_SCHEMA,
            max_tokens=64, purpose="trial_check:graph", log_path=settings.llm_log_path, tool_name="record_comparison",
            tool_description="Record whether every trial gives the same answer to the question.")
    except LLMError:
        return False, {}, seen
    return data.get("same_answer") is True, record, seen


MAX_CHANGED_LINES = 6


def version_key(version: str) -> tuple[float, ...]:
    return tuple(float(p) for p in version.split(".") if p.replace(".", "").isdigit()) or (0.0,)


def changed_lines(old: str, new: str, width: int = 240) -> list[tuple[str, str]]:
    """Pairs of (old line, new line) that differ in content: "-" is an added or removed line.

    Lines are compared without whitespace, so OCR spacing ("sig hted") is not a change, but
    every other character is: ">10%" and "≥10%" differ.
    """
    def key(line: str) -> str:
        return re.sub(r"\s+", "", line).lower()

    a = [l.strip() for l in old.splitlines() if key(l)]
    b = [l.strip() for l in new.splitlines() if key(l)]
    out: list[tuple[str, str]] = []
    ops = difflib.SequenceMatcher(None, [key(l) for l in a], [key(l) for l in b], autojunk=False).get_opcodes()
    for op, i1, i2, j1, j2 in ops:
        if op == "equal" or "".join(key(l) for l in a[i1:i2]) == "".join(key(l) for l in b[j1:j2]):
            continue  # the same text, only re-wrapped across lines
        olds, news = a[i1:i2], b[j1:j2]
        for k in range(max(len(olds), len(news))):
            out.append((clip(olds[k], width) if k < len(olds) else "-", clip(news[k], width) if k < len(news) else "-"))
    return list(dict.fromkeys(out))[:MAX_CHANGED_LINES]  # a protocol may repeat a line


def clip(line: str, width: int) -> str:
    return line if len(line) <= width else line[:width - 3].rstrip() + "..."


def split_by(text: str, open_dims: dict[str, list[str]]) -> dict[str, list[str]]:
    """Open dimensions for which the text names at least two values (a Gen1 | Gen2 table, say)."""
    return {dim: values for dim, values in open_dims.items()
            if sum(bool(re.search(rf"\b{re.escape(v)}\b", text)) for v in values) >= 2}


def clarification_text(ask: dict[str, list[str]], titles: dict[str, str] | None = None) -> str:
    labels = {"site": "site", "product": "product generation", TRIAL: "trial"}
    parts = [f"{labels[d]} ({' / '.join(v)})" for d, v in ask.items()]
    text = f"The answer depends on the {' and '.join(parts)}. Which do you mean?"
    # Protocol numbers mean little to a reader: name each trial too.
    named_trials = [f"\n  {n}: {titles[n]}" for n in ask.get(TRIAL, []) if titles and n in titles]
    return text + "".join(named_trials)


def search_filter(res: Resolution, history: bool) -> dict[str, Any]:
    """The metadata scope, narrowed to the graph's SOP numbers when there are any.

    Site and product apply to referenced SOPs too: SOP-1102 (Gen2) cites SOP-1101 (Gen1)
    as its sibling, and that must not bring Gen1 text into a Gen2 answer. Global SOPs
    such as SOP-1042 cover every site and product, so they still pass.
    """
    base = scope_filter(res.site, res.product, history)
    if res.doc_numbers is None:
        return base
    conds = base["$and"] if "$and" in base else [base]
    return {"$and": [*conds, {"doc_number": {"$in": res.doc_numbers}}]}


# ---------- 3. evidence tools (scope locked in) ----------

class Toolbox:
    """The agent's tools. Every chunk a tool returns is kept as evidence for the answer step."""

    def __init__(self, retriever: Retriever, graph: Any, flt: dict[str, Any], history: bool, hops: int = 1,
                 scope: dict[str, Any] | None = None) -> None:
        if retriever.bm25 is None:
            raise ValueError("graph mode needs the BM25 index for hybrid search and section lookups")
        self.retriever, self.graph, self.flt, self.history, self.hops = retriever, graph, flt, history, hops
        self.bm25: BM25Index = retriever.bm25
        # Followed references and fetched sections must fit the site, product and status scope.
        self.status_filter = scope or scope_filter(history=history)
        self.evidence: dict[str, Candidate] = {}
        self.trace: list[dict[str, Any]] = []
        self.calls = 0
        self._refs: dict[str, dict[str, str]] = {}

    # -- bookkeeping --
    def _run(self, tool: str, args: dict[str, Any], body: Callable[[], tuple[str, list[Candidate]]],
             forced: bool = False) -> str:
        if not forced and self.calls >= MAX_TOOL_CALLS:
            return "Tool budget used up. Stop now and reply DONE."
        self.calls += 1
        started = time.perf_counter()
        text, found = body()
        for c in found:
            c.scores["tool"] = tool
            if c.chunk_id not in self.evidence and len(self.evidence) < MAX_EVIDENCE:
                self.evidence[c.chunk_id] = c
        self.trace.append({"tool": tool, "args": args, "chunk_ids": [c.chunk_id for c in found],
                           "ms": round((time.perf_counter() - started) * 1000)})
        return text

    @staticmethod
    def _render(cands: list[Candidate]) -> str:
        if not cands:
            return "No matching sections in the approved documents in scope."
        return "\n\n".join(f"[{c.chunk_id}] ({c.metadata['status']})\n{c.text}" for c in cands)

    def _refs_of(self, doc_id: str) -> dict[str, str]:
        if doc_id not in self._refs:
            self._refs[doc_id] = {r["ref_number"]: r["doc_id"] for r in refers_to(self.graph, doc_id)}
        return self._refs[doc_id]

    def _allowed(self, c: Candidate | None) -> bool:
        return c is not None and matches(c.metadata, self.status_filter)

    def section_chunks(self, doc_id: str, section: str, limit: int = 3) -> list[Candidate]:
        """A section as one chunk (doc#5.2) or, when the split strategy cut it, its first parts (doc#5.2~0, ~1 ...)."""
        whole = self.bm25.chunk(f"{doc_id}#{section}")
        if whole is not None:
            return [whole]
        prefix = f"{doc_id}#{section}~"
        ids = sorted((c for c in self.bm25.chunk_ids if c.startswith(prefix)), key=lambda c: int(c.rsplit("~", 1)[1]))
        return [c for c in (self.bm25.chunk(i) for i in ids[:limit]) if c is not None]

    def section_text(self, doc_id: str, section: str) -> str:
        """The whole section (every split part), without the heading-path line each chunk starts with."""
        parts = self.section_chunks(doc_id, section, limit=100)
        return "\n".join(c.text.split("\n", 1)[1] if "\n" in c.text else "" for c in parts)

    def version_changes(self, cands: list[Candidate]) -> list[Candidate]:
        """Mark what changed between versions of a section that the evidence holds more than once.

        On the first real eval every mode read I4V-MC-JAHG 5.1 in both versions and said nothing
        changed: one character went from ">10%" to "≥10%". The code compares the versions instead,
        and the note goes on the newer version's chunk, so citations stay real chunks.
        """
        seen: dict[tuple[str, str], dict[str, Candidate]] = {}
        for c in cands:
            m = c.metadata
            seen.setdefault((m["doc_number"], m["section"]), {}).setdefault(m["version"], c)
        notes: dict[str, str] = {}
        for (number, section), by_version in seen.items():
            versions = sorted(by_version, key=version_key)
            for old, new in zip(versions, versions[1:]):
                lines = changed_lines(self.section_text(f"{number}@{old}", section),
                                      self.section_text(f"{number}@{new}", section))
                head = f"[Compared with version {old} of section {section}:"
                body = (" no change in the text.]" if not lines else
                        "\n" + "\n".join(f"- version {old}: {a}\n- version {new}: {b}" for a, b in lines) + "]")
                notes[by_version[new].chunk_id] = notes.get(by_version[new].chunk_id, "") + "\n\n" + head + body
        return [replace(c, text=c.text + notes[c.chunk_id]) if c.chunk_id in notes else c for c in cands]

    def _current(self, doc_number: str) -> str | None:
        return next((d for d, s in sorted(self.bm25.doc_ids(doc_number).items()) if s == "effective"), None)

    # -- graph expansion --
    def expand(self, hits: list[Candidate]) -> list[Candidate]:
        """Follow "see SOP-1042, section 5.4" from the hits to that section of the version the graph points at."""
        seen = {h.chunk_id for h in hits}
        out: list[Candidate] = []
        frontier = hits
        for _ in range(self.hops):
            nxt: list[Candidate] = []
            for h in frontier:
                targets = self._refs_of(h.metadata["doc_id"])
                for m in REFERENCE.finditer(h.text):
                    number, section = m.group(1), m.group(2)
                    if not section or number not in targets:
                        continue
                    c = self.bm25.chunk(f"{targets[number]}#{section}")
                    if self._allowed(c) and c.chunk_id not in seen:
                        c.scores["expanded_from"] = h.chunk_id
                        seen.add(c.chunk_id)
                        nxt.append(c)
            out += nxt
            frontier = nxt
        return out[:MAX_EXPANSIONS]

    # -- tools --
    def search_sops(self, query: str, forced: bool = False) -> str:
        def body() -> tuple[str, list[Candidate]]:
            hits = self.retriever.hybrid_search(query, self.flt)
            found = hits + self.expand(hits)
            return self._render(found), found
        return self._run("search_sops", {"query": query}, body, forced)

    def cited_sections(self) -> set[tuple[str, str]]:
        """(SOP number, section) pairs that the evidence so far points to with "see SOP-x, section y"."""
        return {(m.group(1), m.group(2)) for c in self.evidence.values()
                for m in REFERENCE.finditer(c.text) if m.group(2)}

    def get_section(self, doc_number: str, section: str, version: str = "") -> str:
        def body() -> tuple[str, list[Candidate]]:
            versions = self.bm25.doc_ids(doc_number)
            # Enforced, not just asked for: in testing Nova read documents section by section
            # (1, 3, 4, 5 ...) until its budget ran out.
            if not (version and self.history) and (doc_number, section) not in self.cited_sections():
                return ("get_section only fetches a section the results cite (\"see SOP-x, section y\"), "
                        "or an older version for a history question. Use search_sops instead."), []
            if version:
                if not self.history:
                    return "Older versions are only available when the question asks about document history.", []
                target = f"{doc_number}@{version}"
            else:
                target = self._current(doc_number)
            # Unknown, or a status this question may not use (drafts never; retired only for history).
            if target is None or target not in versions or not matches({"status": versions[target]}, scope_filter(history=self.history)):
                return f"{target or doc_number} is not an approved document.", []
            found = [c for c in self.section_chunks(target, section) if self._allowed(c)]
            if not found:
                sections = list(dict.fromkeys(m["section"] for m in self.bm25.metadata if m["doc_id"] == target))
                return f"{target} has no section {section} in scope. Its sections: {', '.join(sections)}.", []
            return self._render(found), found
        return self._run("get_section", {"doc_number": doc_number, "section": section, "version": version}, body)

    def documents_referencing(self, doc_number: str) -> str:
        def body() -> tuple[str, list[Candidate]]:
            ids = referenced_by(self.graph, doc_number)
            found = [c for c in (self.bm25.chunk(f"{d}#6") for d in ids) if c]
            head = f"Effective SOPs that reference {doc_number}: {', '.join(ids) or 'none'}."
            return head + "\n\n" + self._render(found), found
        return self._run("documents_referencing", {"doc_number": doc_number}, body)

    def references_of(self, doc_number: str) -> str:
        def body() -> tuple[str, list[Candidate]]:
            current = self._current(doc_number)
            if current is None:
                return f"{doc_number} has no effective version.", []
            rows = refers_to(self.graph, current)
            found = [c for c in [self.bm25.chunk(f"{current}#6")] if c]
            head = f"{current} refers to: " + (", ".join(f"{r['ref_number']} ({r['doc_id']})" for r in rows) or "nothing")
            return head + "\n\n" + self._render(found), found
        return self._run("references_of", {"doc_number": doc_number}, body)

    def replaced_by(self, doc_number: str, summary_section: str = "1") -> str:
        def body() -> tuple[str, list[Candidate]]:
            ids = superseded_by(self.graph, doc_number)
            found = [c for d in ids for c in self.section_chunks(d, summary_section, limit=1)]
            head = f"Documents that supersede {doc_number}: {', '.join(ids) or 'none'}."
            return head + "\n\n" + self._render(found), found
        return self._run("replaced_by", {"doc_number": doc_number}, body)


AGENT_SYSTEM = """You collect evidence from approved SOPs so that a later step can answer the user's question. You do not write the answer.

The scope is fixed and the tools enforce it: {scope}.

How to work:
1. Questions about which documents reference an SOP, which SOPs an SOP refers to, or what replaced an SOP: use documents_referencing, references_of or replaced_by.
2. Any other question: the results of a first search for the question are in the user message, together with the sections they cross-reference. If they hold the evidence, reply DONE straight away. Otherwise call search_sops with a different, specific query.
3. Use get_section only for a section a result cites ("see SOP-xxxx, section y") that is not in the results yet{history_section}. Do not read documents section by section.{history}

Use at most {max_calls} tool calls. When you have the evidence, reply with the single word DONE."""


REAL_AGENT_SYSTEM = """You collect evidence from clinical trial protocols so that a later step can answer the user's question. You do not write the answer.

The scope is fixed and the tools enforce it: {scope}.

How to work:
1. Questions about which protocol version replaced another: use replaced_by.
2. Any other question: the results of a first search for the question are in the user message. If they hold the evidence, reply DONE straight away. Otherwise call search_protocols with a different, specific query.{history}

Use at most {max_calls} tool calls. When you have the evidence, reply with the single word DONE."""


def agent_prompt(res: Resolution, check: ScopeCheck, prof: CorpusProfile | None = None) -> str:
    if (prof or SYNTHETIC).corpus == "real":
        scope = "protocols " + ", ".join(res.doc_numbers) if res.doc_numbers else "every effective protocol"
        # Without "search first", Nova guessed section numbers (4.1 for inclusion criteria; it is 5.1 in JAHG).
        history = ("\n3. This question is about protocol history: search_protocols covers every version, so search "
                   "for the topic first (such as \"inclusion criteria\"). Use get_section only to fetch the same section "
                   "number from the other version when a result shows it in one version only.") if check.history else ""
        return REAL_AGENT_SYSTEM.format(scope=scope, history=history, max_calls=MAX_TOOL_CALLS)
    parts = [f"site {res.site}" if res.site else "any site", f"product {res.product}" if res.product else "any product"]
    if res.doc_numbers:
        parts.append("documents " + ", ".join(res.doc_numbers))
    history = ("\n4. This question is about document history: search includes retired versions, "
               "and get_section accepts a version number.") if check.history else ""
    history_section = ", or the same section in an older version" if check.history else ""
    return AGENT_SYSTEM.format(scope="; ".join(parts), history=history, history_section=history_section,
                               max_calls=MAX_TOOL_CALLS)


def make_tools(box: Toolbox) -> list[Any]:
    from strands import tool

    @tool
    def search_sops(query: str) -> str:
        """Search the approved SOP sections in scope. Results include cross-referenced sections.

        Args:
            query: a short search query, such as "LOD sample frequency at the granulator outlet"
        """
        return box.search_sops(query)

    @tool
    def get_section(doc_number: str, section: str, version: str = "") -> str:
        """Fetch one section of an approved SOP, such as SOP-1042 section 5.4.

        Args:
            doc_number: the SOP number, such as SOP-1042
            section: the section number, such as 5.4
            version: only for history questions: a specific version, such as 2
        """
        return box.get_section(doc_number, section, version)

    @tool
    def documents_referencing(doc_number: str) -> str:
        """List the effective SOPs that reference a given SOP number.

        Args:
            doc_number: the SOP number, such as SOP-1010
        """
        return box.documents_referencing(doc_number)

    @tool
    def references_of(doc_number: str) -> str:
        """List the SOPs that the effective version of a given SOP refers to.

        Args:
            doc_number: the SOP number, such as SOP-1070
        """
        return box.references_of(doc_number)

    @tool
    def replaced_by(doc_number: str) -> str:
        """List the documents that supersede (replace) a given SOP number.

        Args:
            doc_number: the SOP number, such as SOP-1020
        """
        return box.replaced_by(doc_number)

    return [search_sops, get_section, documents_referencing, references_of, replaced_by]


def make_real_tools(box: Toolbox) -> list[Any]:
    """Protocol wording. No reference tools: protocols in this corpus don't cite each other."""
    from strands import tool

    @tool
    def search_protocols(query: str) -> str:
        """Search the protocol sections in scope.

        Args:
            query: a short search query, such as "HbA1c inclusion range at screening"
        """
        return box.search_sops(query)

    @tool
    def get_section(doc_number: str, section: str, version: str) -> str:
        """Fetch one section of an older protocol version. Only for questions about protocol history.

        Args:
            doc_number: the protocol number, such as H9X-MC-GBGE
            section: the section number, such as 5.2, or "preamble" for the synopsis
            version: the version number, such as 1
        """
        return box.get_section(doc_number, section, version)

    @tool
    def replaced_by(doc_number: str) -> str:
        """List the protocol versions that supersede (replace) versions of a given protocol number.

        Args:
            doc_number: the protocol number, such as I4V-MC-JAHG
        """
        return box.replaced_by(doc_number, summary_section="preamble")

    return [search_protocols, get_section, replaced_by]


@dataclass(frozen=True)
class CorpusProfile:
    """What differs between corpora in graph mode: prompts, clarification and the agent's tools."""
    corpus: str
    scope_system: str
    dimensions: tuple[tuple[str, str], ...]
    ask_trial: bool
    make_tools: Callable[[Toolbox], list[Any]]
    nothing_matches: str
    topic_search: bool = False
    compare_versions: bool = False  # history questions: mark changed lines between versions of a section



SYNTHETIC = CorpusProfile("synthetic", SCOPE_SYSTEM, DIMENSIONS, False, make_tools, "No approved SOP section")
# Real: no sites in the taxonomy, and products don't separate trials, so the trial is what's asked.
# A long history question ("how did X change between the original and amendment (d)?") ranks the
# change-summary appendix above X itself, and Nova did not rephrase it, so the code searches the topic.
REAL = CorpusProfile("real", REAL_SCOPE_SYSTEM, (), True, make_real_tools, "No protocol section", topic_search=True,
                     compare_versions=True)
PROFILES = {"synthetic": SYNTHETIC, "real": REAL}


def profile(settings: Settings) -> CorpusProfile:
    return PROFILES[settings.corpus]


class AgentCallLogger:
    """One llm_calls.jsonl line per agent model call.

    Strands updates its token totals only after the after-call hook, so each line is
    completed at the next model call, or at finish().
    """

    def __init__(self, path: Any, model: str) -> None:
        self.path, self.model = path, model
        self.calls = 0
        self.pending: dict[str, Any] | None = None
        self.seen = (0, 0)
        self.started = 0.0

    @staticmethod
    def _usage(agent: Any) -> tuple[int, int]:
        u = agent.event_loop_metrics.accumulated_usage
        return u.get("inputTokens", 0), u.get("outputTokens", 0)

    def _flush(self, agent: Any) -> None:
        if self.pending is None:
            return
        tokens_in, tokens_out = self._usage(agent)
        self.pending.update(input_tokens=tokens_in - self.seen[0], output_tokens=tokens_out - self.seen[1])
        self.seen = (tokens_in, tokens_out)
        log_call(self.path, self.pending)
        self.pending = None

    def before(self, event: Any) -> None:
        self._flush(event.agent)
        if self.calls >= MAX_MODEL_CALLS:
            event.cancel = "DONE"
            return
        self.started = time.perf_counter()

    def after(self, event: Any) -> None:
        self.calls += 1
        stop = event.stop_response
        self.pending = {
            "ts": datetime.now(timezone.utc).isoformat(), "purpose": "agent:graph", "model": self.model,
            "stop_reason": stop.stop_reason if stop else None,
            "latency_ms": round((time.perf_counter() - self.started) * 1000),
            "ok": event.exception is None,
            **({"error": str(event.exception)[:300]} if event.exception else {}),
        }

    def finish(self, agent: Any) -> dict[str, int]:
        self._flush(agent)
        return {"model_calls": self.calls, "input_tokens": self.seen[0], "output_tokens": self.seen[1]}


AgentRunner = Callable[[Toolbox, str, str], dict[str, Any]]  # (toolbox, user message, system prompt)


def strands_runner(settings: Settings) -> AgentRunner:
    from strands import Agent
    from strands.hooks import AfterModelCallEvent, BeforeModelCallEvent
    from strands.models.bedrock import BedrockModel

    model = BedrockModel(boto_session=aws_session(settings), boto_client_config=aws_retry_config(),
                         model_id=settings.llm_model_id, temperature=0, max_tokens=1024)

    def run(box: Toolbox, message: str, system_prompt: str) -> dict[str, Any]:
        agent = Agent(model=model, tools=profile(settings).make_tools(box), system_prompt=system_prompt,
                      callback_handler=None)
        calls = AgentCallLogger(settings.llm_log_path, settings.llm_model_id)
        agent.add_hook(calls.before, BeforeModelCallEvent)
        agent.add_hook(calls.after, AfterModelCallEvent)
        try:
            text = str(agent(message)).strip()
        finally:
            info = calls.finish(agent)
        return {**info, "final_text": text[:200]}

    return run


# ---------- 4. run one question ----------

def _scope_log(check: ScopeCheck, res: Resolution, flt: dict[str, Any] | None) -> dict[str, Any]:
    return {"site": res.site, "product": res.product, "equipment": res.equipment, "history": check.history,
            "process_node": check.process_node, "doc_numbers": res.doc_numbers, "filled": res.filled,
            "from_reply": res.from_reply, "filter": flt}


def _usage(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record.get(k) for k in ("model", "input_tokens", "output_tokens", "latency_ms")}


def _early_result(question: str, status: str, started: float, settings: Settings, **fields: Any) -> dict[str, Any]:
    """A clarifying question, a graph "not found" or a failed scope check: logged, with no search."""
    result = {
        "ts": datetime.now(timezone.utc).isoformat(), "mode": MODE, "status": status, "question": question,
        "retrieved": [], "found": None, "answer": None, "citations": [], "dropped_citations": [], "usage": None,
        "error": None, **fields,
    }
    result["latency_ms"] = {"total": round((time.perf_counter() - started) * 1000)}
    log_call(settings.answers_log_path, result)
    return result


def run(question: str, *, reply: dict[str, str] | None = None, retriever: Retriever, graph: Any, client: Any,
        settings: Settings, taxonomy: dict[str, Any], agent_runner: AgentRunner) -> dict[str, Any]:
    """Answer one question, or return {"status": "clarify", ...}. Call again with reply={...} to answer it."""
    started = time.perf_counter()
    prof = profile(settings)
    node, votes, relevance = detect_step(retriever, question)
    if relevance is not None and relevance < MIN_RELEVANCE:
        return _early_result(question, "answer", started, settings, scope={}, found=False, answer=NOT_FOUND,
                             note=f"{prof.nothing_matches} matches this question (top rerank score {relevance:.3f}).",
                             scope_check={"step_votes": votes, "relevance": relevance})
    try:
        known = sorted({m["doc_number"] for m in retriever.bm25.metadata}) if prof.ask_trial and retriever.bm25 else None
        check, record = check_scope(client, settings, taxonomy, question, node, known)
    except LLMError as e:
        return _early_result(question, "answer", started, settings, scope={}, error=str(e))
    res = resolve_scope(graph, check, reply, prof)
    extra = {"scope_check": {**asdict(check), "step_votes": votes, "relevance": relevance}, "scope_usage": _usage(record)}

    if res.action == "ask":
        return _early_result(question, "clarify", started, settings, scope=_scope_log(check, res, None),
                             clarification=clarification_text(res.ask, trial_titles(retriever)), options=res.ask,
                             **extra)
    if res.action == "not_found":
        return _early_result(question, "answer", started, settings, scope=_scope_log(check, res, None),
                             found=False, answer=NOT_FOUND, note=res.note, **extra)
    if TRIAL in res.open:
        same, trial_record, seen = trials_agree(client, settings, retriever, question, res.open[TRIAL], check.history)
        extra.update(trial_check={"same_answer": same, "chunk_ids": seen},
                     **({"trial_check_usage": _usage(trial_record)} if trial_record else {}))
        if not same:
            ask = {TRIAL: res.open[TRIAL]}
            return _early_result(question, "clarify", started, settings, scope=_scope_log(check, res, None),
                                 clarification=clarification_text(ask, trial_titles(retriever)), options=ask, **extra)
        res.open = {}  # every trial says the same: search them all and answer once

    flt = search_filter(res, check.history)
    box = Toolbox(retriever, graph, flt, check.history, hops=settings.expand_hops,
                  scope=scope_filter(res.site, res.product, check.history))
    first = box.search_sops(question, forced=True)  # guided: the code, not the agent, runs the first search
    box.trace[-1]["tool"] = "first_search"
    if prof.topic_search and check.history and check.topic and check.topic.lower() != question.lower():
        first += "\n\n" + box.search_sops(check.topic, forced=True)
        box.trace[-1]["tool"] = "topic_search"
    if res.open:
        # One SOP covers several products: ask only if its top section gives values per product.
        top = next(iter(box.evidence.values()), None)
        split = split_by(top.text, res.open) if top else {}
        if split:
            return _early_result(question, "clarify", started, settings, scope=_scope_log(check, res, flt),
                                 clarification=clarification_text(split), options=split,
                                 tool_trace=box.trace, **extra)
    agent_info: dict[str, Any] = {}
    message = f"Question: {question}\n\nFirst search results (already kept as evidence):\n{first}"

    def gather() -> list[Candidate]:
        try:
            agent_info.update(agent_runner(box, message, agent_prompt(res, check, prof)))
        except Exception as e:  # the answer step still runs on whatever was found, or on a plain search
            agent_info["error"] = f"{type(e).__name__}: {e}"[:300]
        if not box.evidence:  # never answer without evidence: search with the question itself
            box.search_sops(question, forced=True)
            agent_info["fallback_search"] = True
        evidence = list(box.evidence.values())
        if prof.compare_versions and check.history:
            evidence = box.version_changes(evidence)
        return evidence

    extra.update(tool_trace=box.trace, agent=agent_info)
    return answer_question(mode=MODE, question=question, scope=_scope_log(check, res, flt), search=gather,
                           client=client, settings=settings, extra=extra, started=started)


def trial_titles(retriever: Retriever) -> dict[str, str]:
    """Protocol number -> title of its effective version, read from chunk heading paths ("<number> v<version> <title> > ...")."""
    if retriever.bm25 is None:
        return {}
    out: dict[str, str] = {}
    for m in retriever.bm25.metadata:
        if m["status"] == "effective" and m["doc_number"] not in out:
            head = m.get("heading_path", "").split(" > ")[0]
            title = head.removeprefix(f"{m['doc_number']} v{m['version']} ").strip()
            out[m["doc_number"]] = title if len(title) <= 90 else title[:87].rstrip() + "..."
    return out


def ask_user(options: dict[str, list[str]]) -> dict[str, str]:
    reply = {}
    for dim, values in options.items():
        for i, v in enumerate(values, 1):
            print(f"  {i}. {v}")
        choice = input(f"{dim}> ").strip()
        reply[dim] = values[int(choice) - 1] if choice.isdigit() and 0 < int(choice) <= len(values) else choice
    return reply


def main() -> None:
    s = get_settings()
    taxonomy = json.loads(s.taxonomy_path.read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--site", choices=taxonomy["sites"], help="answer the site question up front")
    parser.add_argument("--product", choices=taxonomy["product_generations"], help="answer the product question up front")
    parser.add_argument("--trial", help="CORPUS=real: answer the trial question up front (a protocol number)")
    parser.add_argument("--no-input", action="store_true", help="print a clarifying question instead of waiting")
    args = parser.parse_args()

    from load_graph import make_graph_client

    deps = dict(retriever=make_retriever(s), graph=make_graph_client(s), client=make_bedrock_client(s),
                settings=s, taxonomy=taxonomy, agent_runner=strands_runner(s))
    reply = {k: v for k, v in (("site", args.site), ("product", args.product), (TRIAL, args.trial)) if v}
    result = run(args.question, reply=reply, **deps)
    if result["status"] == "clarify":
        print(result["clarification"])
        if args.no_input or not sys.stdin.isatty():
            print("options: " + json.dumps(result["options"]))
            return
        result = run(args.question, reply={**reply, **ask_user(result["options"])}, **deps)
        if result["status"] == "clarify":
            sys.exit("that is not one of the options")
    print_result(result)
    if result.get("note"):
        print(f"Note: {result['note']}")
    if result["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
