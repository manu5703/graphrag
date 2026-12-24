"""Step 9: run every mode on eval/questions.jsonl, score the results, write results/<run>.md.

Running and scoring are separate. A run writes one raw line per question and mode to
results/runs/<run>/raw.jsonl (the full result each mode returns). Scoring reads only
that file, so a metric can be fixed or added and re-scored with no AWS calls.

Modes:
  vector         question only
  filtered       question + the eval's scope_given as --site/--product (never asks)
  filtered_full  question + scope_given + clarification_reply: filtered mode with the full scope,
                 to separate "got the scope right" from what graph scoping adds
  graph          question only; if it asks, the eval's clarification_reply is sent as a second call

    python eval.py                          # all modes, all questions (~270 Nova calls, ~$0.30)
    python eval.py --modes graph --ids q28,q33
    python eval.py --resume results/runs/2026-12-22_1530
    python eval.py --score results/runs/2026-12-22_1530   # re-score only, no AWS calls
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from config import ROOT, Settings, get_settings
from retrieval import NOT_FOUND, BM25Index

MODES = ("vector", "filtered", "filtered_full", "graph")

# us-east-1, on-demand standard tier, from the AWS Price List API on 2026-12-22.
# The us. cross-region profile is priced like in-region. Embeddings are left out:
# they are almost all cached, and Titan V2 costs $0.02 per 1M tokens.
PRICE_PER_1M = {"input": 0.33, "output": 2.75}
REQUIREMENT_WORDS = ("must not", "must", "should", "may")


# ---------- running ----------

def make_runners(settings: Settings) -> dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]]:
    """One function per mode: question -> list of turn results. Heavy objects are built once."""
    import filtered_rag
    import graph_rag
    import vector_rag
    from llm import make_bedrock_client
    from load_graph import make_graph_client
    from retrieval import make_retriever

    retriever = make_retriever(settings)  # hybrid; vector mode uses its vector_search only
    client = make_bedrock_client(settings)
    graph_deps: dict[str, Any] = {}

    def graph_ready() -> dict[str, Any]:
        if not graph_deps:  # Neo4j and Strands only when graph mode runs
            graph_deps.update(retriever=retriever, graph=make_graph_client(settings), client=client, settings=settings,
                              taxonomy=json.loads(settings.taxonomy_path.read_text()),
                              agent_runner=graph_rag.strands_runner(settings))
        return graph_deps

    def vector(q: dict[str, Any]) -> list[dict[str, Any]]:
        return [vector_rag.run(q["question"], retriever=retriever, client=client, settings=settings)]

    def filtered(q: dict[str, Any], full: bool = False) -> list[dict[str, Any]]:
        scope = dict(q["scope_given"])
        if full:
            scope.update({k: v for k, v in (q["clarification_reply"] or {}).items() if v})
        return [filtered_rag.run(q["question"], site=scope.get("site"), product=scope.get("product"),
                                 trial=scope.get("trial"), history=q["category"] == "history",
                                 retriever=retriever, client=client, settings=settings)]

    def graph(q: dict[str, Any]) -> list[dict[str, Any]]:
        deps = graph_ready()
        turns = [graph_rag.run(q["question"], **deps)]
        if turns[0]["status"] == "clarify" and q["clarification_reply"]:
            turns.append(graph_rag.run(q["question"], reply=q["clarification_reply"], **deps))
        return turns

    return {"vector": vector, "filtered": filtered, "filtered_full": lambda q: filtered(q, full=True), "graph": graph}


def load_raw(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def run_eval(questions: list[dict[str, Any]], modes: list[str], run_dir: Path,
             runners: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]]) -> None:
    """Append one raw line per (mode, question) not already in the run, so --resume skips finished work."""
    raw_path = run_dir / "raw.jsonl"
    done = {(r["mode"], r["id"]) for r in load_raw(raw_path)}
    todo = [(m, q) for m in modes for q in questions if (m, q["id"]) not in done]
    print(f"{len(todo)} to run, {len(done)} already in {raw_path}")
    run_dir.mkdir(parents=True, exist_ok=True)
    for i, (mode, q) in enumerate(todo, 1):
        started = time.perf_counter()
        try:
            record = {"id": q["id"], "mode": mode, "turns": runners[mode](q)}
        except Exception as e:  # one failed question must not stop the run; it scores as wrong
            record = {"id": q["id"], "mode": mode, "turns": [], "error": f"{type(e).__name__}: {e}"[:300]}
        with raw_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        status = record.get("error") or record["turns"][-1].get("answer") or record["turns"][-1].get("status")
        print(f"[{i}/{len(todo)}] {mode:<13} {q['id']} {time.perf_counter() - started:5.1f}s  {str(status)[:70]}")


# ---------- scoring helpers (pure) ----------

def normalize(text: str) -> str:
    """Spelling differences that don't change a fact: case, units, the multiplication sign, spacing."""
    t = text.lower().replace("×", "x").replace("\u2009", " ").replace("\u00a0", " ")
    t = re.sub(r"(?<=\d)-(?=(?:mg|mm|g|ml|kg|days?|weeks?|months?)\b)", " ", t)  # "2-mg tablet" states "2 mg"
    t = re.sub(r"\b(minutes?|mins?)\b", "min", t)
    t = re.sub(r"\b(hours?|hrs?)\b", "h", t)
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " x ", t)
    t = re.sub(r"\bversion\s+(?=\d)", "v", t)  # "version 3" and the chunk header's "v3" are one fact
    t = re.sub(r"\b(one|two)-sided\b", lambda m: {"one": "1", "two": "2"}[m.group(1)] + "-sided", t)
    t = re.sub(r"\s+%", "%", t)
    return re.sub(r"\s+", " ", t).strip()


def contains(text: str, needle: str) -> bool:
    return normalize(needle) in normalize(text)


def missing_facts(text: str, facts: list[str]) -> list[str]:
    return [f for f in facts if not contains(text, f)]


def forbidden_hits(labels: list[str], forbidden: list[str]) -> list[str]:
    """Citation labels matching a forbidden entry: "SOP-1102" matches "SOP-1102 v1 §5.5", not "SOP-11020"."""
    return [lab for lab in labels for f in forbidden if lab == f or lab.startswith(f + " ")]


def has_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text.lower()) is not None


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, so p95 of 40 answers is the 38th fastest."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(p / 100 * len(ordered) + 0.5) - 1))]


def turn_cost(turn: dict[str, Any]) -> dict[str, int]:
    """Nova calls and tokens of one turn: answer, scope check, trial check and agent."""
    calls = tokens_in = tokens_out = 0
    for usage in (turn.get("usage"), turn.get("scope_usage"), turn.get("trial_check_usage")):
        if usage:
            calls += 1
            tokens_in += usage.get("input_tokens") or 0
            tokens_out += usage.get("output_tokens") or 0
    agent = turn.get("agent") or {}
    calls += agent.get("model_calls") or 0
    tokens_in += agent.get("input_tokens") or 0
    tokens_out += agent.get("output_tokens") or 0
    return {"calls": calls, "input_tokens": tokens_in, "output_tokens": tokens_out}


def dollars(tokens_in: int, tokens_out: int) -> float:
    return tokens_in * PRICE_PER_1M["input"] / 1e6 + tokens_out * PRICE_PER_1M["output"] / 1e6


def section_id(chunk_id: str) -> str:
    """doc@version#section of a chunk: the split strategy's "#5.2~1" is part of section 5.2."""
    return chunk_id.split("~", 1)[0]


def true_scope(q: dict[str, Any]) -> dict[str, str]:
    scope = {k: v for k, v in q["scope_given"].items() if v}
    scope.update({k: v for k, v in (q["clarification_reply"] or {}).items() if v})
    return scope


# ---------- scoring one question ----------

def score_question(q: dict[str, Any], record: dict[str, Any], chunks: BM25Index) -> dict[str, Any]:
    turns = record.get("turns") or []
    final = turns[-1] if turns else {}
    asked = bool(turns) and turns[0].get("status") == "clarify"
    answer = final.get("answer") if final.get("status") == "answer" and not final.get("error") else None
    refused = answer == NOT_FOUND
    citations = final.get("citations") or []
    labels = [c["label"] for c in citations]
    cited = [chunks.chunk(c["chunk_id"]) for c in citations]
    cited = [c for c in cited if c is not None]
    retrieved = [r["chunk_id"].split("@")[0] for r in final.get("retrieved") or []]
    expected_docs = {e["doc_number"] for e in q["expected"]}
    expected_chunks = {f"{e['doc_number']}@{e['version']}#{e['section']}" for e in q["expected"]}
    gave_answer = answer is not None and not refused
    s: dict[str, Any] = {"id": q["id"], "category": q["category"], "asked": asked, "refused": refused,
                         "error": record.get("error") or final.get("error")}

    # answer
    if q["answerable"]:
        s["missing"] = missing_facts(answer or "", q["must_contain"]) if gave_answer else list(q["must_contain"])
        s["correct"] = gave_answer and not s["missing"]
        s["false_refusal"] = refused
    else:
        # "accept": an answer that explains why there is no answer (r37: the trial enrols adults only)
        # also handles the question, if it states those facts and cites one of those sections.
        alt = q.get("accept")
        s["accepted"] = bool(alt) and gave_answer and not missing_facts(answer or "", alt["must_contain"]) and bool(
            {f"{e['doc_number']}@{e['version']}#{e['section']}" for e in alt["expected"]}
            & {section_id(c["chunk_id"]) for c in citations})
        s["missing"], s["correct"], s["false_refusal"] = [], refused or s["accepted"], False

    # retrieval
    if q["answerable"]:
        s["recall5"] = len(expected_docs & set(retrieved[:5])) / len(expected_docs)
        s["recall_ctx"] = len(expected_docs & set(retrieved)) / len(expected_docs)
    s["context_size"] = len(retrieved)

    # citations: scope, version, forbidden, support
    scope = true_scope(q)
    if cited and scope:
        s["scope_ok"] = all((not scope.get("site") or scope["site"] in c.metadata["sites"])
                            and (not scope.get("product") or scope["product"] in c.metadata["products"])
                            and (not scope.get("trial") or scope["trial"] == c.metadata["doc_number"]) for c in cited)
    if cited:
        # A history question asks about an old version: any section of that version may be cited.
        allowed_old = {f"{e['doc_number']}@{e['version']}" for e in q["expected"]} if q["category"] == "history" else set()
        s["version_ok"] = all(c.metadata["status"] == "effective" or c.metadata["doc_id"] in allowed_old for c in cited)
    s["forbidden"] = forbidden_hits(labels, q["forbidden"])
    if q["answerable"] and gave_answer:
        cited_text = "\n".join(c.text for c in cited)
        s["citation_ok"] = bool(expected_chunks & {section_id(c.chunk_id) for c in cited}) and not missing_facts(cited_text, q["must_contain"])
        # A cited chunk earns its place if it is an expected section or states one of the required facts.
        useful = [section_id(c.chunk_id) in expected_chunks or any(contains(c.text, f) for f in q["must_contain"]) for c in cited]
        s["citation_precision"] = sum(useful) / len(useful) if useful else 0.0

    # clarification
    needed = q["needs_clarification"]
    s["clarify_needed"] = needed
    if asked:
        options = turns[0].get("options") or {}
        s["clarify_right_fields"] = sorted(options) == sorted(q["clarify_on"])
        s["clarify_right_options"] = bool(q["valid_options"]) and all(
            sorted(options.get(k, [])) == sorted(v) for k, v in q["valid_options"].items())
    s["clarify_ok"] = asked == needed and (not asked or (s["clarify_right_fields"] and s["clarify_right_options"]))

    # requirement strength
    if q["modality"]:
        word = q["modality"]
        s["modality_ok"] = gave_answer and has_word(answer, word) and (word == "must not" or not has_word(answer, f"{word} not"))

    # latency and cost
    s["latency_ms"] = sum((t.get("latency_ms") or {}).get("total", 0) for t in turns)
    costs = [turn_cost(t) for t in turns]
    s["calls"] = sum(c["calls"] for c in costs)
    s["input_tokens"] = sum(c["input_tokens"] for c in costs)
    s["output_tokens"] = sum(c["output_tokens"] for c in costs)
    s["cost"] = dollars(s["input_tokens"], s["output_tokens"])
    s["labels"] = labels
    return s


# ---------- aggregating and reporting ----------

def ratio(hits: int, total: int) -> dict[str, Any]:
    return {"hits": hits, "total": total, "pct": round(100 * hits / total, 1) if total else None}


def summarize(scores: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [s for s in scores if "recall5" in s]
    given = [s for s in scores if "citation_ok" in s]
    with_scope = [s for s in scores if "scope_ok" in s]
    with_cites = [s for s in scores if "version_ok" in s]
    modal = [s for s in scores if "modality_ok" in s]
    needed = [s for s in scores if s["clarify_needed"]]
    not_needed = [s for s in scores if not s["clarify_needed"]]
    unanswerable = [s for s in scores if s["category"] == "unanswerable"]
    lat = [s["latency_ms"] for s in scores]
    return {
        "questions": len(scores),
        "correct": ratio(sum(s["correct"] for s in scores), len(scores)),
        "recall5": round(statistics.mean(s["recall5"] for s in answerable), 3) if answerable else None,
        "recall_ctx": round(statistics.mean(s["recall_ctx"] for s in answerable), 3) if answerable else None,
        "context_size": round(statistics.mean(s["context_size"] for s in scores), 1),
        "scope_ok": ratio(sum(s["scope_ok"] for s in with_scope), len(with_scope)),
        "version_ok": ratio(sum(s["version_ok"] for s in with_cites), len(with_cites)),
        "forbidden": ratio(sum(bool(s["forbidden"]) for s in scores), len(scores)),
        "clarify_ok": ratio(sum(s["clarify_ok"] for s in scores), len(scores)),
        "asked_when_needed": ratio(sum(s["asked"] for s in needed), len(needed)),
        "asked_when_not_needed": ratio(sum(s["asked"] for s in not_needed), len(not_needed)),
        "citation_ok": ratio(sum(s["citation_ok"] for s in given), len(given)),
        "citation_precision": round(statistics.mean(s["citation_precision"] for s in given), 3) if given else None,
        "modality_ok": ratio(sum(s["modality_ok"] for s in modal), len(modal)),
        "refusal": ratio(sum(s["refused"] or s["accepted"] for s in unanswerable), len(unanswerable)),
        "false_refusal": ratio(sum(s["false_refusal"] for s in answerable), len(answerable)),
        "latency_p50": round(percentile(lat, 50)),
        "latency_p95": round(percentile(lat, 95)),
        "calls_per_answer": round(statistics.mean(s["calls"] for s in scores), 2),
        "cost_per_answer": round(statistics.mean(s["cost"] for s in scores), 5),
        "cost_total": round(sum(s["cost"] for s in scores), 4),
        "errors": sum(bool(s["error"]) for s in scores),
    }


def failure_reasons(s: dict[str, Any], q: dict[str, Any]) -> list[str]:
    out = []
    if s["error"]:
        out.append(f"error: {s['error'][:80]}")
    if not s["clarify_ok"]:
        if s["asked"] and not s["clarify_needed"]:
            out.append("asked when not needed")
        elif not s["asked"] and s["clarify_needed"]:
            out.append("did not ask")
        else:
            out.append("asked with wrong fields or options")
    if s["false_refusal"]:
        out.append("said not found")
    elif q["answerable"] and s["missing"]:
        out.append(f"missing {s['missing']}")
    if not q["answerable"] and not s["refused"] and not s["accepted"]:
        out.append("asked instead of saying not found" if s["asked"] else "answered an unanswerable question")
    if s["forbidden"]:
        out.append(f"forbidden citation {s['forbidden']}")
    if s.get("version_ok") is False:
        out.append("cited a retired or draft version")
    if s.get("scope_ok") is False:
        out.append("cited out-of-scope site or product")
    if s.get("citation_ok") is False:
        out.append("citations do not support the answer")
    if s.get("modality_ok") is False:
        out.append(f"requirement word '{q['modality']}' lost")
    return out


def fmt(r: dict[str, Any] | None) -> str:
    return "-" if not r or not r["total"] else f"{r['hits']}/{r['total']}"


COLUMNS = [
    ("Correct", lambda m: fmt(m["correct"])),
    ("Recall@5", lambda m: f"{m['recall5']:.2f}"),
    ("Recall (context)", lambda m: f"{m['recall_ctx']:.2f} ({m['context_size']})"),
    ("Scope ok", lambda m: fmt(m["scope_ok"])),
    ("Version ok", lambda m: fmt(m["version_ok"])),
    ("Forbidden cited", lambda m: fmt(m["forbidden"])),
    ("Clarification", lambda m: fmt(m["clarify_ok"])),
    ("Asked: needed / not", lambda m: f"{fmt(m['asked_when_needed'])} / {fmt(m['asked_when_not_needed'])}"),
    ("Citations support", lambda m: fmt(m["citation_ok"])),
    ("Cite precision", lambda m: f"{m['citation_precision']:.2f}" if m["citation_precision"] is not None else "-"),
    ("Requirement word", lambda m: fmt(m["modality_ok"])),
    ("Refusal", lambda m: fmt(m["refusal"])),
    ("False refusal", lambda m: fmt(m["false_refusal"])),
    ("p50 / p95 s", lambda m: f"{m['latency_p50'] / 1000:.1f} / {m['latency_p95'] / 1000:.1f}"),
    ("Calls", lambda m: f"{m['calls_per_answer']:.1f}"),
    ("$ / answer", lambda m: f"{m['cost_per_answer']:.4f}"),
]


def main_table(summary: dict[str, dict[str, Any]]) -> str:
    head = "| Mode | " + " | ".join(c for c, _ in COLUMNS) + " |"
    sep = "|" + " --- |" * (len(COLUMNS) + 1)
    rows = [f"| {mode} | " + " | ".join(f(m) for _, f in COLUMNS) + " |" for mode, m in summary.items()]
    return "\n".join([head, sep, *rows])


def category_table(scores: dict[str, list[dict[str, Any]]]) -> str:
    modes = list(scores)
    cats = list(dict.fromkeys(s["category"] for s in next(iter(scores.values()))))
    lines = ["| Category | n | " + " | ".join(modes) + " |", "|" + " --- |" * (len(modes) + 2)]
    for cat in cats:
        n = sum(s["category"] == cat for s in scores[modes[0]])
        cells = [f"{sum(s['correct'] for s in scores[m] if s['category'] == cat)}" for m in modes]
        lines.append(f"| {cat} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def file_hash(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        for f in sorted(p.rglob("*") if p.is_dir() else [p]):
            if f.is_file():
                h.update(f.read_bytes())
    return h.hexdigest()[:10]


def run_info(settings: Settings, run_dir: Path) -> str:
    root = ROOT
    return "\n".join([
        f"- Corpus: `{settings.corpus}`",
        f"- Run: `{run_dir.relative_to(root) if run_dir.is_relative_to(root) else run_dir}`",
        f"- LLM: `{settings.llm_model_id}` (temperature 0); embeddings: `{settings.embed_model_id}` ({settings.embed_dim} dims)",
        f"- Retrieval: top_k {settings.top_k}, candidates {settings.candidates}, RRF k {settings.rrf_k}, "
        f"rerank `{settings.rerank_backend}` (`{settings.local_rerank_model}`), expand hops {settings.expand_hops}",
        f"- Graph: {settings.graph_backend}; vector store: {settings.vector_backend}",
        f"- Hashes: docs `{file_hash(settings.docs_dir)}`, questions `{file_hash(settings.questions_path)}`, "
        f"code `{file_hash(*(root / f for f in ('retrieval.py', 'graph_rag.py', 'llm.py', 'vector_rag.py', 'filtered_rag.py')))}`",
        f"- Prices: Nova 2 Lite ${PRICE_PER_1M['input']}/1M input, ${PRICE_PER_1M['output']}/1M output tokens "
        "(us-east-1 on-demand, AWS Price List API 2026-12-22)",
        "- Scoring is deterministic (no LLM judge): a fact counts when its `must_contain` string appears after "
        "normalising case, units and spacing, so a paraphrase such as \"three 10 g samples\" for \"3 × 10 g\" counts as missing.",
    ])


def score_run(run_dir: Path, settings: Settings, questions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    chunks = BM25Index.load(settings.bm25_path)
    by_id = {q["id"]: q for q in questions}
    raw = load_raw(run_dir / "raw.jsonl")
    latest = {(r["mode"], r["id"]): r for r in raw}  # a re-run of a question replaces the earlier line
    modes = [m for m in MODES if any(k[0] == m for k in latest)]
    scores = {m: [score_question(q, latest[(m, q["id"])], chunks) for q in questions if (m, q["id"]) in latest]
              for m in modes}
    summary = {m: summarize(s) for m, s in scores.items()}

    total_cost = sum(m["cost_total"] for m in summary.values())
    parts = [f"# Eval results: {run_dir.name}", "", run_info(settings, run_dir), "",
             "## Main table", "", main_table(summary), "",
             f"Questions per mode: {', '.join(f'{m} {v['questions']}' for m, v in summary.items())}. "
             f"Total Nova cost of this run: ${total_cost:.3f}.", "",
             "Recall (context) is over all chunks passed to the answer step; the number in brackets is the mean "
             "context size. Scope ok and Version ok are over answers that cite something (and, for scope, have a "
             "site or product in the eval). Citations support: an expected section is cited and every required "
             "fact appears in the cited text.", "",
             "## Correct answers by category", "", category_table(scores), "", "## Failures", ""]
    for m, rows in scores.items():
        parts.append(f"### {m}")
        fails = [(s, failure_reasons(s, by_id[s["id"]])) for s in rows]
        fails = [(s, r) for s, r in fails if r]
        parts.extend(f"- **{s['id']}** ({s['category']}): {'; '.join(r)}" for s, r in fails)
        parts.append("" if fails else "- none\n")
        parts.append("")
    report = "\n".join(parts).rstrip() + "\n"
    return report, {"run": run_dir.name, "summary": summary, "scores": scores}


def write_report(run_dir: Path, settings: Settings, questions: list[dict[str, Any]]) -> Path:
    report, data = score_run(run_dir, settings, questions)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    md = settings.results_dir / f"{run_dir.name}.md"
    md.write_text(report)
    md.with_suffix(".json").write_text(json.dumps(data, indent=1))
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", default=",".join(MODES), help=f"comma-separated, from {', '.join(MODES)}")
    parser.add_argument("--ids", help="comma-separated question ids, such as q01,q28")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue a run, skipping finished questions")
    parser.add_argument("--score", type=Path, metavar="RUN_DIR", help="re-score a run only; no AWS calls")
    args = parser.parse_args()
    s = get_settings()
    questions = [json.loads(line) for line in s.questions_path.read_text().splitlines() if line.strip()]
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    modes = [m for m in args.modes.split(",") if m]
    if bad := [m for m in modes if m not in MODES]:
        sys.exit(f"unknown mode(s): {bad}")

    if args.score:
        md = write_report(args.score, s, questions)
    else:
        run_dir = args.resume or s.results_dir / "runs" / datetime.now().strftime("%Y-%m-%d_%H%M%S")
        run_eval(questions, modes, run_dir, make_runners(s))
        md = write_report(run_dir, s, questions)
    text = md.read_text()
    print("\n" + text[text.index("## Main table"):text.index("## Failures")])
    print(f"report: {md}")


if __name__ == "__main__":
    main()
