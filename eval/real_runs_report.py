"""Writes docs/real_eval_runs.md: comparison report of every full real-corpus eval run, re-scored with the current scorer and questions.

No AWS calls: reads results/real/runs/<run>/raw.jsonl. Run: python eval/real_runs_report.py
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["CORPUS"] = "real"
import eval as ev  # noqa: E402
from config import get_settings  # noqa: E402
from retrieval import BM25Index  # noqa: E402

S = get_settings()
CHUNKS = BM25Index.load(S.bm25_path)
QS = {q["id"]: q for q in map(json.loads, open(S.questions_path))}
IDS = list(QS)
MODES = list(ev.MODES)

# (run, code commit, what changed before it, Correct as first reported: vector/filtered/filtered_full/graph)
RUNS = [
    ("2026-12-23_150801", "59b9c82", "First real run: 40 questions, trial-aware scoring.", (27, 32, 36, 29)),
    ("2026-12-23_164418", "0a1c9bb", "Graph asks \"which trial?\" only when the trials' top sections differ; "
     "an answer that cites nothing is \"not found\"; real answer prompt: a value never given is \"not found\".",
     (29, 33, 36, 36)),
    ("2026-12-23_170310", "ca65c02", "Graph history questions: changed lines between versions of a section "
     "are attached to the newer version.", (30, 35, 38, 39)),
    ("2026-12-23_184750", "a63c894", "Every mode: the answer's requirement word follows the cited sentence "
     "(\"must\" -> \"should be discontinued\").", (30, 35, 38, 39)),
]
SCORING = [
    ("0437e46", "after run 1", "hyphenated units (\"2-mg\"); gold sections widened to every section of the same "
     "version that states the facts (scoped, version, history); r14 and r17 no longer require unasked facts"),
    ("ca65c02", "with run 3", "\"one-sided\" = \"1-sided\"; history questions may cite any section of the old version "
     "they ask about; r23 no longer requires \"30\""),
    ("fff1705", "after run 4", "r37 (adolescent dose) also accepts \"adults only, at least 18 years\""),
]


def load(run):
    return {(r["mode"], r["id"]): r for r in map(json.loads, open(f"results/real/runs/{run}/raw.jsonl"))}


raw = {run: load(run) for run, *_ in RUNS}
scores = {run: {k: ev.score_question(QS[k[1]], r, CHUNKS) for k, r in raw[run].items()} for run in raw}
summary = {run: {m: ev.summarize([scores[run][(m, i)] for i in IDS]) for m in MODES} for run in raw}
short = {run: f"Run {n}" for n, (run, *_) in enumerate(RUNS, 1)}


def f(r):
    return f"{r['hits']}/{r['total']}" if r and r["total"] else "-"


L = ["# Real-corpus eval: all runs compared", "",
     f"- Corpus: 14 ClinicalTrials.gov protocol PDFs (`CORPUS=real`), 40 questions in `eval/real_questions.jsonl`",
     f"- LLM: `{S.llm_model_id}` at temperature 0; embeddings Titan V2; local BGE reranker; Neo4j graph",
     "- Every run below is **re-scored with the current scorer and questions** (commit fff1705), so the runs are "
     "comparable. The numbers first reported for each run, under the scoring of the time, are in the last table.",
     "- Smoke runs on a few questions (5 to 20 answers) are left out of the tables and counted only in the cost.", "",
     "## The runs", "", "| Run | Started | Code | What changed before this run | Nova cost |", "| --- | --- | --- | --- | --- |"]
for n, (run, commit, change, _) in enumerate(RUNS, 1):
    cost = sum(s["cost"] for s in scores[run].values())
    L.append(f"| {n} | {run[11:13]}:{run[13:15]} | `{commit}` | {change} | ${cost:.3f} |")

L += ["", "Scoring and question fixes between runs (no new answers, the same runs re-scored):", ""]
L += [f"- `{c}` ({when}): {what}." for c, when, what in SCORING]

L += ["", "## Correct answers per mode", "", "| Mode | " + " | ".join(short[r] for r, *_ in RUNS) + " |",
      "| --- | " + " | ".join("---" for _ in RUNS) + " |"]
for m in MODES:
    L.append(f"| {m} | " + " | ".join(f(summary[r][m]["correct"]) for r, *_ in RUNS) + " |")

L += ["", "## Graph mode, every metric", "", "| Metric | " + " | ".join(short[r] for r, *_ in RUNS) + " |",
      "| --- | " + " | ".join("---" for _ in RUNS) + " |"]
rows = [("Correct", "correct"), ("Recall@5", "recall5"), ("Scope ok", "scope_ok"), ("Version ok", "version_ok"),
        ("Forbidden cited", "forbidden"), ("Clarification", "clarify_ok"), ("Asked when needed", "asked_when_needed"),
        ("Asked when not needed", "asked_when_not_needed"), ("Citations support", "citation_ok"),
        ("Cite precision", "citation_precision"), ("Requirement word", "modality_ok"), ("Refusal", "refusal"),
        ("False refusal", "false_refusal"), ("Latency p50 / p95 (s)", None), ("Nova calls per answer", "calls_per_answer"),
        ("$ per answer", "cost_per_answer")]
for label, key in rows:
    cells = []
    for r, *_ in RUNS:
        g = summary[r]["graph"]
        if key is None:
            cells.append(f"{g['latency_p50'] / 1000:.1f} / {g['latency_p95'] / 1000:.1f}")
        elif isinstance(g[key], dict):
            cells.append(f(g[key]))
        else:
            cells.append(f"{g[key]:.4f}" if key == "cost_per_answer" else str(g[key]))
    L.append(f"| {label} | " + " | ".join(cells) + " |")

L += ["", "## Latest run, all modes", "", ev.main_table(summary[RUNS[-1][0]]), ""]

cats = list(dict.fromkeys(q["category"] for q in QS.values()))
L += ["## Graph mode by category", "", "| Category | n | " + " | ".join(short[r] for r, *_ in RUNS) + " |",
      "| --- | --- | " + " | ".join("---" for _ in RUNS) + " |"]
for c in cats:
    ids = [i for i in IDS if QS[i]["category"] == c]
    L.append(f"| {c} | {len(ids)} | " + " | ".join(str(sum(scores[r][("graph", i)]["correct"] for i in ids)) for r, *_ in RUNS) + " |")

# Question-level view for graph mode: only questions that were wrong at least once.
L += ["", "## Graph mode, question by question", "",
      "Only questions that were wrong in at least one run; ✓ correct, ✗ wrong.", "",
      "| Question | Category | " + " | ".join(short[r] for r, *_ in RUNS) + " | What happened |",
      "| --- | --- | " + " | ".join("---" for _ in RUNS) + " | --- |"]
WHY = {
    "r12": "Asked \"which trial?\" although both trials agree; fixed by the trial check (run 2).",
    "r13": "Same as r12.",
    "r39": "Explained the missing value instead of \"not found\"; fixed in run 2.",
    "r40": "Same as r39 (no citations: now \"not found\").",
    "r20": "Read both versions of 5.1 but said nothing changed (\">10%\" -> \"≥10%\"); fixed by the change notes (run 3).",
    "r06": "\"must\" where the protocol says \"should be discontinued\"; fixed by the requirement-word check (run 4).",
    "r37": "\"Adults only\" or \"not found\" depending on the run; both accepted since fff1705.",
    "r34": "Run 3 dropped \"400 mg\" with the same evidence: answer wording.",
    "r14": "Wrong in run 1 only.",
}
always = 0
for i in IDS:
    marks = [scores[r][("graph", i)]["correct"] for r, *_ in RUNS]
    if all(marks):
        always += 1
        continue
    L.append(f"| {i} | {QS[i]['category']} | " + " | ".join("✓" if x else "✗" for x in marks) + f" | {WHY.get(i, '')} |")
L += ["", f"The other {always} questions were correct in all four runs.", ""]

# Variance: a result that changes between two consecutive runs while the evidence stays identical.
L += ["## Run-to-run variance", "",
      "Questions whose result changed between consecutive runs although retrieval returned exactly the same "
      "chunks. Where no code change explains it, the difference is Nova's wording: temperature 0 is not fully "
      "deterministic, so a single run is good to about ±1 question per mode.", ""]
# Flips that a code change between the two runs explains (same retrieved chunks, different answer step).
EXPLAINED = {(1, "graph", "r39"): "not-found prompt rule", (1, "graph", "r40"): "not-found prompt rule",
             (2, "graph", "r20"): "version change notes"}
flips, explained = Counter(), Counter()
items = []
for (a, *_), (b, *_) in zip(RUNS, RUNS[1:]):
    for m in MODES:
        for i in IDS:
            sa, sb = scores[a][(m, i)], scores[b][(m, i)]
            ta, tb = raw[a][(m, i)]["turns"][-1], raw[b][(m, i)]["turns"][-1]
            same = [x["chunk_id"] for x in ta["retrieved"]] == [x["chunk_id"] for x in tb["retrieved"]]
            if sa["correct"] != sb["correct"] and same:
                n = int(short[a][4:])
                why = EXPLAINED.get((n, m, i))
                (explained if why else flips)[m] += 1
                items.append(f"- {short[a]} -> {short[b]}, {m} {i}: {'✓ -> ✗' if sa['correct'] else '✗ -> ✓'}"
                             + (f" (code change: {why})" if why else " (variance)"))
L += ["| Mode | Variance flips | Flips explained by a code change |", "| --- | --- | --- |"]
L += [f"| {m} | {flips[m]} | {explained[m]} |" for m in MODES]
L += ["", *items, ""]

L += ["## As first reported", "",
      "Correct answers under the scoring at the time of each run (before later scoring fixes):", "",
      "| Mode | " + " | ".join(short[r] for r, *_ in RUNS) + " |", "| --- | " + " | ".join("---" for _ in RUNS) + " |"]
for k, m in enumerate(MODES):
    L.append(f"| {m} | " + " | ".join(f"{rep[k]}/40" for *_, rep in RUNS) + " |")

all_cost = sum(ev.score_question(QS[r["id"]], r, CHUNKS)["cost"]
               for d in sorted(os.listdir("results/real/runs")) for r in map(json.loads, open(f"results/real/runs/{d}/raw.jsonl")))
L += ["", "## Cost", "", f"- Four full runs: ${sum(sum(s['cost'] for s in scores[r].values()) for r in raw):.3f}",
      f"- All real eval runs including smoke runs: ${all_cost:.3f} (Nova only; embeddings are cached)", ""]

L += ["## Where things stand", "",
      f"- Graph mode: {f(summary[RUNS[-1][0]]['graph']['correct'])} in the latest run, from "
      f"{f(summary[RUNS[0][0]]['graph']['correct'])} in run 1 (both under the current scoring). "
      "It is the only mode that asks the clarifying questions (8/8) and never asks needlessly.",
      "- filtered_full, given the right scope up front, reaches "
      f"{f(summary[RUNS[-1][0]]['filtered_full']['correct'])}: graph mode now matches or beats it while working the "
      "scope out itself.",
      "- Vector search cites retired protocol versions on "
      f"{f(summary[RUNS[-1][0]]['vector']['forbidden'])} questions; the status filter removes nearly all of that.",
      "- Graph mode costs about 3.5 times as much per answer as the other modes (under half a cent) and is about "
      "3 times slower.",
      "- Variance: vector r15 and r26 and graph r34 change result from run to run with the same evidence.",
      "- Remaining graph flags: r29 and r34 cite sections outside the gold list on correct answers.", ""]

out = ROOT / "docs/real_eval_runs.md"
out.write_text("\n".join(L))
print(out)
