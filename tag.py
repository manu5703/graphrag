"""Step 2 of the pipeline: place each parsed document in the taxonomy and write the registry.

Taggers (all return values from data/<corpus>/taxonomy.json only):
  llm   Bedrock model (Nova 2 Lite by default) with a JSON-schema output (the production path)
  rule  keyword matching on title and Scope (offline baseline)
  gold  copies data/<corpus>/doc_labels.json (development only, to keep retrieval
        experiments free of tagging errors)

data/<corpus>/registry.json stands in for the DynamoDB registry until step 5.
For the real corpus the same fields mean: process_node = indication,
product_generations = investigational product; sites and equipment stay empty.

    python tag.py --tagger rule
    python tag.py --tagger gold
    python tag.py --score          # compare the registry with data/doc_labels.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Protocol

import schema
from config import Settings, get_settings
from llm import LLMError, make_bedrock_client, structured_call
from parse import ParsedDoc, load_all_parsed

TAG_FIELDS = ("sites", "product_generations", "process_node", "equipment")
SET_FIELDS = ("sites", "product_generations", "equipment")


class TaggingError(ValueError):
    pass


class Tagger(Protocol):
    name: str

    def tag(self, doc: ParsedDoc) -> dict[str, Any]: ...


def section_text(doc: ParsedDoc, number: str) -> str:
    return next((s.body for s in doc.sections if s.number == number), "")


def check_tags(tags: dict[str, Any], taxonomy: dict[str, Any]) -> dict[str, Any]:
    """Reject anything outside the taxonomy, even if the model's schema should prevent it."""
    if set(tags) != set(TAG_FIELDS):
        raise TaggingError(f"tag fields must be {TAG_FIELDS}, got {sorted(tags)}")
    # Allowed values in taxonomy order, so registry output stays stable between runs.
    allowed = {
        "sites": list(taxonomy["sites"]),
        "product_generations": list(taxonomy["product_generations"]),
        "equipment": [e["id"] for e in taxonomy["equipment"]],
    }
    for name in SET_FIELDS:
        values = tags[name]
        if not isinstance(values, list) or not set(values) <= set(allowed[name]):
            raise TaggingError(f"{name}: values outside the taxonomy: {values}")
        if name != "equipment" and not values and allowed[name]:  # an unused field (no values) stays empty
            raise TaggingError(f"{name}: at least one value required")
    if tags["process_node"] not in schema.leaf_process_ids(taxonomy):
        raise TaggingError(f"process_node {tags['process_node']!r} is not a leaf step")
    ordered = {name: [v for v in allowed[name] if v in tags[name]] for name in SET_FIELDS}
    return {**ordered, "process_node": tags["process_node"]}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class RuleTagger:
    """Keyword baseline. Deliberately naive: it cannot tell "applies to" from "out of scope"."""

    name = "rule"

    def __init__(self, taxonomy: dict[str, Any]) -> None:
        self.taxonomy = taxonomy
        # leaf id -> (leaf words, ancestor words) for scoring process nodes.
        self.leaves: list[tuple[str, set[str], set[str]]] = []

        def walk(nodes: list[dict[str, Any]], ancestors: set[str]) -> None:
            for node in nodes:
                if node.get("children"):
                    walk(node["children"], ancestors | _words(node["name"]))
                else:
                    self.leaves.append((node["id"], _words(node["name"]), ancestors))

        walk(taxonomy["process_tree"], set())

    def tag(self, doc: ParsedDoc) -> dict[str, Any]:
        scope = f"{doc.title}\n{section_text(doc, '2')}"
        title_words = _words(doc.title)
        # Leaf-name words count double so "sampling plan for granulation" lands on sampling.
        scores = [(2 * len(lw & title_words) + len(aw & title_words), leaf) for leaf, lw, aw in self.leaves]
        best_score, best_leaf = max(scores, key=lambda x: x[0])  # max keeps the first on ties
        if best_score == 0:
            raise TaggingError(f"{doc.doc_id}: no process node matches the title")
        return {
            "sites": [s for s in self.taxonomy["sites"] if s in scope],
            "product_generations": [g for g in self.taxonomy["product_generations"] if g in scope],
            "process_node": best_leaf,
            "equipment": [e["id"] for e in self.taxonomy["equipment"] if e["id"] in scope],
        }


def find_label(labels: dict[str, Any], doc_number: str, version: str) -> dict[str, Any] | None:
    """Synthetic labels are keyed "SOP-1042_v3"; real ones by PDF file name, with a doc_id field."""
    key = f"{doc_number}_v{version}"
    if key in labels:
        return labels[key]
    doc_id = schema.doc_id(doc_number, version)
    return next((lab for lab in labels.values() if lab.get("doc_id") == doc_id), None)


class GoldTagger:
    name = "gold"

    def __init__(self, labels: dict[str, Any]) -> None:
        self.labels = labels

    def tag(self, doc: ParsedDoc) -> dict[str, Any]:
        label = find_label(self.labels, doc.doc_number, doc.version)
        if label is None:
            raise TaggingError(f"{doc.doc_id}: not in doc_labels.json")
        return {k: label[k] for k in TAG_FIELDS}


SYSTEM_PROMPT = """You place manufacturing SOPs in a fixed taxonomy. Use only the allowed values.
A site or product generation applies only when the SOP's scope covers it. One that the text names as out of scope, or as covered by a different SOP, does not apply.
List equipment only when the procedure itself operates it. Choose the single lowest process step the SOP belongs to."""

REAL_SYSTEM_PROMPT = """You place clinical trial protocols in a fixed taxonomy. Use only the allowed values.
process_node is the indication the trial studies. product_generations lists the investigational product the
trial tests; comparators, placebo, background therapy and rescue medication are not listed.
The taxonomy has no sites and no equipment: return empty lists for those."""
REAL_EXCERPT_CHARS = 6000  # title, synopsis and introduction are enough to place a protocol


class LLMTagger:
    name = "llm"

    def __init__(self, client: Any, settings: Settings, taxonomy: dict[str, Any]) -> None:
        self.client = client
        self.settings = settings
        self.taxonomy = taxonomy
        self.output_schema = schema.tag_output_schema(taxonomy)

    def _taxonomy_text(self) -> str:
        lines = ["Process steps (id: Area > Process > Step):"]

        def walk(nodes: list[dict[str, Any]], path: list[str]) -> None:
            for node in nodes:
                here = path + [node["name"]]
                if node.get("children"):
                    walk(node["children"], here)
                else:
                    lines.append(f"- {node['id']}: {' > '.join(here)}")

        walk(self.taxonomy["process_tree"], [])
        lines.append("Sites: " + (", ".join(self.taxonomy["sites"]) or "(none)"))
        lines.append("Product generations: " + ", ".join(self.taxonomy["product_generations"]))
        lines.append("Equipment: " + (", ".join(f"{e['id']} ({e['name']})" for e in self.taxonomy["equipment"]) or "(none)"))
        return "\n".join(lines)

    @property
    def system_prompt(self) -> str:
        return REAL_SYSTEM_PROMPT if self.settings.corpus == "real" else SYSTEM_PROMPT

    def prompt(self, doc: ParsedDoc) -> str:
        if self.settings.corpus == "real":
            # Protocols have no Purpose/Scope sections; the synopsis (often the preamble) says what is studied.
            body = "\n\n".join([doc.preamble] + [f"{s.number} {s.title}\n{s.body}" for s in doc.sections[:6]])
            return (f"{self._taxonomy_text()}\n\nProtocol: {doc.doc_number} version {doc.version}: {doc.title}\n\n"
                    f"{body[:REAL_EXCERPT_CHARS]}")
        return (
            f"{self._taxonomy_text()}\n\n"
            f"SOP: {doc.doc_number} v{doc.version}: {doc.title}\n\n"
            f"1 Purpose\n{section_text(doc, '1')}\n\n2 Scope\n{section_text(doc, '2')}"
        )

    def tag(self, doc: ParsedDoc) -> dict[str, Any]:
        last_error: Exception | None = None
        for _attempt in range(2):  # one retry on a bad or invalid reply
            try:
                tags = structured_call(
                    self.client,
                    model=self.settings.llm_model_id,
                    system=self.system_prompt,
                    user=self.prompt(doc),
                    schema=self.output_schema,
                    max_tokens=self.settings.llm_max_tokens,
                    purpose=f"tag:{doc.doc_id}",
                    log_path=self.settings.llm_log_path,
                )
                return check_tags(tags, self.taxonomy)
            except LLMError as e:
                last_error = e
                if not e.retryable:  # e.g. access denied: a retry would fail the same way
                    break
            except TaggingError as e:
                last_error = e
        raise TaggingError(f"{doc.doc_id}: {last_error}")


def registry_entry(doc: ParsedDoc, tags: dict[str, Any] | None, tagger: str, error: str | None) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "doc_number": doc.doc_number,
        "title": doc.title,
        "version": doc.version,
        "status": doc.status,
        "effective_date": doc.effective_date,
        "supersedes": doc.supersedes,
        "content_hash": doc.content_hash,
        "references": sorted({r.ref_number for r in doc.references}),
        "tags": tags,
        "tagger": tagger,
        "flagged": error is not None,
        "error": error,
    }


def load_registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def run(docs: list[ParsedDoc], tagger: Tagger, taxonomy: dict[str, Any], registry: dict[str, Any], changed_only: bool) -> dict[str, int]:
    counts = {"tagged": 0, "skipped": 0, "flagged": 0}
    for doc in docs:
        old = registry.get(doc.doc_id)
        if changed_only and old and old["content_hash"] == doc.content_hash and old["tagger"] == tagger.name and not old["flagged"]:
            counts["skipped"] += 1
            continue
        try:
            tags, error = check_tags(tagger.tag(doc), taxonomy), None
        except TaggingError as e:
            tags, error = None, str(e)
            counts["flagged"] += 1
        registry[doc.doc_id] = registry_entry(doc, tags, tagger.name, error)
        counts["tagged"] += 1
    for stale in set(registry) - {d.doc_id for d in docs}:
        del registry[stale]
    return counts


def score(registry: dict[str, Any], labels: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Per-field exact-match accuracy against the gold labels, plus a list of misses."""
    hits = {f: 0 for f in TAG_FIELDS}
    perfect = 0
    misses: list[str] = []
    entries = sorted(registry.values(), key=lambda e: e["doc_id"])
    for e in entries:
        gold = find_label(labels, e["doc_number"], e["version"])
        if gold is None:
            misses.append(f"{e['doc_id']:<14} no gold label")
            continue
        tags = e["tags"] or {}
        doc_ok = True
        for f in TAG_FIELDS:
            got, want = tags.get(f), gold[f]
            same = set(got or []) == set(want) if f in SET_FIELDS else got == want
            hits[f] += same
            doc_ok &= same
            if not same:
                misses.append(f"{e['doc_id']:<14} {f:<20} got {got} want {want}")
        perfect += doc_ok
    n = len(entries) or 1
    acc = {f: hits[f] / n for f in TAG_FIELDS}
    acc["all_fields"] = perfect / n
    return acc, misses


def make_tagger(name: str, settings: Settings, taxonomy: dict[str, Any]) -> Tagger:
    if name == "rule":
        return RuleTagger(taxonomy)
    if name == "gold":
        return GoldTagger(json.loads(settings.doc_labels_path.read_text())["documents"])
    return LLMTagger(make_bedrock_client(settings), settings, taxonomy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tagger", choices=("llm", "rule", "gold"), default="llm")
    parser.add_argument("--changed", action="store_true", help="re-tag only documents whose content hash changed")
    parser.add_argument("--score", action="store_true", help="score the current registry against doc_labels.json")
    args = parser.parse_args()
    s = get_settings()
    registry = load_registry(s.registry_path)

    if args.score:
        labels = json.loads(s.doc_labels_path.read_text())["documents"]
        acc, misses = score(registry, labels)
        taggers = sorted({e["tagger"] for e in registry.values()})
        print(f"tagger: {', '.join(taggers)}   documents: {len(registry)}")
        print("| field | accuracy |\n| --- | --- |")
        for f, a in acc.items():
            print(f"| {f} | {a:.0%} |")
        if misses:
            print("\nmisses:\n  " + "\n  ".join(misses))
        return

    taxonomy = json.loads(s.taxonomy_path.read_text())
    docs = load_all_parsed(s.parsed_dir)
    if not docs:
        sys.exit("no parsed documents: run python parse.py first")
    counts = run(docs, make_tagger(args.tagger, s, taxonomy), taxonomy, registry, args.changed)
    s.registry_path.write_text(json.dumps(dict(sorted(registry.items())), indent=2) + "\n")
    print(f"{args.tagger}: tagged {counts['tagged']}, skipped {counts['skipped']}, flagged {counts['flagged']} -> {s.registry_path}")


if __name__ == "__main__":
    main()
