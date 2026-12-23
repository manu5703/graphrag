"""Step 3 of the pipeline: chunks from parsed documents, written to data/<corpus>/chunks.jsonl.

Each chunk's text starts with its heading path ("SOP-1042 v3 Title > 5 Procedure >
5.2 ...") so a chunk read alone still says which document and version it is from.

CHUNK_STRATEGY (default per corpus):
  section  one chunk per numbered section; a section over CHUNK_MAX_TOKENS is an
           error, not a split (synthetic SOPs are written to fit)
  split    one chunk per numbered section when it fits CHUNK_TARGET_TOKENS; a longer
           section, and the unnumbered preamble (a protocol's synopsis), is packed
           into paragraph chunks, each repeating up to CHUNK_OVERLAP_TOKENS of whole
           paragraphs from the one before. A table is never split, unless it alone
           exceeds CHUNK_TABLE_MAX_TOKENS: then by rows, each piece with its header.
           Parts are "<doc_id>#5.2~1", "~2"...; their section metadata stays "5.2".

    python chunk.py
    python chunk.py --changed   # rebuild only documents whose content hash changed
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import schema
from config import get_settings
from parse import ParsedDoc, Section, load_all_parsed
from tag import load_registry

CHARS_PER_TOKEN = 4  # rough estimate; good enough for a size guard


class ChunkError(ValueError):
    pass


def estimate_tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)


def heading_path(doc: ParsedDoc, section: Section, by_number: dict[str, Section]) -> str:
    chain = [section]
    while chain[0].parent:
        chain.insert(0, by_number[chain[0].parent])
    parts = [f"{doc.doc_number} v{doc.version} {doc.title}"] + [f"{s.number} {s.title}" for s in chain]
    return " > ".join(parts)


def _check_entry(doc: ParsedDoc, entry: dict[str, Any]) -> None:
    if entry["flagged"] or not entry["tags"]:
        raise ChunkError(f"{doc.doc_id}: registry entry is flagged ({entry['error']}); fix tagging first")
    if entry["content_hash"] != doc.content_hash:
        raise ChunkError(f"{doc.doc_id}: registry is out of date; run python tag.py first")


def _chunk(doc: ParsedDoc, tags: dict[str, Any], chunk_id: str, section: str, path: str, body: str) -> dict[str, Any]:
    metadata = {
        "chunk_id": chunk_id,
        "doc_id": doc.doc_id,
        "doc_number": doc.doc_number,
        "version": doc.version,
        "status": doc.status,
        "sites": tags["sites"],
        "products": tags["product_generations"],
        "process_node": tags["process_node"],
        "equipment": tags["equipment"],
        "section": section,
        "heading_path": path,
    }
    schema.validate_chunk_metadata(metadata)
    return {"text": f"{path}\n\n{body}", "metadata": metadata, "content_hash": doc.content_hash}


def chunk_doc(doc: ParsedDoc, entry: dict[str, Any], max_tokens: int) -> list[dict[str, Any]]:
    """Section strategy: one chunk per section. `entry` is its registry record (tags come from there)."""
    _check_entry(doc, entry)
    by_number = {s.number: s for s in doc.sections}
    chunks = []
    for section in doc.sections:
        if not section.body:
            continue  # parent heading with no text of its own, e.g. "## 5 Procedure"
        path = heading_path(doc, section, by_number)
        chunk = _chunk(doc, entry["tags"], f"{doc.doc_id}#{section.number}", section.number, path, section.body)
        if estimate_tokens(chunk["text"]) > max_tokens:
            raise ChunkError(f"{doc.doc_id} section {section.number}: ~{estimate_tokens(chunk['text'])} tokens > {max_tokens}")
        chunks.append(chunk)
    return chunks


# ---------- split strategy ----------

PREAMBLE = "preamble"  # section value for text before the first numbered heading
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


@dataclass(frozen=True)
class SplitConfig:
    target: int = 400
    overlap: int = 60
    table_max: int = 1500


def is_table(paragraph: str) -> bool:
    return paragraph.lstrip().startswith("|")


def split_table(table: str, max_tokens: int) -> list[str]:
    """A table over max_tokens, by rows; each piece repeats the header and separator rows."""
    lines = table.strip().splitlines()
    header, rows = lines[:2], lines[2:]
    pieces: list[list[str]] = []
    for row in rows:
        if pieces and estimate_tokens("\n".join(header + pieces[-1] + [row])) <= max_tokens:
            pieces[-1].append(row)
        else:
            pieces.append([row])
    return ["\n".join(header + p) for p in pieces] or [table]


def split_long_text(paragraph: str, target: int) -> list[str]:
    """A paragraph over target, at sentence ends (then at words, for a run-on line)."""
    sentences = [s for s in SENTENCE_END.split(paragraph) if s]
    words = [w for s in sentences for w in ([s] if estimate_tokens(s) <= target else s.split(" "))]
    out: list[str] = []
    for w in words:
        if out and estimate_tokens(f"{out[-1]} {w}") <= target:
            out[-1] = f"{out[-1]} {w}"
        else:
            out.append(w)
    return out


def _units(body: str, cfg: SplitConfig) -> list[str]:
    units: list[str] = []
    for para in (p.strip() for p in body.split("\n\n")):
        if not para:
            continue
        if is_table(para):
            units += split_table(para, cfg.table_max) if estimate_tokens(para) > cfg.table_max else [para]
        elif estimate_tokens(para) > cfg.target:
            units += split_long_text(para, cfg.target)
        else:
            units.append(para)
    return units


def overlap_tail(paragraphs: list[str], budget: int) -> list[str]:
    """What the next chunk repeats: the last whole paragraphs within budget tokens or, when even
    the last one is longer, its last sentences within budget. Never part of a table."""
    tail: list[str] = []
    for prev in reversed(paragraphs):
        if is_table(prev) or estimate_tokens("\n\n".join([prev] + tail)) > budget:
            break
        tail.insert(0, prev)
    if tail or not paragraphs or is_table(paragraphs[-1]):
        return tail
    sentences = [s for s in SENTENCE_END.split(paragraphs[-1]) if s]
    kept: list[str] = []
    for s in reversed(sentences[1:]):  # never the whole paragraph: that didn't fit
        if estimate_tokens(" ".join([s] + kept)) > budget:
            break
        kept.insert(0, s)
    return [" ".join(kept)] if kept else []


def pack(body: str, cfg: SplitConfig) -> list[str]:
    """Paragraph chunks of about cfg.target tokens; each new chunk starts with overlap_tail()
    of the previous one, up to cfg.overlap tokens."""
    chunks: list[list[str]] = []
    current: list[str] = []
    for unit in _units(body, cfg):
        if current and estimate_tokens("\n\n".join(current + [unit])) > cfg.target:
            chunks.append(current)
            current = overlap_tail(current, cfg.overlap)
        current.append(unit)
    if current:
        chunks.append(current)
    return ["\n\n".join(c) for c in chunks]


def chunk_doc_split(doc: ParsedDoc, entry: dict[str, Any], cfg: SplitConfig) -> list[dict[str, Any]]:
    """Split strategy (see the module docstring)."""
    _check_entry(doc, entry)
    by_number = {s.number: s for s in doc.sections}
    root = f"{doc.doc_number} v{doc.version} {doc.title}"
    pieces = [(PREAMBLE, f"{root} > Synopsis and front matter", doc.preamble)]
    pieces += [(s.number, heading_path(doc, s, by_number), s.body) for s in doc.sections]
    chunks = []
    for section, path, body in pieces:
        if not body.strip():
            continue
        parts = pack(body, cfg)
        for i, part in enumerate(parts, 1):
            suffix = f"~{i}" if len(parts) > 1 else ""
            chunks.append(_chunk(doc, entry["tags"], f"{doc.doc_id}#{section}{suffix}", section, path, part))
    return chunks


def read_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(docs: list[ParsedDoc], registry: dict[str, Any], existing: list[dict[str, Any]], max_tokens: int, changed_only: bool,
        strategy: str = "section", split: SplitConfig = SplitConfig()) -> tuple[list[dict[str, Any]], int]:
    """Return (all chunks, number of documents rebuilt)."""
    kept_hash = {c["metadata"]["doc_id"]: c["content_hash"] for c in existing} if changed_only else {}
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for c in existing if changed_only else []:
        by_doc.setdefault(c["metadata"]["doc_id"], []).append(c)

    rebuilt = 0
    out: list[dict[str, Any]] = []
    for doc in sorted(docs, key=lambda d: d.doc_id):
        if doc.doc_id not in registry:
            raise ChunkError(f"{doc.doc_id}: not in registry; run python tag.py first")
        if kept_hash.get(doc.doc_id) == doc.content_hash:
            out.extend(by_doc[doc.doc_id])
            continue
        entry = registry[doc.doc_id]
        out.extend(chunk_doc_split(doc, entry, split) if strategy == "split" else chunk_doc(doc, entry, max_tokens))
        rebuilt += 1

    ids = [c["metadata"]["chunk_id"] for c in out]
    if len(ids) != len(set(ids)):
        raise ChunkError("duplicate chunk ids")
    return out, rebuilt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--changed", action="store_true", help="rebuild only documents whose content hash changed")
    args = parser.parse_args()
    s = get_settings()
    docs = load_all_parsed(s.parsed_dir)
    if not docs:
        sys.exit("no parsed documents: run python parse.py first")
    try:
        split = SplitConfig(s.chunk_target_tokens, s.chunk_overlap_tokens, s.chunk_table_max_tokens)
        chunks, rebuilt = run(docs, load_registry(s.registry_path), read_chunks(s.chunks_path), s.chunk_max_tokens,
                              args.changed, s.chunk_strategy, split)
    except (ChunkError, schema.SchemaError) as e:
        sys.exit(f"chunk error: {e}")
    s.chunks_path.write_text("".join(json.dumps(c) + "\n" for c in chunks))
    biggest = max(chunks, key=lambda c: len(c["text"]))
    sizes = sorted(estimate_tokens(c["text"]) for c in chunks)
    print(
        f"{len(chunks)} chunks from {len(docs)} documents ({rebuilt} rebuilt, strategy {s.chunk_strategy}) -> {s.chunks_path}\n"
        f"tokens: median ~{sizes[len(sizes) // 2]}, largest {biggest['metadata']['chunk_id']} ~{estimate_tokens(biggest['text'])}"
    )


if __name__ == "__main__":
    main()
