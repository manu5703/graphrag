"""Step 3 of the pipeline: one chunk per numbered SOP section, written to data/chunks.jsonl.

Each chunk's text starts with its heading path ("SOP-1042 v3 Title > 5 Procedure >
5.2 ...") so a section read alone still says which document and version it is
from. Tables are never split. A section over CHUNK_MAX_TOKENS is an error, not a
split: splitting would need parent-child fields that schema.py doesn't have yet.

    python chunk.py
    python chunk.py --changed   # rebuild only documents whose content hash changed
"""

from __future__ import annotations

import argparse
import json
import sys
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


def chunk_doc(doc: ParsedDoc, entry: dict[str, Any], max_tokens: int) -> list[dict[str, Any]]:
    """Chunks for one document. `entry` is its registry record (tags come from there)."""
    if entry["flagged"] or not entry["tags"]:
        raise ChunkError(f"{doc.doc_id}: registry entry is flagged ({entry['error']}); fix tagging first")
    if entry["content_hash"] != doc.content_hash:
        raise ChunkError(f"{doc.doc_id}: registry is out of date; run python tag.py first")

    tags = entry["tags"]
    by_number = {s.number: s for s in doc.sections}
    chunks = []
    for section in doc.sections:
        if not section.body:
            continue  # parent heading with no text of its own, e.g. "## 5 Procedure"
        path = heading_path(doc, section, by_number)
        text = f"{path}\n\n{section.body}"
        if estimate_tokens(text) > max_tokens:
            raise ChunkError(f"{doc.doc_id} section {section.number}: ~{estimate_tokens(text)} tokens > {max_tokens}")
        metadata = {
            "chunk_id": f"{doc.doc_id}#{section.number}",
            "doc_id": doc.doc_id,
            "doc_number": doc.doc_number,
            "version": doc.version,
            "status": doc.status,
            "sites": tags["sites"],
            "products": tags["product_generations"],
            "process_node": tags["process_node"],
            "equipment": tags["equipment"],
            "section": section.number,
            "heading_path": path,
        }
        schema.validate_chunk_metadata(metadata)
        chunks.append({"text": text, "metadata": metadata, "content_hash": doc.content_hash})
    return chunks


def read_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(docs: list[ParsedDoc], registry: dict[str, Any], existing: list[dict[str, Any]], max_tokens: int, changed_only: bool) -> tuple[list[dict[str, Any]], int]:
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
        out.extend(chunk_doc(doc, registry[doc.doc_id], max_tokens))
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
        chunks, rebuilt = run(docs, load_registry(s.registry_path), read_chunks(s.chunks_path), s.chunk_max_tokens, args.changed)
    except (ChunkError, schema.SchemaError) as e:
        sys.exit(f"chunk error: {e}")
    s.chunks_path.write_text("".join(json.dumps(c) + "\n" for c in chunks))
    biggest = max(chunks, key=lambda c: len(c["text"]))
    print(
        f"{len(chunks)} chunks from {len(docs)} documents ({rebuilt} rebuilt) -> {s.chunks_path}\n"
        f"largest: {biggest['metadata']['chunk_id']} ~{estimate_tokens(biggest['text'])} tokens"
    )


if __name__ == "__main__":
    main()
