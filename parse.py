"""Step 1 of the pipeline: read docs/<corpus>/ into structured JSON (data/<corpus>/parsed/<stem>.json).

Synthetic corpus: markdown SOPs. Keeps front matter, numbered sections (tables stay
inside their section) and cross-references.
Real corpus (CORPUS=real): PDF protocols listed in SOURCES.md, through pdf_parse.py
(Docling, locally) plus one Nova call per cover page for doc number, version and date.

    python parse.py            # parse every document
    python parse.py --changed  # synthetic: skip documents whose content hash is unchanged
    CORPUS=real python parse.py --score  # cover-metadata accuracy against data/real/doc_labels.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

import schema
from config import get_settings

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)
HEADING = re.compile(r"^(#{2,3}) (\d+(?:\.\d+)*) (.+?)\s*$", re.M)
# "SOP-1042" optionally followed by ", section 5.3" (the target section).
REFERENCE = re.compile(r"\b(SOP-\d{4})\b(?:,? section (\d+(?:\.\d+)*))?")
SUPERSEDES = re.compile(r"^(SOP-\d{4}) v(\S+)$")
REQUIRED = ("doc_number", "title", "version", "status", "effective_date")


class ParseError(ValueError):
    pass


@dataclass
class Section:
    number: str
    title: str
    level: int  # 2 for "## 5", 3 for "### 5.2"
    parent: str | None
    body: str
    has_table: bool


@dataclass
class Reference:
    ref_number: str
    ref_section: str | None
    from_section: str | None


@dataclass
class ParsedDoc:
    doc_id: str
    doc_number: str
    title: str
    version: str
    status: str
    effective_date: str | None
    supersedes: str | None  # doc_id of the older version, e.g. "SOP-1042@2"
    source_path: str
    content_hash: str
    preamble: str
    sections: list[Section] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)


def read_front_matter(text: str, name: str) -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER.match(text)
    if not match:
        raise ParseError(f"{name}: no front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ParseError(f"{name}: front matter missing {missing}")
    # YAML turns dates into date objects and bare numbers into floats; keep strings.
    date = meta["effective_date"]
    meta["effective_date"] = date.isoformat() if isinstance(date, dt.date) else date
    meta["version"] = str(meta["version"])
    return meta, text[match.end():]


def split_sections(body: str) -> tuple[str, list[Section]]:
    matches = list(HEADING.finditer(body))
    preamble = body[: matches[0].start()].strip() if matches else body.strip()
    sections: list[Section] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        text = body[m.end():end].strip()
        number = m.group(2)
        parent = number.rsplit(".", 1)[0] if "." in number else None
        has_table = any(line.lstrip().startswith("|") for line in text.splitlines())
        sections.append(Section(number, m.group(3), len(m.group(1)), parent, text, has_table))
    numbers = [s.number for s in sections]
    if len(numbers) != len(set(numbers)):
        raise ParseError(f"duplicate section numbers {numbers}")
    return preamble, sections


def find_references(doc_number: str, preamble: str, sections: list[Section]) -> list[Reference]:
    found: list[Reference] = []
    seen: set[tuple[str, str | None, str | None]] = set()
    places = [(None, preamble)] + [(s.number, f"{s.title}\n{s.body}") for s in sections]
    for from_section, text in places:
        for m in REFERENCE.finditer(text):
            key = (m.group(1), m.group(2), from_section)
            if m.group(1) != doc_number and key not in seen:
                seen.add(key)
                found.append(Reference(*key))
    return found


def parse_file(path: Path) -> ParsedDoc:
    raw = path.read_bytes()
    meta, body = read_front_matter(raw.decode("utf-8"), path.name)
    expected_stem = f"{meta['doc_number']}_v{meta['version']}"
    if path.stem != expected_stem:
        raise ParseError(f"{path.name}: file name should be {expected_stem}.md")

    doc_id = schema.doc_id(meta["doc_number"], meta["version"])
    try:
        schema.validate_node("Document", {"doc_id": doc_id, **{k: meta[k] for k in REQUIRED}})
    except schema.SchemaError as e:
        raise ParseError(f"{path.name}: {e}") from None

    supersedes = None
    if meta.get("supersedes"):
        m = SUPERSEDES.match(str(meta["supersedes"]))
        if not m:
            raise ParseError(f"{path.name}: supersedes must look like 'SOP-1042 v2'")
        supersedes = schema.doc_id(m.group(1), m.group(2))

    preamble, sections = split_sections(body)
    if not sections:
        raise ParseError(f"{path.name}: no numbered sections")
    return ParsedDoc(
        doc_id=doc_id,
        doc_number=meta["doc_number"],
        title=meta["title"],
        version=meta["version"],
        status=meta["status"],
        effective_date=meta["effective_date"],
        supersedes=supersedes,
        source_path=str(path),
        content_hash=hashlib.sha256(raw).hexdigest(),
        preamble=preamble,
        sections=sections,
        references=find_references(meta["doc_number"], preamble, sections),
    )


def load_parsed(path: Path) -> ParsedDoc:
    data = json.loads(path.read_text())
    data["sections"] = [Section(**s) for s in data["sections"]]
    data["references"] = [Reference(**r) for r in data["references"]]
    return ParsedDoc(**data)


def load_all_parsed(parsed_dir: Path) -> list[ParsedDoc]:
    return [load_parsed(p) for p in sorted(parsed_dir.glob("*.json"))]


def run(docs_dir: Path, out_dir: Path, changed_only: bool) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    written = skipped = 0
    for path in sorted(docs_dir.glob("*.md")):
        doc = parse_file(path)
        if doc.doc_id in seen:
            raise ParseError(f"{path.name}: doc_id {doc.doc_id} also in {seen[doc.doc_id]}")
        seen[doc.doc_id] = path.name
        out = out_dir / f"{path.stem}.json"
        if changed_only and out.exists() and json.loads(out.read_text())["content_hash"] == doc.content_hash:
            skipped += 1
            continue
        out.write_text(json.dumps(asdict(doc), indent=2) + "\n")
        written += 1
    stale = {p.stem for p in out_dir.glob("*.json")} - {Path(n).stem for n in seen.values()}
    if stale:
        print(f"warning: parsed files with no source document: {sorted(stale)}", file=sys.stderr)
    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--changed", action="store_true", help="skip documents whose content hash is unchanged")
    parser.add_argument("--score", action="store_true", help="real corpus: score cover metadata against doc_labels.json")
    args = parser.parse_args()
    s = get_settings()
    if s.corpus == "real":
        main_real(s, args.score)
        return
    try:
        written, skipped = run(s.docs_dir, s.parsed_dir, args.changed)
    except ParseError as e:
        sys.exit(f"parse error: {e}")
    print(f"parsed {written} documents, skipped {skipped} unchanged -> {s.parsed_dir}")


def main_real(s: Any, score: bool) -> None:
    import pdf_parse

    if score:
        cache = json.loads(s.cover_meta_path.read_text()) if s.cover_meta_path.exists() else {}
        acc, misses = pdf_parse.score_covers(cache, json.loads(s.doc_labels_path.read_text())["documents"])
        print("| field | accuracy |\n| --- | --- |")
        for field_name, a in acc.items():
            print(f"| {field_name} | {a:.0%} |")
        if misses:
            print("\nmisses:\n  " + "\n  ".join(misses))
        return
    # Re-parsing is cheap (Docling and Nova results are cached), so every run parses everything.
    try:
        docs = pdf_parse.run_corpus(s)
    except ParseError as e:
        sys.exit(f"parse error: {e}")
    print(f"parsed {len(docs)} documents -> {s.parsed_dir} (reports in {s.parse_report_dir})")


if __name__ == "__main__":
    main()
