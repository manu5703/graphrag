"""PDF protocols -> ParsedDoc, for the real corpus. Used by parse.py when CORPUS=real.

Docling (local, no AWS) turns each PDF into layout items. Everything after that is
plain Python on a small Block list, so it is testable without Docling or PDFs:

1. drop page furniture: Docling's page headers and footers, plus short lines that
   repeat on many pages ("Confidential", "Protocol X Amendment 3", "Page 4 of 80")
2. drop whole pages: cover (kept only for metadata), table of contents, signature
   and investigator-agreement pages, revision history and summary of changes
3. join tables that continue across a page break, dropping a repeated header row
4. split into sections at numbered headings ("5.2 Dosing"); text before the first
   numbered heading becomes unnumbered sections (synopsis, abbreviations)
5. remove e-mail addresses and phone numbers

Docling output is cached per PDF hash in data/real/docling/, because conversion
takes seconds per page and the rest of the pipeline is re-run far more often.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---------- Docling (the only part that imports it) ----------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert_cached(pdf: Path, cache_dir: Path) -> dict[str, Any]:
    """Docling's document as a dict, from cache when the PDF bytes are unchanged."""
    cache = cache_dir / f"{pdf.stem}.{file_sha256(pdf)[:12]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # Every protocol here has a text layer, so Docling's OCR stays off (slow, and worse than
    # the embedded text). Table structure on, in the accurate mode: tables carry dosing,
    # visit windows and schedules of assessments.
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    doc = converter.convert(pdf).document
    cache_dir.mkdir(parents=True, exist_ok=True)
    for old in cache_dir.glob(f"{pdf.stem}.*.json"):
        old.unlink()  # an older version of the same file
    data = doc.export_to_dict()
    cache.write_text(json.dumps(data))
    return data


# ---------- Docling dict -> Blocks ----------


@dataclass
class Block:
    page: int
    kind: str  # heading, text, list_item, caption, footnote, table, toc, picture, furniture
    text: str  # plain text; for tables, the markdown table
    top: float = 0.0  # 0 = top of page, 1 = bottom (from the bbox)
    rows: list[list[str]] = field(default_factory=list)  # tables only: cell text, header row first


KIND = {
    "section_header": "heading", "title": "heading", "text": "text", "paragraph": "text", "list_item": "list_item",
    "caption": "caption", "footnote": "footnote", "page_header": "furniture", "page_footer": "furniture",
    "code": "text", "formula": "text", "reference": "text", "checkbox_selected": "text", "checkbox_unselected": "text",
}


def _resolve(doc: dict[str, Any], ref: str) -> dict[str, Any]:
    _, collection, index = ref.split("/")  # "#/texts/12"
    return doc[collection][int(index)]


def _walk(doc: dict[str, Any], node: dict[str, Any]):
    """Leaf items in reading order (groups such as lists are flattened)."""
    for child in node.get("children", []):
        item = _resolve(doc, child["$ref"])
        if item["self_ref"].startswith("#/groups/"):
            yield from _walk(doc, item)
        else:
            yield item
            if item["self_ref"].startswith("#/tables/") or item["self_ref"].startswith("#/pictures/"):
                continue  # their children are captions, already emitted in order
            yield from _walk(doc, item)


def _top(item: dict[str, Any], doc: dict[str, Any]) -> tuple[int, float]:
    prov = item["prov"][0]
    height = doc["pages"][str(prov["page_no"])]["size"]["height"]
    box = prov["bbox"]
    top = height - box["t"] if box.get("coord_origin") == "BOTTOMLEFT" else box["t"]
    return prov["page_no"], round(top / height, 3)


def table_rows(item: dict[str, Any]) -> list[list[str]]:
    grid = item["data"].get("grid") or []
    return [[" ".join(cell["text"].split()) for cell in row] for row in grid]


def rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    clean = [[c.replace("|", "/") for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(clean[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in clean[1:]]
    return "\n".join(lines)


def blocks_from_docling(doc: dict[str, Any]) -> list[Block]:
    blocks: list[Block] = []
    for item in _walk(doc, doc["body"]):
        if not item.get("prov"):
            continue
        page, top = _top(item, doc)
        label = item["label"]
        if item["self_ref"].startswith("#/tables/"):
            rows = table_rows(item)
            kind = "toc" if label == "document_index" else "table"
            blocks.append(Block(page, kind, rows_to_markdown(rows), top, rows))
        elif item["self_ref"].startswith("#/pictures/"):
            blocks.append(Block(page, "picture", "", top))
        else:
            text = " ".join(item.get("text", "").split())
            marker = (item.get("marker") or "").strip()
            if text and label == "list_item" and item.get("enumerated") and marker:
                text = f"{marker} {text}"  # keep "[3]" / "3." / "b)": questions cite criteria by number
            if text:
                kind = "furniture" if item.get("content_layer") == "furniture" else KIND.get(label, "text")
                blocks.append(Block(page, kind, text, top))
    return blocks


# ---------- 1. page furniture ----------

BAND_TOP, BAND_BOTTOM = 0.22, 0.80  # running headers and footers live above / below these
PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?$", re.I)
MAX_FURNITURE_CHARS = 120


def furniture_key(text: str) -> str:
    """Page-independent form of a line: "Protocol X(d) Page 7" and "... Page 8" match."""
    key = re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()
    return re.sub(r"\s*\bpage #( of #)?$", "", key)  # "X Page 7" and a bare "X" are the same line


def _in_band(b: Block) -> bool:
    return b.top < BAND_TOP or b.top > BAND_BOTTOM


def strip_furniture(blocks: list[Block], min_share: float = 0.1) -> tuple[list[Block], list[Block]]:
    """(content, furniture). Furniture: Docling's page headers/footers, page numbers in the
    header/footer band, and short band lines repeated on at least min_share of the pages."""
    pages = {b.page for b in blocks}
    seen: dict[str, set[int]] = {}
    for b in blocks:
        if b.kind in ("text", "heading", "furniture") and len(b.text) <= MAX_FURNITURE_CHARS and _in_band(b):
            seen.setdefault(furniture_key(b.text), set()).add(b.page)
    threshold = max(3, min_share * len(pages))
    repeated = {k for k, p in seen.items() if len(p) >= threshold}
    content, furniture = [], []
    for b in blocks:
        is_furniture = b.kind == "furniture" or (
            b.kind in ("text", "heading") and _in_band(b) and len(b.text) <= MAX_FURNITURE_CHARS
            and (PAGE_NUMBER.match(b.text) or furniture_key(b.text) in repeated))
        (furniture if is_furniture else content).append(b)
    return content, furniture


# ---------- 2. whole pages ----------

NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?\s+([A-Za-z(\[].*)$")
# "Appendix 3. Title", "APPENDIX 2SCALES" (no space after the number), "Appendix B Title".
APPENDIX = re.compile(r"^(?i:appendix)\s+(\d{1,2}(?!\d)|[A-Z](?![A-Za-z]))[.:]?\s*(.*)$")
DOTTED = re.compile(r"(\.{4,}|…{2,}|(\s\.){4,})\s*\d*\s*$", re.M)
TOC_TITLE = re.compile(r"^(table of contents|contents|list of (tables|figures|appendices|in-text tables|in-text figures))\b", re.I)
SIGNATURE_TITLE = re.compile(
    r"^(appendix\s+\w+[.:]?\s*)?(protocol\s+\S+\s+)?((investigator('s)?|sponsor('s)?|protocol)\s+)?"
    r"(signature (page|sheet)s?|agreement( form)?|statement|declaration|approval( page)?|signatures?)$"
    r"|^declaration of (the )?(sponsor|investigator)$|^investigator (agreement|statement)( form)?$", re.I)
CONTACT_TITLE = re.compile(
    r"^(emergency contact( information)?|contact information|names and addresses|product quality complaints?|"
    r"sponsor contacts?|key (study )?(personnel|contacts)|study contacts?|list of investigators)\b", re.I)
CONTENT_TITLE = re.compile(r"^((protocol|study|clinical study) )?synopsis\b|^schedule of (events|assessments|activities)\b", re.I)
E_SIGNATURE = re.compile(r"^approver:\s", re.I)  # Lilly's electronic-signature manifest
DEGREE = re.compile(r"\b(MD|PhD|PharmD|MBBS|DPhil|MSc|RN)\b")
AMENDMENT_SUMMARY = re.compile(
    r"(protocol amendment\b.*\bsummary|summary of (protocol )?(changes|amendments?)|amendment summary|"
    r"revision history|document (revision )?history|version history|change history|list of changes|"
    r"rationale for (the |this )?amendment)", re.I)


def is_numbered_heading(b: Block) -> bool:
    return b.kind == "heading" and bool(NUMBERED.match(b.text)) and len(b.text) <= 150


def _toc_like(blocks: list[Block]) -> bool:
    chars = sum(len(b.text) for b in blocks) or 1
    toc_chars = sum(len(b.text) for b in blocks
                    if b.kind == "toc" or DOTTED.search(b.text) or TOC_TITLE.match(b.text))
    return toc_chars / chars >= 0.5


def _titled(blocks: list[Block], pattern: re.Pattern[str]) -> bool:
    """One of the first blocks on the page is a title matching pattern (not a numbered body section)."""
    return any(pattern.match(b.text.strip(" :")) and not NUMBERED.match(b.text) for b in blocks[:4])


def page_kind(blocks: list[Block]) -> str | None:
    """Why a page is dropped, or None to keep it. Signature, contact and personnel pages
    name real people, which this repo never stores."""
    if any(E_SIGNATURE.match(b.text) for b in blocks):
        return "signature"
    if _titled(blocks, SIGNATURE_TITLE):
        return "signature"
    if _titled(blocks, CONTACT_TITLE):
        return "contact"
    if sum(bool(DEGREE.search(b.text)) for b in blocks) >= 2:
        return "personnel"
    return None


def classify_pages(blocks: list[Block]) -> dict[int, str]:
    """page -> reason for every dropped page. Front matter is everything before the table
    of contents (or the first numbered heading); it feeds cover metadata only."""
    by_page: dict[int, list[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.page, []).append(b)
    pages = sorted(by_page)
    first_numbered = next((b.page for b in blocks if is_numbered_heading(b)), pages[-1] + 1)
    toc_pages = [p for p in pages if p <= first_numbered and _toc_like(by_page[p])]
    front_end = min(toc_pages[0] if toc_pages else first_numbered, first_numbered)
    # Some sponsors (Aurinia) put the synopsis and schedule of events before the contents:
    # the cover ends there, and those pages are content.
    content_start = next((b.page for b in blocks if b.page < front_end and b.kind == "heading"
                          and CONTENT_TITLE.match(b.text)), front_end)

    dropped: dict[int, str] = {}
    for p in pages:
        kind = page_kind(by_page[p])
        if p < content_start:
            dropped[p] = kind or "cover"
        elif kind:
            dropped[p] = kind
    # The contents run over consecutive pages from the first one.
    p = front_end
    while p in by_page and p not in dropped and _toc_like(by_page[p]):
        dropped[p] = "toc"
        p += 1
    return dropped


def drop_amendment_summaries(blocks: list[Block]) -> tuple[list[Block], set[int]]:
    """Remove revision-history / summary-of-changes regions; return kept blocks and touched pages.

    A summary inside an appendix runs to the next appendix that is not a summary (or the
    end); one in the body runs to the next top-level numbered heading.
    """
    kept: list[Block] = []
    touched: set[int] = set()
    dropping, in_appendix = False, False
    for b in blocks:
        starts = (b.kind in ("heading", "text", "caption") and len(b.text) <= 400
                  and AMENDMENT_SUMMARY.search(b.text) and not NUMBERED.match(b.text)
                  and (b.kind == "heading" or APPENDIX.match(b.text) or b.top < BAND_TOP + 0.1))
        if starts:
            dropping, in_appendix = True, bool(APPENDIX.match(b.text))
        elif dropping:
            appendix = APPENDIX.match(b.text) if b.kind == "heading" else None
            top_level = is_numbered_heading(b) and "." not in NUMBERED.match(b.text).group(1)
            if (in_appendix and appendix) or (not in_appendix and (top_level or appendix)):
                dropping = False
        if dropping:
            touched.add(b.page)
        else:
            kept.append(b)
    return kept, touched


# ---------- 3. tables across pages ----------


def join_tables(blocks: list[Block]) -> tuple[list[Block], int]:
    """Join a table with its continuation on the next page: the next content block after it is
    a table at the top of the following page with the same number of columns. A repeated
    header row is dropped. Returns (blocks, joins)."""
    out: list[Block] = []
    joins = 0
    for b in blocks:
        prev = out[-1] if out else None
        if (prev and prev.kind == "table" and b.kind == "table" and b.page == prev.page + 1
                and b.top < BAND_TOP + 0.15 and prev.rows and b.rows and len(prev.rows[0]) == len(b.rows[0])):
            rows = b.rows[1:] if b.rows[0] == prev.rows[0] else b.rows
            merged = prev.rows + rows
            out[-1] = Block(prev.page, "table", rows_to_markdown(merged), prev.top, merged)
            joins += 1
        else:
            out.append(b)
    return out, joins


# ---------- 4. sections ----------


@dataclass
class RawSection:
    number: str
    title: str
    parent: str | None
    parts: list[str] = field(default_factory=list)
    has_table: bool = False


def _number_key(number: str) -> tuple[int, ...]:
    return tuple(int(p) for p in number.split("."))


def _render(b: Block) -> str:
    if b.kind == "list_item":
        return f"- {b.text}"
    if b.kind == "heading":
        return f"**{b.text}**"  # an unnumbered sub-heading, e.g. "Inclusion Criteria" in a synopsis
    return b.text


def _nearest_parent(number: str, known: dict[str, RawSection]) -> str | None:
    while "." in number:
        number = number.rsplit(".", 1)[0]
        if number in known:
            return number
    return None


def _restart_appendix(prefix: str, sections: dict[str, RawSection]) -> None:
    """An appendix whose numbering starts again at 1 holds a second document (a package
    insert after its own contents list). Fold the subsections so far back into the
    appendix's text, so nothing is lost, and let numbering start over."""
    appendix = sections[prefix[:-1]]
    for number in [n for n in sections if n.startswith(prefix)]:
        s = sections.pop(number)
        appendix.parts += [f"**{number.removeprefix(prefix)} {s.title}**", *s.parts]
        appendix.has_table = appendix.has_table or s.has_table


def split_sections(blocks: list[Block]) -> tuple[str, list[RawSection], list[str]]:
    """(preamble, sections, rejected heading texts). A numbered heading must come after the
    previous one in number order; one that doesn't (a cross-reference or list Docling took
    for a heading) stays as text. Inside an appendix, numbering restarts as A<n>.<number>."""
    preamble: list[str] = []
    sections: dict[str, RawSection] = {}
    current: RawSection | None = None
    prefix = ""  # "" in the body, "A3." inside Appendix 3
    last: dict[str, tuple[int, ...]] = {"": ()}
    rejected: list[str] = []
    for b in blocks:
        if b.kind == "picture" or not b.text:
            continue
        number = title = None
        app = APPENDIX.match(b.text) if b.kind == "heading" and len(b.text) <= 150 else None
        if app and f"A{app.group(1).upper()}" not in sections:
            number, title = f"A{app.group(1).upper()}", b.text
            prefix = number + "."
            last[prefix] = ()
        elif is_numbered_heading(b):
            m = NUMBERED.match(b.text)
            key, candidate = _number_key(m.group(1)), prefix + m.group(1)
            if prefix and key == (1,) and last[prefix]:
                _restart_appendix(prefix, sections)
                last[prefix] = ()
            if key > last[prefix]:
                number, title, last[prefix] = candidate, m.group(2), key
            else:
                rejected.append(b.text)
        if number:
            current = RawSection(number, title.strip(), _nearest_parent(number, sections))
            sections[number] = current
            continue
        text = _render(b)
        if current is None:
            preamble.append(text)
        else:
            current.parts.append(text)
            current.has_table = current.has_table or b.kind == "table"
    return "\n\n".join(preamble), list(sections.values()), rejected


# ---------- 5. contact details ----------

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
PHONE = re.compile(r"(?i)\b(tel(ephone)?|phone|fax|mobile|cell)\b(\s*(no\.?|number))?\s*[:.]?\s*\+?[\d][\d\s().\-/]{6,}\d")
INTL_PHONE = re.compile(r"\+\d{1,3}[\s.-]?\(?\d{1,4}\)?([\s.-]?\d{2,4}){2,4}")
PERSON_CUES = [
    re.compile(r"(?i)\bapprover:\s*[A-Z]"),
    re.compile(r"(?i)\b(medical monitor|study director)\b\s*(name)?\s*:\s*(Dr\.?\s*)?[A-Z][a-z]+\s+[A-Z]"),
]


def redact(text: str) -> tuple[str, int]:
    count = 0
    for pattern, label in ((EMAIL, "[email removed]"), (PHONE, "[phone removed]"), (INTL_PHONE, "[phone removed]")):
        text, n = pattern.subn(label, text)
        count += n
    return text, count


def person_lines(text: str) -> list[str]:
    """Lines that still look like a named contact or signatory (the parse fails on any)."""
    return [line.strip()[:100] for line in text.splitlines() if any(p.search(line) for p in PERSON_CUES)]


def cover_text(content: list[Block], furniture: list[Block], dropped: dict[int, str], max_pages: int = 3) -> str:
    """Text for the cover-metadata call: the cover pages plus their running header/footer
    (where Gilead and Aurinia print version and date), minus lines with names or contacts."""
    pages = sorted(p for p, why in dropped.items() if why == "cover")[:max_pages] or [min(b.page for b in content)]
    lines: list[str] = []
    for p in pages:
        for b in content:
            if b.page == p and b.kind != "picture":
                lines.append(b.text)
        lines += [f"[page {p} header/footer] {b.text}" for b in furniture if b.page == p]
    keep = []
    for line in "\n".join(lines).splitlines():
        if DEGREE.search(line) or re.search(r"(?i)\b(name|tel|telephone|phone|fax|e-?mail|mobile|cell)\b\s*:", line):
            continue
        keep.append(line)
    return redact("\n".join(keep))[0]


# ---------- one document ----------


@dataclass
class Processed:
    preamble: str
    sections: list[RawSection]
    cover: str
    report: dict[str, Any]


def process(doc: dict[str, Any]) -> Processed:
    """Steps 1-5 on one Docling document."""
    blocks = blocks_from_docling(doc)
    content, furniture = strip_furniture(blocks)
    dropped = classify_pages(content)
    cover = cover_text(content, furniture, dropped)
    body = [b for b in content if b.page not in dropped]
    body, summary_pages = drop_amendment_summaries(body)
    for p in summary_pages:
        dropped.setdefault(p, "revision history")
    body, joins = join_tables(body)
    preamble, sections, rejected = split_sections(body)

    redactions = 0
    preamble, n = redact(preamble)
    redactions += n
    for s in sections:
        for i, part in enumerate(s.parts):
            s.parts[i], n = redact(part)
            redactions += n
    report = {
        "pages": len(doc["pages"]),
        "dropped_pages": {str(p): why for p, why in sorted(dropped.items())},
        "furniture_lines": len(furniture),
        "tables_joined": joins,
        "sections": len(sections),
        "rejected_headings": rejected,
        "redactions": redactions,
    }
    return Processed(preamble, sections, cover, report)


# ---------- cover metadata (Nova) ----------

COVER_SYSTEM = """You read the cover page of a clinical trial protocol and record its identifiers.
Use only text that appears on the page. The text comes from a PDF and may contain OCR errors.
- protocol_id: the sponsor's protocol number, without an amendment letter in brackets
  ("H9X-MC-GBGE", not "H9X-MC-GBGE(b)"). Not the NCT, IND or EudraCT number, unless it is the only
  identifier the sponsor uses.
- version_kind: "original" if this is the original protocol, "amendment" if it is an amendment,
  "version" if the document is identified by a version number.
- version_number: the amendment number or letter ("3", "d") or the version number ("4.4"); empty for
  an original protocol.
- version_date: the date of THIS version as YYYY-MM-DD. An "Approval Date" printed for the document
  as a whole is that date. When the page lists the history of earlier versions, use the date of the
  latest one, which is this version; never the date of an earlier version.
- nct_id: only a value of the form NCT followed by 8 digits; otherwise empty."""

COVER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "protocol_id": {"type": "string"},
        "nct_id": {"type": "string", "description": "NCT followed by 8 digits, or empty if not on the page"},
        "title": {"type": "string", "description": "the full study title"},
        "short_title": {"type": "string", "description": "acronym or short name such as FRESH-UP, or empty"},
        "version_kind": {"type": "string", "enum": ["original", "amendment", "version"]},
        "version_number": {"type": "string"},
        "version_date": {"type": "string", "description": "YYYY-MM-DD"},
    },
    "required": ["protocol_id", "nct_id", "title", "short_title", "version_kind", "version_number", "version_date"],
}
# Scored against hand-checked labels: what the pipeline depends on (the NCT comes from the file name).
COVER_FIELDS = ("protocol_id", "version", "version_date")


class CoverError(ValueError):
    pass


def normalize_version(kind: str, number: str) -> str:
    """One comparable version string: original "0", amendment (d) "4", "Version 3.0" "3", "4.4"."""
    number = number.strip().strip("()").lower()
    if kind == "original" and not re.fullmatch(r"\d+(\.\d+)*", number):
        return "0"  # "Original protocol" with no number; "Version 1.0" called original keeps its 1
    if re.fullmatch(r"[a-z]", number):
        return str(ord(number) - ord("a") + 1)
    if re.fullmatch(r"\d+(\.\d+)*", number):
        return re.sub(r"(\.0+)+$", "", number)
    raise CoverError(f"cannot read version {kind} {number!r}")


def version_label(kind: str, number: str) -> str:
    """The sponsor's own name for the version, kept for citations."""
    if kind == "original":
        return f"Version {number.strip()}" if number.strip() else "Original protocol"
    if kind == "amendment":
        letter = re.fullmatch(r"\(?([a-z])\)?", number.strip(), re.I)
        return f"Amendment ({letter.group(1).lower()})" if letter else f"Amendment {number.strip()}"
    return f"Version {number.strip()}"


def check_cover(meta: dict[str, Any], nct_from_file: str) -> dict[str, Any]:
    """Validate and normalise one extraction. Raises CoverError on anything implausible."""
    import datetime as dt

    out = {k: str(meta.get(k, "")).strip() for k in COVER_SCHEMA["properties"]}
    out["protocol_id"] = re.sub(r"\s*\([a-z]\)$", "", out["protocol_id"], flags=re.I)  # just in case
    if not out["protocol_id"]:
        raise CoverError("no protocol_id")
    if not re.fullmatch(r"NCT\d{8}", out["nct_id"]):
        out["nct_id"] = ""  # "Not Available" and the like
    if out["nct_id"] and out["nct_id"] != nct_from_file:
        raise CoverError(f"cover NCT {out['nct_id']} but file is {nct_from_file}")
    out["nct_id"] = nct_from_file
    try:
        dt.date.fromisoformat(out["version_date"])
    except ValueError:
        raise CoverError(f"version_date {out['version_date']!r} is not YYYY-MM-DD") from None
    out["version"] = normalize_version(out["version_kind"], out["version_number"])
    out["version_label"] = version_label(out["version_kind"], out["version_number"])
    return out


def extract_cover(get_client: Any, settings: Any, cover: str, cache: dict[str, Any], stem: str) -> dict[str, Any]:
    """Nova's reading of one cover, from cache when the cover text and model are unchanged.
    get_client() is called only on a cache miss, so a fully cached run needs no AWS."""
    from llm import structured_call

    # Model, prompt and schema are in the key: changing any of them re-reads every cover.
    key = hashlib.sha256(f"{settings.llm_model_id}\n{COVER_SYSTEM}\n{json.dumps(COVER_SCHEMA)}\n{cover}".encode()).hexdigest()
    hit = cache.get(stem)
    if hit and hit["key"] == key:
        return hit["meta"]
    meta = structured_call(get_client(), model=settings.llm_model_id, system=COVER_SYSTEM, user=cover,
                           schema=COVER_SCHEMA, max_tokens=600, purpose="cover_metadata",
                           log_path=settings.llm_log_path)
    cache[stem] = {"key": key, "meta": meta}
    return meta


def score_covers(cache: dict[str, Any], labels: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Field accuracy of the cached extractions against hand-checked labels."""
    hits = {f: 0 for f in COVER_FIELDS}
    misses = []
    for stem, gold in labels.items():
        got = dict((cache.get(stem) or {}).get("meta", {}))
        got["version"] = _safe_version(got)
        want_all = {**gold, "version": normalize_version(gold["version_kind"], gold["version_number"])}
        for f in COVER_FIELDS:
            ok = str(want_all[f]).strip().lower() == str(got.get(f) or "").strip().lower()
            hits[f] += ok
            if not ok:
                misses.append(f"{stem} {f}: want {want_all[f]!r}, got {got.get(f)!r}")
    return {f: h / max(len(labels), 1) for f, h in hits.items()}, misses


def _safe_version(meta: dict[str, Any]) -> str | None:
    try:
        return normalize_version(str(meta.get("version_kind", "")), str(meta.get("version_number", "")))
    except CoverError:
        return None


# ---------- the corpus ----------

NCT_PREFIX = re.compile(r"^(NCT\d{8})_")


def to_sections(raw: list[RawSection]) -> list[Any]:
    from parse import Section

    return [Section(number=s.number, title=s.title, level=s.number.count(".") + 2, parent=s.parent,
                    body="\n\n".join(s.parts).strip(), has_table=s.has_table) for s in raw]


def assign_versions(docs: list[dict[str, Any]]) -> None:
    """Per trial, in date order: the newest version is effective, older ones retired, and each
    supersedes the one before it. One trial must have one protocol_id across its versions."""
    by_trial: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        by_trial.setdefault(d["cover"]["nct_id"], []).append(d)
    for nct, versions in by_trial.items():
        ids = {v["cover"]["protocol_id"] for v in versions}
        if len(ids) > 1:
            raise CoverError(f"{nct}: versions disagree on protocol_id {sorted(ids)}")
        versions.sort(key=lambda v: (v["cover"]["version_date"], v["cover"]["version"]))
        previous = None
        for i, v in enumerate(versions):
            v["status"] = "effective" if i == len(versions) - 1 else "retired"
            v["supersedes"] = previous
            previous = f"{v['cover']['protocol_id']}@{v['cover']['version']}"


def run_corpus(settings: Any, client: Any | None = None, log: Any = print) -> list[Any]:
    """Parse every PDF listed in SOURCES.md; write ParsedDoc JSON and a report per document."""
    import schema
    from fetch_real import SOURCES_PATH, read_sources, verify
    from parse import ParsedDoc, ParseError

    sources = read_sources(SOURCES_PATH.read_text())
    problems = verify(sources, settings.docs_dir)
    if problems:
        raise ParseError("docs/real does not match SOURCES.md (run python fetch_real.py):\n  " + "\n  ".join(problems))

    cache = json.loads(settings.cover_meta_path.read_text()) if settings.cover_meta_path.exists() else {}
    clients: list[Any] = [client] if client is not None else []

    def get_client() -> Any:
        if not clients:
            from llm import make_bedrock_client
            clients.append(make_bedrock_client(settings))
        return clients[0]

    docs: list[dict[str, Any]] = []
    try:
        for source in sources:
            pdf = settings.docs_dir / source.file
            stem = pdf.stem
            nct = NCT_PREFIX.match(stem)
            if not nct:
                raise ParseError(f"{source.file}: file names start with the NCT number, e.g. NCT01234567_Prot_000.pdf")
            processed = process(convert_cached(pdf, settings.docling_dir))
            try:
                raw_meta = extract_cover(get_client, settings, processed.cover, cache, stem)
                cover = check_cover(raw_meta, nct.group(1))
            except CoverError as e:
                raise ParseError(f"{source.file}: cover metadata: {e}") from None
            text = processed.preamble + "\n" + "\n".join("\n".join(s.parts) for s in processed.sections)
            leaks = person_lines(text)
            if leaks:
                raise ParseError(f"{source.file}: text still names a contact or signatory: {leaks[:3]}")
            docs.append({"stem": stem, "pdf": pdf, "processed": processed, "cover": cover})
    finally:
        settings.cover_meta_path.parent.mkdir(parents=True, exist_ok=True)
        settings.cover_meta_path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")

    try:
        assign_versions(docs)
    except CoverError as e:
        raise ParseError(str(e)) from None

    settings.parsed_dir.mkdir(parents=True, exist_ok=True)
    settings.parse_report_dir.mkdir(parents=True, exist_ok=True)
    parsed = []
    for d in docs:
        c = d["cover"]
        doc = ParsedDoc(
            doc_id=schema.doc_id(c["protocol_id"], c["version"]),
            doc_number=c["protocol_id"],
            title=c["title"],
            version=c["version"],
            status=d["status"],
            effective_date=c["version_date"],
            supersedes=d["supersedes"],
            source_path=str(d["pdf"]),
            content_hash=file_sha256(d["pdf"]),
            preamble=redact(d["processed"].preamble)[0],
            sections=to_sections(d["processed"].sections),
            references=[],  # protocols don't cite each other by number
        )
        schema.validate_node("Document", {k: getattr(doc, k) for k in
                             ("doc_id", "doc_number", "title", "version", "status", "effective_date")})
        (settings.parsed_dir / f"{d['stem']}.json").write_text(json.dumps(asdict(doc), indent=2) + "\n")
        report = {"doc_id": doc.doc_id, "nct_id": c["nct_id"], "version_label": c["version_label"],
                  "short_title": c["short_title"], "status": doc.status, "supersedes": doc.supersedes,
                  "cover": c, **d["processed"].report}
        (settings.parse_report_dir / f"{d['stem']}.json").write_text(json.dumps(report, indent=2) + "\n")
        log(f"  {d['stem']:<22} {doc.doc_id:<22} {c['version_label']:<18} {doc.status:<9} "
            f"{len(doc.sections):>3} sections, dropped pages {_ranges(d['processed'].report['dropped_pages'])}")
        parsed.append(doc)
    stale = {p.stem for p in settings.parsed_dir.glob("*.json")} - {d["stem"] for d in docs}
    for name in sorted(stale):
        (settings.parsed_dir / f"{name}.json").unlink()  # no longer in SOURCES.md
    return parsed


def _ranges(dropped: dict[str, str]) -> str:
    """{"1": "cover", "2": "cover", "3": "toc"} -> "cover 1-2, toc 3"."""
    groups: dict[str, list[int]] = {}
    for p, why in dropped.items():
        groups.setdefault(why, []).append(int(p))
    parts = []
    for why, pages in groups.items():
        pages.sort()
        spans, start = [], pages[0]
        for a, b in zip(pages, pages[1:] + [None]):
            if b != a + 1:
                spans.append(f"{start}-{a}" if a != start else f"{a}")
                start = b
        parts.append(f"{why} {','.join(spans)}")
    return "; ".join(parts)
