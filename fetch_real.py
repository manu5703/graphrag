"""Download the real-corpus PDFs listed in SOURCES.md into docs/real/ and check their SHA-256.

SOURCES.md is the only list of real documents: a PDF that isn't in its table, or whose
bytes don't match the recorded hash, is reported and never parsed silently.

    python fetch_real.py          # download what is missing, then verify every file
    python fetch_real.py --check  # verify only; no network
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from config import ROOT, load_settings

SOURCES_PATH = ROOT / "SOURCES.md"
USER_AGENT = "sop-graphrag-fetch/1.0"  # generic: no personal details in requests


@dataclass(frozen=True)
class Source:
    file: str
    url: str
    sha256: str


def _cells(line: str) -> list[str]:
    return [c.strip().strip("`") for c in line.strip().strip("|").split("|")]


def read_sources(text: str) -> list[Source]:
    """Rows of the first markdown table that has File, URL and SHA-256 columns."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        header = _cells(line)
        if not {"File", "URL", "SHA-256"} <= set(header):
            continue
        col = {name: header.index(name) for name in ("File", "URL", "SHA-256")}
        sources = []
        for row in lines[i + 2:]:  # skip the |---| separator
            if not row.startswith("|"):
                break
            cells = _cells(row)
            sources.append(Source(cells[col["File"]], cells[col["URL"]], cells[col["SHA-256"]].lower()))
        return sources
    raise ValueError("SOURCES.md has no table with File, URL and SHA-256 columns")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(source: Source, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        tmp.write_bytes(response.read())
    got = sha256(tmp)
    if got != source.sha256:
        tmp.unlink()
        raise ValueError(f"{source.file}: downloaded SHA-256 {got[:12]}… does not match SOURCES.md {source.sha256[:12]}…")
    tmp.rename(dest)


def verify(sources: list[Source], docs_dir: Path) -> list[str]:
    """Problems found: missing files, hash mismatches, and PDFs that SOURCES.md doesn't list."""
    problems = []
    for s in sources:
        path = docs_dir / s.file
        if not path.exists():
            problems.append(f"missing: {s.file}")
        elif sha256(path) != s.sha256:
            problems.append(f"hash mismatch: {s.file}")
    listed = {s.file for s in sources}
    problems += [f"not in SOURCES.md: {p.name}" for p in sorted(docs_dir.glob("*.pdf")) if p.name not in listed]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify only; no downloads")
    args = parser.parse_args()
    docs_dir = load_settings(environ={"CORPUS": "real"}).docs_dir  # always the real corpus
    sources = read_sources(SOURCES_PATH.read_text())
    if not args.check:
        docs_dir.mkdir(parents=True, exist_ok=True)
        for s in sources:
            if not (docs_dir / s.file).exists():
                print(f"downloading {s.file}")
                download(s, docs_dir / s.file)
    problems = verify(sources, docs_dir)
    if problems:
        sys.exit("\n".join(problems))
    print(f"{len(sources)} files in {docs_dir}, all match SOURCES.md")


if __name__ == "__main__":
    main()
