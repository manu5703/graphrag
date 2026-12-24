"""SOURCES.md parsing and verification. No network."""

import hashlib

import pytest

import fetch_real as fr

TABLE = """# Sources

| File | NCT | URL | SHA-256 |
|---|---|---|---|
| `a.pdf` | [NCT1](x) | https://example.org/a.pdf | `{sha}` |
| `b.pdf` | [NCT2](y) | https://example.org/b.pdf | `{sha}` |

Text after the table.
"""


def test_read_sources_uses_header_columns():
    rows = fr.read_sources(TABLE.format(sha="AB" * 32))
    assert [r.file for r in rows] == ["a.pdf", "b.pdf"]
    assert rows[0].url == "https://example.org/a.pdf" and rows[0].sha256 == "ab" * 32  # backticks stripped, lower-cased


def test_read_sources_needs_the_columns():
    with pytest.raises(ValueError):
        fr.read_sources("| File | Link |\n|---|---|\n| a | b |\n")


def test_repo_sources_list_every_real_pdf_once():
    rows = fr.read_sources(fr.SOURCES_PATH.read_text())
    assert len(rows) == len({r.file for r in rows}) >= 10
    assert all(r.url.startswith("https://cdn.clinicaltrials.gov/") and len(r.sha256) == 64 for r in rows)


def test_verify_reports_missing_mismatched_and_unlisted(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"A")
    (tmp_path / "b.pdf").write_bytes(b"tampered")
    (tmp_path / "extra.pdf").write_bytes(b"?")
    good = hashlib.sha256(b"A").hexdigest()
    sources = [fr.Source("a.pdf", "u", good), fr.Source("b.pdf", "u", good), fr.Source("c.pdf", "u", good)]
    assert fr.verify(sources, tmp_path) == ["hash mismatch: b.pdf", "missing: c.pdf", "not in SOURCES.md: extra.pdf"]
