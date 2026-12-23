from dataclasses import fields, replace
from pathlib import Path

import pytest

from config import DEFAULTS, ROOT, corpus_paths, load_settings, parse_env_file


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text)
    return path


def test_defaults_load_without_env_file(tmp_path):
    s = load_settings(env_file=tmp_path / "missing.env", environ={})
    assert s.region == DEFAULTS["AWS_REGION"]
    assert s.top_k == 5 and s.rrf_k == 60
    assert s.graph_backend == "neo4j"


def test_env_file_then_environment_precedence(tmp_path):
    env = write(tmp_path, 'TOP_K=3\nGRAPH_BACKEND="neptune"\n# comment\nexport RRF_K=30\n')
    s = load_settings(env_file=env, environ={"TOP_K": "4", "UNRELATED": "x"})
    assert s.top_k == 4  # environment beats .env
    assert s.graph_backend == "neptune"  # quotes stripped
    assert s.rrf_k == 30  # "export " prefix accepted


@pytest.mark.parametrize(
    "line",
    ["GRAPH_BACKEND=postgres", "EMBED_DIM=768", "AWS_REGION=us-east-1,us-west-2", "TOP_K=50", "TOP_K=five", "RERANK_BACKEND=magic"],
)
def test_invalid_values_raise(tmp_path, line):
    with pytest.raises(ValueError, match="config"):
        load_settings(env_file=write(tmp_path, line), environ={})


def test_parse_env_file_ignores_junk(tmp_path):
    env = write(tmp_path, "\n# c\nNOEQUALS\nA = 1 \nB='two words'\n")
    assert parse_env_file(env) == {"A": "1", "B": "two words"}


def test_settings_are_frozen(tmp_path):
    s = load_settings(env_file=tmp_path / "none", environ={})
    with pytest.raises(Exception):
        s.region = "eu-west-1"  # type: ignore[misc]


def test_default_corpus_is_synthetic_with_its_own_paths(tmp_path):
    s = load_settings(env_file=tmp_path / "none", environ={})
    assert s.corpus == "synthetic"
    assert s.docs_dir == ROOT / "docs" / "synthetic"
    assert s.taxonomy_path == ROOT / "data" / "synthetic" / "taxonomy.json"
    assert s.questions_path == ROOT / "eval" / "synthetic_questions.jsonl"
    assert s.results_dir == ROOT / "results" / "synthetic"
    assert s.llm_log_path == ROOT / "logs" / "synthetic" / "llm_calls.jsonl"
    assert s.vector_index == "sop-chunks"


def test_corpora_share_no_paths(tmp_path):
    syn = load_settings(env_file=tmp_path / "none", environ={})
    real = load_settings(env_file=tmp_path / "none", environ={"CORPUS": "real"})
    assert real.docs_dir == ROOT / "docs" / "real" and real.bm25_path == ROOT / "data" / "real" / "bm25.pkl"
    assert real.questions_path == ROOT / "eval" / "real_questions.jsonl"
    assert real.vector_index == "protocol-chunks"
    for name in corpus_paths("synthetic"):
        assert getattr(syn, name) != getattr(real, name), name


def test_every_path_field_is_derived_from_the_corpus(tmp_path):
    s = load_settings(env_file=tmp_path / "none", environ={"CORPUS": "real"})
    path_fields = {f.name for f in fields(s) if f.type == "Path"}
    assert path_fields == set(corpus_paths("real"))
    assert all(getattr(s, f) is not None for f in path_fields)


def test_explicit_vector_index_wins(tmp_path):
    s = load_settings(env_file=tmp_path / "none", environ={"CORPUS": "real", "VECTOR_INDEX": "custom"})
    assert s.vector_index == "custom"


def test_unknown_corpus_raises(tmp_path):
    with pytest.raises(ValueError, match="CORPUS"):
        load_settings(env_file=tmp_path / "none", environ={"CORPUS": "both"})


def test_replace_keeps_overridden_path(tmp_path):
    s = load_settings(env_file=tmp_path / "none", environ={})
    r = replace(s, results_dir=tmp_path / "results")
    assert r.results_dir == tmp_path / "results" and r.docs_dir == s.docs_dir


def test_chunk_strategy_defaults_per_corpus_and_is_checked(tmp_path):
    none = tmp_path / "none"
    assert load_settings(env_file=none, environ={}).chunk_strategy == "section"
    assert load_settings(env_file=none, environ={"CORPUS": "real"}).chunk_strategy == "split"
    assert load_settings(env_file=none, environ={"CHUNK_STRATEGY": "split"}).chunk_strategy == "split"
    with pytest.raises(ValueError, match="CHUNK_STRATEGY"):
        load_settings(env_file=none, environ={"CHUNK_STRATEGY": "sentences"})
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        load_settings(env_file=none, environ={"CHUNK_OVERLAP_TOKENS": "400"})
