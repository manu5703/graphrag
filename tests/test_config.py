from pathlib import Path

import pytest

from config import DEFAULTS, load_settings, parse_env_file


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
