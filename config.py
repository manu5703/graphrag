"""Project settings: one place for region, model IDs, resource names and paths.

Order of precedence: defaults below < .env file < real environment variables.
Nothing here talks to AWS; resource names are only names until a later step
creates the resources (after approval).

CORPUS picks the document set: "synthetic" (the invented SOPs, the default) or
"real" (public ClinicalTrials.gov protocols, see SOURCES.md). Every path below is
derived from it, so the two corpora never share docs, data, indexes, eval files,
results or logs.

Run `python config.py` to print the resolved settings (secrets masked).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

# Account check (2026-12-22): this account is on the AWS Free Plan, whose managed
# organization policy blocks Marketplace models (all Claude models, Cohere Rerank)
# and S3 Vectors, DynamoDB, Neptune and Lambda. Amazon's own models work, so the
# LLM is Nova 2 Lite and reranking is local. Amazon Rerank 1.0 isn't in us-east-1.
# 2026-12-22 account check: an organization SCP denies S3 Vectors, DynamoDB,
# Neptune and Lambda for this account, so vectors default to a local store.
DEFAULTS: dict[str, str] = {
    "CORPUS": "synthetic",
    "AWS_REGION": "us-east-1",
    "AWS_PROFILE": "default",
    # Resource names. Bucket names are global, so set real ones in .env.
    "S3_BUCKET": "",
    "VECTOR_BUCKET": "",
    # Empty means the corpus default in CORPUS_VECTOR_INDEX, so the corpora never share an index.
    "VECTOR_INDEX": "",
    # "local" keeps vectors in data/vector_store.json; "s3vectors" uses S3 Vectors.
    # Local is the default: this account's organization policy denies S3 Vectors.
    "VECTOR_BACKEND": "local",
    "REGISTRY_TABLE": "sop-registry",
    # Models. Any Bedrock model works through the Converse API in llm.py.
    "LLM_MODEL_ID": "us.amazon.nova-2-lite-v1:0",
    "LLM_MAX_TOKENS": "4096",
    "EMBED_MODEL_ID": "amazon.titan-embed-text-v2:0",
    "EMBED_DIM": "1024",
    "RERANK_BACKEND": "local",  # "bedrock" needs Cohere Rerank, blocked on the Free Plan
    "RERANK_MODEL_ID": "cohere.rerank-v3-5:0",
    "LOCAL_RERANK_MODEL": "BAAI/bge-reranker-base",
    # Graph
    "GRAPH_BACKEND": "neo4j",
    "NEO4J_URI": "bolt://localhost:7687",
    "NEO4J_USER": "neo4j",
    "NEO4J_PASSWORD": "",
    "NEPTUNE_ENDPOINT": "",
    # Retrieval
    "TOP_K": "5",
    "CANDIDATES": "20",
    "RRF_K": "60",
    "EXPAND_HOPS": "1",
    # Chunking. "section": one chunk per section, a bigger one is an error (synthetic default).
    # "split": numbered sections, long ones packed into paragraph chunks with overlap (real default).
    # Empty means the corpus default in CORPUS_CHUNK_STRATEGY.
    "CHUNK_STRATEGY": "",
    "CHUNK_MAX_TOKENS": "512",
    "CHUNK_TARGET_TOKENS": "400",
    "CHUNK_OVERLAP_TOKENS": "60",
    "CHUNK_TABLE_MAX_TOKENS": "1500",
}

CORPORA = ("synthetic", "real")
CORPUS_VECTOR_INDEX = {"synthetic": "sop-chunks", "real": "protocol-chunks"}
CHUNK_STRATEGIES = ("section", "split")
CORPUS_CHUNK_STRATEGY = {"synthetic": "section", "real": "split"}
GRAPH_BACKENDS = ("neo4j", "neptune")
RERANK_BACKENDS = ("bedrock", "local", "none")
VECTOR_BACKENDS = ("local", "s3vectors")
TITAN_V2_DIMS = (256, 512, 1024)
SECRET_KEYS = ("NEO4J_PASSWORD",)


@dataclass(frozen=True)
class Settings:
    corpus: str
    region: str
    aws_profile: str
    s3_bucket: str
    vector_bucket: str
    vector_index: str
    vector_backend: str
    registry_table: str
    llm_model_id: str
    llm_max_tokens: int
    embed_model_id: str
    embed_dim: int
    rerank_backend: str
    rerank_model_id: str
    local_rerank_model: str
    graph_backend: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neptune_endpoint: str
    top_k: int
    candidates: int
    rrf_k: int
    expand_hops: int
    chunk_strategy: str
    chunk_max_tokens: int
    chunk_target_tokens: int
    chunk_overlap_tokens: int
    chunk_table_max_tokens: int
    # Paths come from the repo layout and the corpus, never from the environment.
    # None means "derive from corpus" (see corpus_paths); tests override single paths with replace().
    docs_dir: Path = None  # type: ignore[assignment]
    data_dir: Path = None  # type: ignore[assignment]
    taxonomy_path: Path = None  # type: ignore[assignment]
    doc_labels_path: Path = None  # type: ignore[assignment]
    bm25_path: Path = None  # type: ignore[assignment]
    parsed_dir: Path = None  # type: ignore[assignment]
    registry_path: Path = None  # type: ignore[assignment]
    chunks_path: Path = None  # type: ignore[assignment]
    embeddings_cache_path: Path = None  # type: ignore[assignment]
    index_state_path: Path = None  # type: ignore[assignment]
    vector_store_path: Path = None  # type: ignore[assignment]
    questions_path: Path = None  # type: ignore[assignment]
    logs_dir: Path = None  # type: ignore[assignment]
    llm_log_path: Path = None  # type: ignore[assignment]
    embed_log_path: Path = None  # type: ignore[assignment]
    answers_log_path: Path = None  # type: ignore[assignment]
    results_dir: Path = None  # type: ignore[assignment]
    # Real corpus only (PDFs): Docling cache, Nova cover metadata cache, per-document parse reports.
    docling_dir: Path = None  # type: ignore[assignment]
    cover_meta_path: Path = None  # type: ignore[assignment]
    parse_report_dir: Path = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        _check(self.corpus in CORPORA, f"CORPUS must be one of {CORPORA}")
        if not self.vector_index:
            object.__setattr__(self, "vector_index", CORPUS_VECTOR_INDEX[self.corpus])
        if not self.chunk_strategy:
            object.__setattr__(self, "chunk_strategy", CORPUS_CHUNK_STRATEGY[self.corpus])
        _check(self.chunk_strategy in CHUNK_STRATEGIES, f"CHUNK_STRATEGY must be one of {CHUNK_STRATEGIES}")
        _check(0 <= self.chunk_overlap_tokens < self.chunk_target_tokens <= self.chunk_table_max_tokens,
               "need 0 <= CHUNK_OVERLAP_TOKENS < CHUNK_TARGET_TOKENS <= CHUNK_TABLE_MAX_TOKENS")
        for name, path in corpus_paths(self.corpus).items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, path)  # frozen dataclass: set once, here
        _check(self.graph_backend in GRAPH_BACKENDS, f"GRAPH_BACKEND must be one of {GRAPH_BACKENDS}")
        _check(self.rerank_backend in RERANK_BACKENDS, f"RERANK_BACKEND must be one of {RERANK_BACKENDS}")
        _check(self.vector_backend in VECTOR_BACKENDS, f"VECTOR_BACKEND must be one of {VECTOR_BACKENDS}")
        _check(self.embed_dim in TITAN_V2_DIMS, f"EMBED_DIM must be one of {TITAN_V2_DIMS}")
        _check("," not in self.region and self.region.strip() != "", "AWS_REGION must be exactly one region")
        _check(0 < self.top_k <= self.candidates, "need 0 < TOP_K <= CANDIDATES")
        _check(self.rrf_k > 0 and self.expand_hops >= 0, "RRF_K must be > 0 and EXPAND_HOPS >= 0")
        _check(self.chunk_max_tokens >= 64, "CHUNK_MAX_TOKENS must be >= 64")


def corpus_paths(corpus: str, root: Path = ROOT) -> dict[str, Path]:
    """Every per-corpus path. One folder per corpus under docs/, data/, results/ and logs/."""
    data, logs = root / "data" / corpus, root / "logs" / corpus
    return {
        "docs_dir": root / "docs" / corpus,
        "data_dir": data,
        "taxonomy_path": data / "taxonomy.json",
        "doc_labels_path": data / "doc_labels.json",
        "bm25_path": data / "bm25.pkl",
        "parsed_dir": data / "parsed",
        "registry_path": data / "registry.json",
        "chunks_path": data / "chunks.jsonl",
        "embeddings_cache_path": data / "embeddings.jsonl",
        "index_state_path": data / "index_state.json",
        "vector_store_path": data / "vector_store.json",
        "questions_path": root / "eval" / f"{corpus}_questions.jsonl",
        "logs_dir": logs,
        "llm_log_path": logs / "llm_calls.jsonl",
        "embed_log_path": logs / "embed_calls.jsonl",
        "answers_log_path": logs / "answers.jsonl",
        "results_dir": root / "results" / corpus,
        "docling_dir": data / "docling",
        "cover_meta_path": data / "cover_meta.json",
        "parse_report_dir": data / "parse_report",
    }


def aws_session(settings: "Settings") -> Any:
    """boto3 session for the project's one region and profile (Strands' BedrockModel takes a session)."""
    import boto3

    return boto3.Session(profile_name=settings.aws_profile, region_name=settings.region)


def aws_retry_config() -> Any:
    """Adaptive retries, so throttling backs off instead of failing."""
    from botocore.config import Config

    return Config(retries={"max_attempts": 8, "mode": "adaptive"})


def aws_client(settings: "Settings", service: str) -> Any:
    """boto3 client for the project's one region and profile, with adaptive retries for throttling."""
    return aws_session(settings).client(service, config=aws_retry_config())


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f"config: {message}")


def parse_env_file(path: Path) -> dict[str, str]:
    """Minimal .env reader: KEY=VALUE lines, # comments, optional quotes."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip().removeprefix("export ").strip()] = value
    return values


def load_settings(env_file: Path | None = None, environ: dict[str, str] | None = None) -> Settings:
    """Build Settings from defaults, .env and the environment (testable: pass both)."""
    env_file = ROOT / ".env" if env_file is None else env_file
    environ = dict(os.environ) if environ is None else environ
    merged = {**DEFAULTS, **parse_env_file(env_file)}
    merged.update({k: v for k, v in environ.items() if k in DEFAULTS})

    kwargs: dict[str, object] = {}
    for f in fields(Settings):
        key = "AWS_REGION" if f.name == "region" else f.name.upper()
        if key not in merged:
            continue  # path fields are derived from CORPUS in Settings.__post_init__
        value = merged[key]
        try:
            kwargs[f.name] = int(value) if f.type == "int" else value
        except ValueError:
            raise ValueError(f"config: {key} must be an integer, got {value!r}") from None
    return Settings(**kwargs)  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


if __name__ == "__main__":
    s = get_settings()
    for key, value in asdict(s).items():
        shown = "****" if key.upper() in SECRET_KEYS and value else value
        if isinstance(value, Path) and value.is_relative_to(ROOT):
            shown = value.relative_to(ROOT)
        print(f"{key:<20} {shown}")
