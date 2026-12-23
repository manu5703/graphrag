"""Step 4 of the pipeline: embed chunks into the vector store and build the local BM25 index.

VECTOR_BACKEND picks the store: "local" (data/vector_store.json) or "s3vectors".

Only chunks of new or changed documents are written (data/index_state.json).
Embeddings are cached by text hash (data/embeddings.jsonl), so a tag-only change
rewrites metadata without paying for new embeddings. BM25 is rebuilt in full
every run (210 chunks take milliseconds).

    python index.py --create [--yes]   # s3vectors only: create the bucket and index (asks first)
    python index.py                    # index new and changed documents
    python index.py --dry-run          # show what would change; no AWS calls
    python index.py --check            # one test query against the index
    python index.py --reindex-all      # required after changing EMBED_MODEL_ID
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from chunk import read_chunks
from config import Settings, aws_client, get_settings
# Embedder and tokenize live in retrieval.py so queries embed and tokenize exactly like indexing.
from retrieval import Embedder, EmbeddingError, VectorStore, make_vector_store, sha256, tokenize  # noqa: F401

# Stored with each vector but never used in filters.
NON_FILTERABLE_KEYS = ("text", "heading_path")
MAX_FILTERABLE_BYTES = 2048  # the strictest limit S3 Vectors documents (CLASSIC indexes)
MAX_METADATA_BYTES = 40 * 1024


class IndexingError(RuntimeError):
    pass


def vector_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    meta = chunk["metadata"]
    # Empty lists are left out: a missing key simply never matches a filter.
    out = {k: v for k, v in meta.items() if k not in ("chunk_id", "heading_path") and v != []}
    out["heading_path"] = meta["heading_path"]
    out["text"] = chunk["text"]
    filterable = {k: v for k, v in out.items() if k not in NON_FILTERABLE_KEYS}
    if len(json.dumps(filterable).encode()) > MAX_FILTERABLE_BYTES:
        raise IndexingError(f"{meta['chunk_id']}: filterable metadata over {MAX_FILTERABLE_BYTES} bytes")
    if len(json.dumps(out).encode()) > MAX_METADATA_BYTES:
        raise IndexingError(f"{meta['chunk_id']}: metadata over {MAX_METADATA_BYTES} bytes")
    return out


def group_by_doc(chunks: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for c in chunks:
        out.setdefault(c["metadata"]["doc_id"], []).append(c)
    return out


def doc_fingerprint(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "content_hash": chunks[0]["content_hash"],
        "meta_hash": sha256(json.dumps([c["metadata"] for c in chunks], sort_keys=True)),
        "chunk_ids": [c["metadata"]["chunk_id"] for c in chunks],
    }


@dataclass
class Plan:
    put: list[dict[str, Any]] = field(default_factory=list)
    delete: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    new_state: dict[str, Any] = field(default_factory=dict)


def plan_changes(chunks: list[dict[str, Any]], state: dict[str, Any], settings: Settings, reindex_all: bool) -> Plan:
    """Work out which vectors to put and delete. Pure: no AWS."""
    if state and (state["vector_index"], state.get("vector_backend")) != (settings.vector_index, settings.vector_backend):
        state = {}  # a different index or backend starts empty (embeddings still come from the cache)
    if state and state["embed_dim"] != settings.embed_dim:
        raise IndexingError(
            f"EMBED_DIM changed ({state['embed_dim']} -> {settings.embed_dim}); an index's dimension is fixed. "
            "Set a new VECTOR_INDEX name."
        )
    if state and state["embed_model"] != settings.embed_model_id and not reindex_all:
        raise IndexingError(f"EMBED_MODEL_ID changed ({state['embed_model']} -> {settings.embed_model_id}); rerun with --reindex-all")
    old_docs = {} if reindex_all else state.get("docs", {})
    plan = Plan()
    new_docs: dict[str, Any] = {}
    for doc_id, doc_chunks in sorted(group_by_doc(chunks).items()):
        fp = doc_fingerprint(doc_chunks)
        new_docs[doc_id] = fp
        old = old_docs.get(doc_id)
        if old and old["content_hash"] == fp["content_hash"] and old["meta_hash"] == fp["meta_hash"]:
            plan.unchanged.append(doc_id)
            continue
        (plan.changed if old else plan.new).append(doc_id)
        plan.put.extend(doc_chunks)
        if old:  # sections that disappeared leave orphan vectors behind
            plan.delete.extend(sorted(set(old["chunk_ids"]) - set(fp["chunk_ids"])))
    for doc_id in sorted(set(old_docs) - set(new_docs)):
        plan.removed.append(doc_id)
        plan.delete.extend(old_docs[doc_id]["chunk_ids"])
    plan.new_state = {
        "embed_model": settings.embed_model_id,
        "embed_dim": settings.embed_dim,
        "vector_index": settings.vector_index,
        "vector_backend": settings.vector_backend,
        "docs": new_docs,
    }
    return plan


def apply_plan(plan: Plan, store: VectorStore, embedder: Embedder) -> None:
    if plan.delete:
        store.delete(plan.delete)
    records = [
        {
            "key": c["metadata"]["chunk_id"],
            "data": {"float32": embedder.embed(c["text"])},
            "metadata": vector_metadata(c),
        }
        for c in plan.put
    ]
    if records:
        store.put(records)


def build_bm25(chunks: list[dict[str, Any]], path: Path) -> None:
    """Plain lists only; retrieval.py rebuilds the BM25Okapi model on load."""
    data = {
        "chunk_ids": [c["metadata"]["chunk_id"] for c in chunks],
        "tokens": [tokenize(c["text"]) for c in chunks],
        "texts": [c["text"] for c in chunks],
        "metadata": [c["metadata"] for c in chunks],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(data))
    tmp.replace(path)


def _not_found(error: Exception) -> bool:
    code = getattr(error, "response", {}).get("Error", {}).get("Code", "")
    return code in ("NotFoundException", "NoSuchVectorBucket", "NoSuchIndex", "ResourceNotFoundException")


def _exists(call: Any, **kwargs: Any) -> bool:
    try:
        call(**kwargs)
        return True
    except Exception as e:
        if _not_found(e):
            return False
        raise


def create_resources(s3v: Any, settings: Settings, assume_yes: bool) -> None:
    bucket, index = settings.vector_bucket, settings.vector_index
    bucket_exists = _exists(s3v.get_vector_bucket, vectorBucketName=bucket)
    index_exists = bucket_exists and _exists(s3v.get_index, vectorBucketName=bucket, indexName=index)
    todo = [name for name, exists in (("bucket", bucket_exists), ("index", index_exists)) if not exists]
    if not todo:
        print(f"nothing to create: s3vectors://{bucket}/{index} already exists in {settings.region}")
        return

    print(f"About to create in {settings.region}:")
    if "bucket" in todo:
        print(f"  S3 vector bucket  {bucket}")
    print(f"  vector index      {index} (float32, {settings.embed_dim} dims, cosine; non-filterable: {', '.join(NON_FILTERABLE_KEYS)})")
    print("Expected cost: storage and requests for ~210 vectors, well under $0.05 for the project.")
    if not assume_yes and input("Type 'yes' to create: ").strip() != "yes":
        sys.exit("cancelled; nothing created")
    if "bucket" in todo:
        s3v.create_vector_bucket(vectorBucketName=bucket)
    s3v.create_index(
        vectorBucketName=bucket,
        indexName=index,
        dataType="float32",
        dimension=settings.embed_dim,
        distanceMetric="cosine",
        metadataConfiguration={"nonFilterableMetadataKeys": list(NON_FILTERABLE_KEYS)},
    )
    print("created")


def check(store: VectorStore, embedder: Embedder, question: str) -> None:
    hits = store.query(embedder.embed(question, purpose="check"), top_k=3, filter={"status": {"$eq": "effective"}})
    print(f"query ({store.name}): {question}")
    for hit in hits:
        print(f"  {hit['distance']:.3f}  {hit['key']:<18} {hit['metadata']['heading_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--create", action="store_true", help="create the vector bucket and index")
    parser.add_argument("--yes", action="store_true", help="with --create: skip the confirmation prompt")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no AWS calls")
    parser.add_argument("--check", nargs="?", const="How many sampling locations are needed for a 300 kg batch?", metavar="QUESTION")
    parser.add_argument("--reindex-all", action="store_true", help="re-put every chunk (after an embedding model change)")
    args = parser.parse_args()
    s = get_settings()
    if s.vector_backend == "s3vectors" and not s.vector_bucket:
        sys.exit("VECTOR_BUCKET is empty: set it in .env")

    chunks = read_chunks(s.chunks_path)
    if not chunks:
        sys.exit("no chunks: run python chunk.py first")
    state = json.loads(s.index_state_path.read_text()) if s.index_state_path.exists() else {}
    try:
        plan = plan_changes(chunks, state, s, args.reindex_all)
    except IndexingError as e:
        sys.exit(f"index error: {e}")
    summary = (f"new {len(plan.new)}, changed {len(plan.changed)}, removed {len(plan.removed)}, "
               f"unchanged {len(plan.unchanged)} documents; put {len(plan.put)}, delete {len(plan.delete)} vectors")
    if args.dry_run:
        print("dry run: " + summary)
        return

    s3v = aws_client(s, "s3vectors") if s.vector_backend == "s3vectors" else None
    if args.create:
        if s3v is None:
            print("VECTOR_BACKEND=local: nothing to create")
        else:
            create_resources(s3v, s, args.yes)
        return
    store = make_vector_store(s, s3v)
    embedder = Embedder(aws_client(s, "bedrock-runtime"), s.embed_model_id, s.embed_dim, s.embeddings_cache_path, s.embed_log_path)
    if args.check:
        check(store, embedder, args.check)
        return

    apply_plan(plan, store, embedder)
    s.index_state_path.write_text(json.dumps(plan.new_state, indent=2) + "\n")
    build_bm25(chunks, s.bm25_path)
    print(f"{summary}\nembedding calls: {embedder.calls} (rest from cache); BM25: {len(chunks)} chunks -> {s.bm25_path}")


if __name__ == "__main__":
    main()
