"""Shared retrieval code for indexing, the three RAG modes and the eval.

Two vector stores share one interface (put, delete, query):
  LocalVectorStore   vectors in data/vector_store.json, exact cosine search in Python
  S3VectorsStore     Amazon S3 Vectors
Both take the same metadata filter syntax, so the RAG scripts don't care which is used.

Search:   vector_search, BM25Index, rrf_fuse, rerank -> Retriever.hybrid_search
Answer:   generate_answer (one structured LLM call; citations limited to retrieved chunks)
Audit:    answer_question logs every answer to logs/answers.jsonl
Graph:    the openCypher queries at the end (scope options, references, supersedes)
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from config import Settings, aws_client
from llm import LLMError, log_call, structured_call_with_usage

TOKEN = re.compile(r"[a-z]+(?:-[a-z]*\d+[a-z]*)+|\d+(?:\.\d+)*|[a-z]+")
NOT_FOUND = "Not found in approved documents."


class EmbeddingError(RuntimeError):
    pass


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep codes whole: 'sop-1042', 'hsg-200', '5.2', '0.5'."""
    return TOKEN.findall(text.lower())


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Embedder:
    """Titan Text Embeddings V2 with a local cache and a log line per call.

    Indexing and querying share it, so both embed text the same way, and repeated
    eval questions come from the cache instead of costing a call.
    """

    def __init__(self, client: Any, model_id: str, dim: int, cache_path: Path, log_path: Path) -> None:
        self.client = client
        self.model_id = model_id
        self.dim = dim
        self.cache_path = cache_path
        self.log_path = log_path
        self.calls = 0
        self.cache: dict[str, list[float]] = {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row["embedding"]

    def _key(self, text: str) -> str:
        return f"{self.model_id}|{self.dim}|{sha256(text)}"

    def embed(self, text: str, purpose: str = "embed") -> list[float]:
        key = self._key(text)
        if key in self.cache:
            return self.cache[key]
        started = time.perf_counter()
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps({"inputText": text, "dimensions": self.dim, "normalize": True}),
        )
        payload = json.loads(response["body"].read())
        embedding = payload["embedding"]
        if len(embedding) != self.dim:
            raise EmbeddingError(f"embedding has {len(embedding)} dimensions, expected {self.dim}")
        self.calls += 1
        log_call(self.log_path, {
            "ts": datetime.now(timezone.utc).isoformat(),
            "purpose": purpose,
            "model": self.model_id,
            "input_tokens": payload.get("inputTextTokenCount"),
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "ok": True,
        })
        self.cache[key] = embedding
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"key": key, "embedding": embedding}) + "\n")
        return embedding



class VectorStore(Protocol):
    name: str

    def put(self, records: list[dict[str, Any]]) -> None: ...

    def delete(self, keys: list[str]) -> None: ...

    def query(self, vector: list[float], top_k: int, filter: dict[str, Any] | None = None) -> list[dict[str, Any]]: ...


class FilterError(ValueError):
    pass


def _matches_value(actual: Any, op: str, expected: Any) -> bool:
    # A list-valued field (sites, products) matches when any element matches.
    values = actual if isinstance(actual, list) else [actual]
    if op == "$eq":
        return expected in values
    if op == "$ne":
        return expected not in values
    if op == "$in":
        return any(v in expected for v in values)
    if op == "$nin":
        return not any(v in expected for v in values)
    if op in ("$gt", "$gte", "$lt", "$lte"):
        if isinstance(actual, list):
            raise FilterError(f"{op} on a list field")
        return {"$gt": actual > expected, "$gte": actual >= expected, "$lt": actual < expected, "$lte": actual <= expected}[op]
    raise FilterError(f"unsupported operator {op}")


def matches(metadata: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    """Evaluate an S3 Vectors-style filter ($and/$or, $eq/$ne/$in/$nin/$exists, ranges)."""
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(matches(metadata, c) for c in cond):
                return False
        elif key == "$or":
            if not any(matches(metadata, c) for c in cond):
                return False
        elif key.startswith("$"):
            raise FilterError(f"unsupported operator {key}")
        else:
            ops = cond if isinstance(cond, dict) else {"$eq": cond}  # {"status": "effective"} means $eq
            for op, expected in ops.items():
                if op == "$exists":
                    if (key in metadata) != bool(expected):
                        return False
                elif key not in metadata or not _matches_value(metadata[key], op, expected):
                    return False
    return True


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1.0 - (dot / norm if norm else 0.0)


class LocalVectorStore:
    """Exact search over a few hundred vectors; filters apply before ranking, like S3 Vectors' ENHANCED mode."""

    name = "local"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: dict[str, dict[str, Any]] = json.loads(path.read_text()) if path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.records))
        tmp.replace(self.path)

    def put(self, records: list[dict[str, Any]]) -> None:
        for r in records:
            self.records[r["key"]] = {"vector": r["data"]["float32"], "metadata": r["metadata"]}
        self._save()

    def delete(self, keys: list[str]) -> None:
        for k in keys:
            self.records.pop(k, None)
        self._save()

    def query(self, vector: list[float], top_k: int, filter: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        hits = [
            {"key": k, "distance": cosine_distance(vector, r["vector"]), "metadata": r["metadata"]}
            for k, r in self.records.items()
            if matches(r["metadata"], filter)
        ]
        return sorted(hits, key=lambda h: (h["distance"], h["key"]))[:top_k]


class S3VectorsStore:
    name = "s3vectors"
    PUT_BATCH = 100  # well under the API maximum; large requests can be rejected for capacity
    DELETE_BATCH = 500

    def __init__(self, client: Any, bucket: str, index: str) -> None:
        self.client = client
        self.target = {"vectorBucketName": bucket, "indexName": index}

    def put(self, records: list[dict[str, Any]]) -> None:
        for i in range(0, len(records), self.PUT_BATCH):
            self.client.put_vectors(**self.target, vectors=records[i : i + self.PUT_BATCH])

    def delete(self, keys: list[str]) -> None:
        for i in range(0, len(keys), self.DELETE_BATCH):
            self.client.delete_vectors(**self.target, keys=keys[i : i + self.DELETE_BATCH])

    def query(self, vector: list[float], top_k: int, filter: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"topK": top_k, "queryVector": {"float32": vector}, "returnMetadata": True, "returnDistance": True}
        if filter:
            kwargs["filter"] = filter
        response = self.client.query_vectors(**self.target, **kwargs)
        return [{"key": v["key"], "distance": v["distance"], "metadata": v.get("metadata", {})} for v in response["vectors"]]


def make_vector_store(settings: Settings, s3vectors_client: Any | None = None) -> VectorStore:
    if settings.vector_backend == "local":
        return LocalVectorStore(settings.vector_store_path)
    if not settings.vector_bucket:
        raise ValueError("VECTOR_BUCKET is empty: set it in .env")
    if s3vectors_client is None:
        raise ValueError("s3vectors backend needs a client")
    return S3VectorsStore(s3vectors_client, settings.vector_bucket, settings.vector_index)


# ---------- search: scope filter, vector, BM25, RRF fusion, rerank ----------


def scope_filter(site: str | None = None, product: str | None = None, history: bool = False) -> dict[str, Any]:
    """The metadata filter for a scope.

    It is applied before ranking, so the top k is never spent on out-of-scope chunks.
    history=True also allows retired versions; drafts are never in scope here.
    """
    status = {"$in": ["effective", "retired"]} if history else {"$eq": "effective"}
    conds: list[dict[str, Any]] = [{"status": status}]
    if site:
        conds.append({"sites": {"$eq": site}})
    if product:
        conds.append({"products": {"$eq": product}})
    return conds[0] if len(conds) == 1 else {"$and": conds}


@dataclass
class Candidate:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    # Every stage adds its own score, so the answer log shows why a chunk won.
    scores: dict[str, float] = field(default_factory=dict)

    def log_entry(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.metadata.get("doc_id"),
            "version": self.metadata.get("version"),
            "status": self.metadata.get("status"),
            "scores": {k: round(v, 4) if isinstance(v, float) else v for k, v in self.scores.items()},
        }


def vector_search(store: VectorStore, embedder: Embedder, question: str, top_k: int,
                  flt: dict[str, Any] | None = None) -> list[Candidate]:
    hits = store.query(embedder.embed(question, purpose="query"), top_k, flt)
    out = []
    for rank, hit in enumerate(hits, 1):
        meta = dict(hit["metadata"])
        text = meta.pop("text", "")
        meta["chunk_id"] = hit["key"]
        out.append(Candidate(hit["key"], text, meta, {"vector_rank": rank, "vector_distance": hit["distance"]}))
    return out


class BM25Index:
    """Keyword search over every chunk, built from the plain lists index.py writes."""

    def __init__(self, chunk_ids: list[str], tokens: list[list[str]], texts: list[str],
                 metadata: list[dict[str, Any]]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunk_ids, self.texts, self.metadata = chunk_ids, texts, metadata
        self.model = BM25Okapi(tokens)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python index.py")
        data = pickle.loads(path.read_bytes())
        return cls(data["chunk_ids"], data["tokens"], data["texts"], data["metadata"])

    def chunk(self, chunk_id: str) -> Candidate | None:
        """Look up one chunk by ID (graph mode fetches referenced sections this way)."""
        if not hasattr(self, "_pos"):
            self._pos = {cid: i for i, cid in enumerate(self.chunk_ids)}
        i = self._pos.get(chunk_id)
        return None if i is None else Candidate(chunk_id, self.texts[i], self.metadata[i])

    def doc_ids(self, doc_number: str) -> dict[str, str]:
        """doc_id -> status for every version of a document number that has chunks."""
        return {m["doc_id"]: m["status"] for m in self.metadata if m["doc_number"] == doc_number}

    def search(self, question: str, top_k: int, flt: dict[str, Any] | None = None) -> list[Candidate]:
        # IDF comes from the whole corpus; the filter only decides who may be ranked,
        # so a narrow scope still returns a full top k.
        scores = self.model.get_scores(tokenize(question))
        hits = sorted(
            ((float(score), i) for i, score in enumerate(scores) if score > 0 and matches(self.metadata[i], flt)),
            key=lambda h: (-h[0], self.chunk_ids[h[1]]),
        )
        return [
            Candidate(self.chunk_ids[i], self.texts[i], self.metadata[i], {"bm25_rank": rank, "bm25_score": score})
            for rank, (score, i) in enumerate(hits[:top_k], 1)
        ]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank). Ties break on chunk ID for stable runs."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Reranker(Protocol):
    name: str

    def score(self, question: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A local cross-encoder (bge-reranker-base by default). The model loads once, when created."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # heavy import, only when reranking is on
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        self.name = model_name
        try:
            # Use the cached copy without asking the Hub for updates on every run.
            self.model = CrossEncoder(model_name, local_files_only=True)
        except OSError:
            self.model = CrossEncoder(model_name)  # first run: download once to ~/.cache/huggingface

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(question, t) for t in texts], show_progress_bar=False)]


def make_reranker(settings: Settings) -> Reranker | None:
    if settings.rerank_backend == "none":
        return None
    if settings.rerank_backend == "bedrock":
        raise ValueError(
            "RERANK_BACKEND=bedrock uses Cohere Rerank, a Marketplace model this Free Plan account can't call; "
            "set RERANK_BACKEND=local or none"
        )
    return CrossEncoderReranker(settings.local_rerank_model)


@dataclass
class Retriever:
    store: VectorStore
    embedder: Embedder
    bm25: BM25Index | None = None
    reranker: Reranker | None = None
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60

    def vector_search(self, question: str, flt: dict[str, Any] | None = None) -> list[Candidate]:
        return vector_search(self.store, self.embedder, question, self.top_k, flt)

    def hybrid_search(self, question: str, flt: dict[str, Any] | None = None) -> list[Candidate]:
        """Vector top N + BM25 top N -> RRF -> rerank (if on) -> top k."""
        if self.bm25 is None:
            raise ValueError("hybrid search needs a BM25 index")
        vec = vector_search(self.store, self.embedder, question, self.candidates, flt)
        lex = self.bm25.search(question, self.candidates, flt)
        by_id: dict[str, Candidate] = {}
        for c in vec + lex:
            if c.chunk_id in by_id:
                by_id[c.chunk_id].scores.update(c.scores)
            else:
                by_id[c.chunk_id] = c
        fused = rrf_fuse([[c.chunk_id for c in vec], [c.chunk_id for c in lex]], self.rrf_k)
        pool = []
        for rank, (chunk_id, score) in enumerate(fused[: self.candidates], 1):
            by_id[chunk_id].scores.update(rrf_rank=rank, rrf_score=score)
            pool.append(by_id[chunk_id])
        if self.reranker is not None:
            for c, s in zip(pool, self.reranker.score(question, [c.text for c in pool]), strict=True):
                c.scores["rerank_score"] = s
            pool.sort(key=lambda c: (-c.scores["rerank_score"], c.scores["rrf_rank"]))
        return pool[: self.top_k]


def make_retriever(settings: Settings, *, hybrid: bool = True) -> Retriever:
    s3v = aws_client(settings, "s3vectors") if settings.vector_backend == "s3vectors" else None
    embedder = Embedder(aws_client(settings, "bedrock-runtime"), settings.embed_model_id, settings.embed_dim,
                        settings.embeddings_cache_path, settings.embed_log_path)
    return Retriever(
        store=make_vector_store(settings, s3v),
        embedder=embedder,
        bm25=BM25Index.load(settings.bm25_path) if hybrid else None,
        reranker=make_reranker(settings) if hybrid else None,
        top_k=settings.top_k,
        candidates=settings.candidates,
        rrf_k=settings.rrf_k,
    )


# ---------- answer generation and the audit log ----------

ANSWER_SYSTEM = """You answer questions about manufacturing SOPs using only the excerpts provided.

Rules:
- Use only facts stated in the excerpts. Do not use outside knowledge.
- Give every value the excerpts state for what is asked: amounts, frequencies, locations, limits, times. When the answer is in a table, give each relevant row with all its columns (for example "LOD every 30 min, 10 g, at the granulator outlet"). Copy numbers and units exactly as written.
- Keep the requirement word of the excerpt in your sentence: "must", "must not", "should" or "may", exactly as written. Do not replace it with "can", "may not", "needs to", "is" or "are". For example, write "wet massing may be extended by up to 2 minutes", not "can be extended", and "the weight must be within ±0.5 %", not "the tolerance is ±0.5 %".
- Cite the chunk_id of every excerpt your answer uses, and only those.
- Yes/no questions ("Does X use A instead of B?"): first check what the excerpts require. If they require B, the answer is "No", followed by what they require. Absence of A from approved documents is itself the answer, so found = true. After "Yes" or "No", use the excerpt's requirement word, not the question's: for "May plastic scoops be used?" write "No. Plastic scoops must not be used", if the excerpt says "must not".
- If the excerpts do not answer the question, set found to false and leave citations empty. Do not guess, and do not answer from an excerpt about a different site, product generation or piece of equipment than the question asks about.
- Be complete but concise: no introduction, no repeating the question, a few sentences or a short list."""


# The real corpus: the same rules, with its domain named and its scope dimensions (a trial and a
# protocol version, not a site or product generation). Built from ANSWER_SYSTEM so the rules can't drift.
_REAL_WORDING = {
    "You answer questions about manufacturing SOPs": "You answer questions about clinical trial protocols",
    'a different site, product generation or piece of equipment': "a different trial or protocol version",
    '(for example "LOD every 30 min, 10 g, at the granulator outlet")': '(for example "Week 4: HbA1c, fasting glucose, vital signs")',
    # On the first real eval, graph mode set found = true and then explained that the value was
    # missing ("not specified in the excerpts"), three unanswerable questions out of five.
    "set found to false and leave citations empty.":
        "set found to false and leave citations empty. This includes a question about a specific value, dose, "
        "limit or schedule that the excerpts never give: do not write an answer that explains what the excerpts "
        "lack or describes related text instead.",
}


def answer_system(corpus: str) -> str:
    if corpus == "synthetic":
        return ANSWER_SYSTEM
    text = ANSWER_SYSTEM
    for old, new in _REAL_WORDING.items():
        assert old in text, old  # ANSWER_SYSTEM changed: update _REAL_WORDING too
        text = text.replace(old, new)
    return text


# ---------- requirement words: the excerpt's, not the model's ----------

# Longest first, so "must not" is found before "must".
MODALS = ("must not", "should not", "may not", "will not", "must", "should", "may", "will")
MODAL_RE = re.compile(r"\b(" + "|".join(m.replace(" ", r"\s+") for m in MODALS) + r")\b", re.I)
# Skipped to find the verb a requirement word governs: "should be permanently discontinued" -> "discontinued".
_AUX = frozenset("be been have also only immediately always never then first still permanently".split())
_STOP = frozenset("the a an of to in on at for and or by with from as is are be been that this which who any if "
                  "than then their they it its all during must should may will not".split())
MIN_OVERLAP = 0.6


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in _STOP}


def _sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.;:!?])\s+|\n+", text) if p.strip()]


def _modals(sentence: str) -> list[tuple[re.Match[str], str, str]]:
    """(match, requirement word, the verb it governs): "should be discontinued" -> ("should", "discontinued")."""
    out = []
    for m in MODAL_RE.finditer(sentence):
        following = re.findall(r"[a-z]+", sentence[m.end():].lower())[:4]
        verb = next((w for w in following if w not in _AUX), None)
        if verb:  # "will be recommended to undergo" governs "recommended", not "undergo"
            out.append((m, re.sub(r"\s+", " ", m.group(1).lower()), verb))
    return out


def align_requirement_words(answer: str, sources: list[str]) -> tuple[str, list[dict[str, str]]]:
    """Give each requirement word in the answer the word the cited excerpt uses for the same rule.

    The prompt asks for the excerpt's word, but on the real eval every mode wrote "must" where the
    protocol says "should be discontinued", and a prompt rule did not change that. A word is replaced
    only if one cited sentence shares at least 60% of the answer sentence's content words and uses a
    different requirement word for the same verb ("must be stored" vs "should be stored"). Anything
    less certain is left alone: "may have" is not matched to "will be enrolled" in the same sentence.
    """
    cited = [(sent, _words(sent), _modals(sent)) for src in sources for sent in _sentences(src)]
    cited = [c for c in cited if c[2]]
    fixes: list[dict[str, str]] = []
    fixed = answer
    for sent in _sentences(answer) if cited else []:
        words = _words(sent)
        if not words:
            continue
        new_sent = sent
        for m, said, verb in reversed(_modals(sent)):  # right to left keeps earlier offsets valid
            matches = [c for c in cited if len(words & c[1]) / len(words) >= MIN_OVERLAP
                       and any(v == verb for _, _, v in c[2])]
            if not matches:
                continue
            best = max(matches, key=lambda c: len(words & c[1]))
            source_word = next(w for _, w, v in best[2] if v == verb)
            if source_word == said:
                continue
            word = source_word if m.group(1)[0].islower() else source_word.capitalize()
            new_sent = new_sent[:m.start(1)] + word + new_sent[m.end(1):]
            fixes.append({"from": said, "to": source_word, "verb": verb, "sentence": best[0][:200]})
        if new_sent != sent:
            fixed = fixed.replace(sent, new_sent, 1)
    return fixed, fixes


def answer_schema(chunk_ids: list[str]) -> dict[str, Any]:
    # The enum means the model can only cite chunks it was actually given.
    return {
        "type": "object",
        "properties": {
            "found": {"type": "boolean", "description": "true only if the excerpts answer the question"},
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string", "enum": chunk_ids}, "uniqueItems": True},
        },
        "required": ["found", "answer", "citations"],
        "additionalProperties": False,
    }


def format_excerpts(hits: list[Candidate]) -> str:
    return "\n\n".join(f'<excerpt chunk_id="{c.chunk_id}">\n{c.text}\n</excerpt>' for c in hits)


def citation(c: Candidate) -> dict[str, Any]:
    """Document, version and section come from metadata, never from the model's text."""
    m = c.metadata
    return {
        "chunk_id": c.chunk_id,
        "doc_number": m["doc_number"],
        "version": m["version"],
        "section": m["section"],
        "status": m["status"],
        "label": f"{m['doc_number']} v{m['version']} §{m['section']}",
    }


def generate_answer(client: Any, settings: Settings, question: str, hits: list[Candidate],
                    purpose: str = "answer") -> dict[str, Any]:
    if not hits:  # nothing in scope: no call needed
        return {"found": False, "answer": NOT_FOUND, "citations": [], "dropped_citations": [], "usage": None}
    data, record = structured_call_with_usage(
        client,
        model=settings.llm_model_id,
        system=answer_system(settings.corpus),
        user=f"Question: {question}\n\nExcerpts:\n{format_excerpts(hits)}",
        schema=answer_schema([c.chunk_id for c in hits]),
        max_tokens=settings.llm_max_tokens,
        purpose=purpose,
        log_path=settings.llm_log_path,
        tool_name="give_answer",
        tool_description="Give the answer to the question, with the chunk_ids of the excerpts it uses.",
    )
    known = {c.chunk_id: c for c in hits}
    raw = [c for c in data.get("citations", []) if isinstance(c, str)]
    # The schema enum should prevent unknown IDs; drop any the model sends anyway and record them.
    cited = list(dict.fromkeys(c for c in raw if c in known))
    # An answer that cites nothing is not grounded in the excerpts: treat it as not found.
    found = bool(data.get("found")) and bool(cited)
    usage = {k: record.get(k) for k in ("model", "input_tokens", "output_tokens", "latency_ms")}
    answer, fixes = str(data.get("answer", "")).strip(), []
    if found:
        answer, fixes = align_requirement_words(answer, [known[c].text for c in cited])
    return {
        "found": found,
        "answer": answer if found else NOT_FOUND,
        **({"requirement_word_fixes": fixes} if fixes else {}),
        "citations": [citation(known[c]) for c in cited] if found else [],
        "dropped_citations": [c for c in raw if c not in known],
        "usage": usage,
    }


def answer_question(*, mode: str, question: str, scope: dict[str, Any], search: Any, client: Any,
                    settings: Settings, log_path: Path | None = None, extra: dict[str, Any] | None = None,
                    started: float | None = None) -> dict[str, Any]:
    """Search, answer and append one audit line to logs/answers.jsonl.

    `search` is a no-arg callable returning candidates. `extra` adds mode-specific log fields;
    `started` (a perf_counter value) counts work done before the search, such as a scope check.
    """
    had_pre_work = started is not None
    search_start = time.perf_counter()
    started = search_start if started is None else started
    hits = search()
    searched = time.perf_counter()
    result: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "status": "answer",
        "question": question,
        "scope": scope,
        "retrieved": [c.log_entry() for c in hits],
        **(extra or {}),
    }
    try:
        result.update(generate_answer(client, settings, question, hits, purpose=f"answer:{mode}"), error=None)
    except LLMError as e:
        result.update(found=None, answer=None, citations=[], dropped_citations=[], usage=None, error=str(e))
    done = time.perf_counter()
    result["latency_ms"] = {
        **({"scope": round((search_start - started) * 1000)} if had_pre_work else {}),
        "retrieve": round((searched - search_start) * 1000),
        "generate": round((done - searched) * 1000),
        "total": round((done - started) * 1000),
    }
    log_call(log_path or settings.answers_log_path, result)
    return result


def print_result(result: dict[str, Any]) -> None:
    if result["error"]:
        print(f"error: {result['error']}")
    else:
        print(result["answer"])
    if result["citations"]:
        print("\nCitations:")
        for c in result["citations"]:
            print(f"  {c['label']:<18} ({c['status']})")
    if result["retrieved"]:
        print("\nRetrieved: " + ", ".join(f"{r['chunk_id']} ({r['status']})" for r in result["retrieved"]))
    ms = result["latency_ms"]
    parts = ", ".join(f"{k} {v}" for k, v in ms.items() if k != "total")
    print(f"Latency: {ms['total']} ms" + (f" ({parts})" if parts else ""))


# ---------- graph queries (shared by graph_rag.py and the eval) ----------
# Plain openCypher with parameters, so the same text runs on Neo4j and Neptune.
# Every labelled node pattern carries corpus: $corpus; load_graph.CorpusGraph supplies
# the value and refuses queries without it, so a corpus never sees the other's nodes.

# Effective documents at a process step, narrowed by whichever of site, product and
# equipment are given (a NULL parameter means "any").
_IN_SCOPE = """
MATCH (d:Document {corpus: $corpus, status: 'effective'})-[:BELONGS_TO]->(:ProcessNode {corpus: $corpus, id: $node})
WHERE ($site IS NULL OR (d)-[:APPLIES_TO_SITE]->(:Site {corpus: $corpus, name: $site}))
  AND ($product IS NULL OR (d)-[:APPLIES_TO_PRODUCT]->(:ProductGeneration {corpus: $corpus, name: $product}))
  AND ($equipment IS NULL OR (d)-[:USES_EQUIPMENT]->(:Equipment {corpus: $corpus, id: $equipment}))
"""

SCOPE_OPTIONS = _IN_SCOPE + """
MATCH (d)-[:APPLIES_TO_SITE]->(s:Site {corpus: $corpus}), (d)-[:APPLIES_TO_PRODUCT]->(p:ProductGeneration {corpus: $corpus})
RETURN collect(DISTINCT s.name) AS sites, collect(DISTINCT p.name) AS products
"""

DOCS_IN_SCOPE = _IN_SCOPE + """
OPTIONAL MATCH (d)-[:REFERENCES]->(r:Document {corpus: $corpus, status: 'effective'})
RETURN d.doc_id AS doc_id, collect(DISTINCT r.doc_id) AS refs ORDER BY doc_id
"""

REFERENCED_BY = """
MATCH (src:Document {corpus: $corpus, status: 'effective'})-[:REFERENCES {ref_number: $number}]->(:Document {corpus: $corpus})
RETURN DISTINCT src.doc_id AS doc_id ORDER BY doc_id
"""

REFERS_TO = """
MATCH (:Document {corpus: $corpus, doc_id: $doc_id})-[r:REFERENCES]->(t:Document {corpus: $corpus})
RETURN r.ref_number AS ref_number, t.doc_id AS doc_id ORDER BY ref_number
"""

SUPERSEDED_BY = """
MATCH (new:Document {corpus: $corpus})-[:SUPERSEDES]->(old:Document {corpus: $corpus, doc_number: $number})
RETURN new.doc_id AS doc_id ORDER BY doc_id
"""


def _scope_params(node: str, site: str | None, product: str | None, equipment: str | None) -> dict[str, Any]:
    return {"node": node, "site": site, "product": product, "equipment": equipment}


def scope_options(graph: Any, process_node: str, site: str | None = None, product: str | None = None,
                  equipment: str | None = None) -> dict[str, list[str]]:
    """Sites and products that effective documents at a process step actually cover.

    Clarifying questions offer only these values, so the agent can't invent a site.
    """
    rows = graph.run(SCOPE_OPTIONS, _scope_params(process_node, site, product, equipment))
    row = rows[0] if rows else {"sites": [], "products": []}
    return {"sites": sorted(row["sites"]), "products": sorted(row["products"])}


def docs_in_scope(graph: Any, process_node: str, site: str | None = None, product: str | None = None,
                  equipment: str | None = None) -> dict[str, list[str]]:
    """Effective doc_ids in scope at a process step, each with the effective doc_ids it references."""
    rows = graph.run(DOCS_IN_SCOPE, _scope_params(process_node, site, product, equipment))
    return {r["doc_id"]: sorted(r["refs"]) for r in rows}


def referenced_by(graph: Any, doc_number: str) -> list[str]:
    return [r["doc_id"] for r in graph.run(REFERENCED_BY, {"number": doc_number})]


def refers_to(graph: Any, doc_id: str) -> list[dict[str, str]]:
    return graph.run(REFERS_TO, {"doc_id": doc_id})


def superseded_by(graph: Any, doc_number: str) -> list[str]:
    return [r["doc_id"] for r in graph.run(SUPERSEDED_BY, {"number": doc_number})]
