# CLAUDE.md

Guidance for Claude Code in this repo. Read README.md first: it is the design spec.

## Project

A learning and portfolio project: a mini version of Novo Nordisk's GraphRAG process assistant on AWS. It compares vector RAG, filtered hybrid RAG and guided GraphRAG on the same eval set. Results matter more than features.

## Hard rules

- Synthetic data, or public documents from ClinicalTrials.gov, FDA, ICH, DailyMed, or publicly posted university SOPs, only. Never add confidential company documents, real people's personal data, or any patient data. Keep a SOURCES.md listing the URL of every real document.
- **Ask before creating any AWS resource** (bucket, table, Lambda, Neptune cluster, IAM role). Print the resource and its expected cost first.
- **Never create** OpenSearch Serverless collections, Bedrock AgentCore runtimes, NAT gateways, or any EC2 instance larger than t3.micro / t4g.micro.
- One region only: the one in `config.py`.
- Two corpora, `CORPUS=synthetic` (default) and `CORPUS=real`, with separate docs, data, indexes, eval files, results and logs. Never mix them.
- No secrets in code or commits. Read credentials from `.env` and the AWS CLI profile. `.env` is in `.gitignore`.
- Do not change the graph schema in `schema.py` or the taxonomies in `data/<corpus>/taxonomy.json` without asking. They are the curated source of truth.

## Build order

Build and verify one step at a time. Stop after each step so I can review.

1. `docs/synthetic/` (12 to 20 synthetic SOPs: 3 sites, 2 product generations, retired versions, cross-references) and `data/synthetic/taxonomy.json`
2. `eval/synthetic_questions.jsonl` (40 questions, including 5 unanswerable and 8 that need clarification)
3. `config.py`, `schema.py`
4. `parse.py`, `tag.py`, `chunk.py` (local only, no AWS yet)
5. `index.py` (Bedrock embeddings, S3 Vectors, BM25)
6. `load_graph.py` with Neo4j first
7. `retrieval.py`, `vector_rag.py`, `filtered_rag.py`
8. `graph_rag.py` (Strands agent, guided mode)
9. `eval.py` and the first results table
10. Neptune backend, Lambda ingestion, `infra/` (optional, last)

## Code style

- Python 3.11+, type hints, small functions, standard library first.
- One script per pipeline step; each runnable on its own with `python <file>.py`.
- Shared logic lives in `retrieval.py` and `config.py`, not copied between scripts.
- Log every LLM call (model, tokens, latency) to `logs/<corpus>/*.jsonl`.
- Use structured output (JSON schema) for every LLM call that returns data.
- Prefer clear code over clever code. Comments explain why, not what.

## Testing

- `pytest` for chunking, RRF fusion, metadata filters and scope resolution. These must pass without AWS.
- Mock Bedrock in unit tests. Only `eval.py` and the `*_rag.py` scripts call real services.
- After changing retrieval, run `python eval.py` and paste the results table in the PR or commit message.

## Commands

```sh
source .venv/bin/activate
pytest -q
python run_pipeline.py --changed
python eval.py
```
