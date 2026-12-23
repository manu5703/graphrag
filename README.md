# Process-intelligence assistant on AWS (mini Novo Nordisk GraphRAG)

Turns versioned, site-specific SOPs into a curated knowledge graph plus a search index, then compares three ways of answering questions about them: plain vector RAG, metadata-filtered hybrid RAG, and guided GraphRAG that clarifies scope before it retrieves.

Inspired by Novo Nordisk's published design ([AWS ML Blog](https://aws.amazon.com/blogs/machine-learning/novo-nordisk-modernizes-manufacturing-process-documents-with-amazon-bedrock-agentcore/)). There are two corpora: fictional synthetic SOPs (the default) and public ClinicalTrials.gov protocols, listed with their URLs in SOURCES.md. Pick one with `CORPUS=synthetic` or `CORPUS=real`.

```
docs/<corpus>/ -> parse.py -> tag.py -> chunk.py -> index.py -> load_graph.py
                                                    |
          question -> vector_rag.py / filtered_rag.py / graph_rag.py -> answer + citations
                                                    |
                                       eval.py -> results/<corpus>/*.md
```

## 1. Problem and requirements

A manufacturing engineer asks "Which samples are taken on the granulator?" The correct answer depends on site, product generation, equipment and document version. Near-identical SOPs exist for every site, so plain similarity search returns a confident answer from the wrong one.

**Functional**
- Answer only from documents with status `effective`, latest version, unless history is asked for.
- If scope (site, product generation) is missing, ask one clarifying question using values that exist in the graph.
- Every answer cites document number, version and section.
- Say "not found in approved documents" instead of guessing.
- Follow cross-references ("see SOP-1042") and answer "what references this SOP?"

**Non-functional**
- Under 10 s per answer on a laptop plus Bedrock.
- Total AWS spend under $20 for the whole project (free tier and new-account credits).
- Every answer logs the exact chunks and versions used (audit trail).
- Re-ingesting a changed document updates only that document.

**Out of scope:** real company data, PHI, user accounts, a web UI.

## 2. Architecture

| Layer | Component | AWS service (local fallback) |
| --- | --- | --- |
| Storage | Raw and parsed documents | Amazon S3 |
| Ingestion | Parse, tag, chunk, embed on upload | AWS Lambda on S3 events (or run scripts locally) |
| Metadata | Document registry: number, version, status, site, product, process node | Amazon DynamoDB |
| Embeddings | Chunk and query vectors | Amazon Bedrock, Titan Text Embeddings V2 |
| Vector index | Semantic search with metadata filters | Amazon S3 Vectors (or a local exact-search store, `VECTOR_BACKEND=local`) |
| Lexical index | BM25 over the same chunks | `rank_bm25` in Python (OpenSearch Serverless is skipped for cost) |
| Graph | Process tree, entities, document links | Amazon Neptune, openCypher (or Neo4j Desktop) |
| Reranker | Cross-encoder over fused candidates | Amazon Bedrock Rerank, Cohere Rerank 3.5 (or local `bge-reranker`) |
| LLM | Scope check, clarifying question, answer | Amazon Bedrock, a small Claude or Nova model |
| Agent | Tool calling and guided mode | Strands Agents SDK, run locally |
| Observability | Traces, latency, token cost | Amazon CloudWatch Logs + local `logs/<corpus>/*.jsonl` |

### Data model

**Two-layer taxonomy (fixed, curated, not LLM-invented):**
1. Process tree, 3 levels: `Area -> Process -> Step` (e.g. `Tablet -> Granulation -> Wet granulation`). Each document attaches to its lowest applicable node.
2. Domain entities: `Site`, `ProductGeneration`, `Equipment`, `ProcessStep`.

**Graph**

```
(:Document {doc_id, doc_number, title, version, status, effective_date, indexed})   // doc_id = "SOP-1042@3", one node per version
(:ProcessNode {id, name, level})
(:Site {name}) (:ProductGeneration {name}) (:Equipment {id, name})

(Document)-[:BELONGS_TO]->(ProcessNode)
(ProcessNode)-[:CHILD_OF]->(ProcessNode)
(Document)-[:APPLIES_TO_SITE]->(Site)
(Document)-[:APPLIES_TO_PRODUCT]->(ProductGeneration)
(Document)-[:USES_EQUIPMENT]->(Equipment)
(Document)-[:REFERENCES {ref_number}]->(Document)   // points at the latest version of the cited number
(Document)-[:SUPERSEDES]->(Document)
```

**Bridge:** every chunk in S3 Vectors and BM25 carries `doc_id` (`doc_number@version`), which is also the graph node key, plus `doc_number` and `version`. A search hit maps straight to its graph node with no fuzzy matching. The key includes the version because `SUPERSEDES` links two versions of the same document number.

## 3. Key design decisions

| Decision | Choice | Why | Trade-off |
| --- | --- | --- | --- |
| Graph construction | Fixed schema in `schema.py`; LLM only tags documents with values from the taxonomy | Auditable, low noise (Novo's lesson from open-ended extraction) | New entity types need a human to add them |
| Chunking | One chunk per numbered SOP section (`## 5.2 ...`), heading path prepended; tables kept whole | Steps stay with their warnings and parameters | Very long sections may exceed chunk size; split them with parent-child |
| Retrieval order | Scope first (graph), then hybrid search inside the scope | Near-duplicate passages across sites | Needs good metadata on every document |
| Hybrid search | Vector + BM25 fused with reciprocal rank fusion (k=60) | BM25 catches doc numbers and equipment codes | Two indexes to keep in sync |
| Vector store | S3 Vectors instead of OpenSearch Serverless | Near-zero idle cost | No built-in BM25, higher query latency |
| Version control | Filter `status = effective` at query time, not only at ingestion | Retired docs must never answer | Slightly more complex queries |
| Grounding | Clarifying options and citations must come from tool results | Prevents invented sites or documents | Agent must call tools before answering |

## 4. Files

| File | Purpose |
| --- | --- |
| `docs/synthetic/` | Synthetic SOPs: 3 sites, 2 product generations, some with retired versions and cross-references. Front matter holds doc number, version, status |
| `data/synthetic/taxonomy.json` | The curated process tree and allowed entity values |
| `eval/synthetic_questions.jsonl` | 40 test questions with expected doc numbers, version and whether clarification is required |
| `config.py` | AWS region, model IDs, bucket and index names, graph backend (`neptune` or `neo4j`) |
| `schema.py` | Allowed node labels, properties and relationships |
| `parse.py` | Reads Markdown or PDF, keeps headings and tables, uploads to S3 |
| `tag.py` | Validates front matter, asks the LLM to place each doc in the taxonomy (constrained to allowed values), writes DynamoDB registry |
| `chunk.py` | Splits on numbered section headings, prepends `doc_number > section path`, attaches metadata |
| `index.py` | Embeds chunks with Titan, writes S3 Vectors with filterable metadata, builds the BM25 index (`data/<corpus>/bm25.pkl`). Re-indexes only changed documents (content hash) |
| `load_graph.py` | Loads documents, taxonomy and relationships into Neptune or Neo4j |
| `retrieval.py` | Shared: vector search, BM25, RRF fusion, rerank, graph expansion |
| `vector_rag.py` | Baseline: top-k similar chunks, no filters |
| `filtered_rag.py` | Metadata filter (site, product, effective) + hybrid search + rerank |
| `graph_rag.py` | Agent with guided mode: scope check, clarifying question, graph-scoped hybrid search, expansion along `REFERENCES`, rerank, cited answer |
| `eval.py` | Runs all three modes on `eval/<corpus>_questions.jsonl`, writes `results/<corpus>/<date>.md` |
| `run_pipeline.py` | Runs parse, tag, chunk, index and load in one go |
| `infra/` | Optional CDK or CloudFormation for the S3 bucket, DynamoDB table, Lambda trigger |

## 5. Setup

Needs Python 3.11+, an AWS account (Free Plan is fine), and AWS CLI configured. Graph: Neptune (free trial, 30 days from cluster creation) or Neo4j locally (5.x, or the calendar-versioned 2025+ releases; this project uses 2026.11 from Homebrew: `brew install neo4j`, then `neo4j start`).

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # boto3, strands-agents, rank_bm25, neo4j, pyyaml, pymupdf
aws configure                       # region us-east-1 unless config.py says otherwise
cp .env.example .env                # bucket name, vector index name, graph backend and credentials
```

In the Bedrock console, enable access to the embedding, rerank and chat models named in `config.py`.

**Neptune note:** Neptune runs inside a VPC. To reach it from a laptop, use an SSM port-forward through a small EC2 instance, or develop with `GRAPH_BACKEND=neo4j` and switch to Neptune for the final runs. Both use openCypher, so queries are shared.

## 6. Run

```sh
python run_pipeline.py              # every step, end to end
python run_pipeline.py --changed    # only documents whose content hash changed
python run_pipeline.py --wipe       # clear graph, vectors and registry first

python vector_rag.py   "Which samples are taken on the granulator?"
python filtered_rag.py "Which samples are taken on the granulator?" --site Nordhavn --product Gen2
python graph_rag.py    "Which samples are taken on the granulator?"   # asks for site and product first

python graph_rag.py "Which documents reference SOP-1042?"
python eval.py                      # compares all three modes

CORPUS=real python parse.py         # any step, on the real-protocol corpus instead (default: synthetic)
python fetch_real.py                # download the real-corpus PDFs listed in SOURCES.md and check their hashes
CORPUS=real python parse.py --score # cover-metadata accuracy (doc number, version, date) against hand labels
CORPUS=real python graph_rag.py "How long is the screening window?"   # asks which trial (two Gilead protocols)
CORPUS=real python graph_rag.py "How long is the screening window?" --trial GS-US-342-1522
```

## 7. Evaluation

`eval.py` scores every mode on the same questions:

| Metric | Meaning |
| --- | --- |
| Source recall@5 | Expected doc number is in the top 5 chunks |
| Scope compliance | No cited chunk comes from the wrong site or product |
| Version correctness | Only effective, latest versions are cited |
| Clarification accuracy | Asks when scope is missing; does not ask when it is given |
| Citation accuracy | Every cited section actually contains the stated fact |
| Requirement strength | "must", "should", "may" are preserved in the answer |
| Refusal on unknowns | Says "not found" for the 5 unanswerable questions |
| Latency p50 / p95, cost per answer | From logs |

Results go into `results/<corpus>/` as a table, one row per mode. Change one thing at a time (chunking, filters, reranker, graph expansion) and re-run.

## 8. Guardrails and observability

- Answers use only `status = effective` documents; drafts and history only on explicit request.
- Clarifying options are read from the graph; the model may not invent values.
- Each answer logs question, scope, retrieved chunk IDs, doc versions, model, tokens and latency to `logs/<corpus>/answers.jsonl` and CloudWatch.
- No personal data is ever placed in `docs/`. Real documents are public protocols listed in SOURCES.md.

## 9. Cost control

- Set an AWS Budget alert at $5 before the first run.
- Use one region. Delete the Neptune cluster after the trial; export the graph first with `load_graph.py --export`.
- OpenSearch Serverless and Bedrock AgentCore are intentionally not used; they bill while idle.

## 10. Known limits

- Loading adds and updates. Deleting a document requires `run_pipeline.py --delete SOP-1234`, which removes its chunks, vectors and graph node.
- Hybrid search (vector + BM25 with RRF) is done in Python, so it works the same with the local vector store. S3 Vectors now also offers built-in full-text and hybrid queries; comparing the two is a possible extra eval row.
- The corpus is small and synthetic, so results show relative differences between modes, not production accuracy.
