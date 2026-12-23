"""Filtered hybrid RAG: metadata filter, vector + BM25 search, RRF fusion, rerank, answer.

The filter (status = effective, plus site and product when given) is applied before
ranking. This mode never asks a clarifying question: without --site or --product it
searches every effective document. Asking is graph mode's job.

    python filtered_rag.py "Which samples are taken on the granulator?" --site Nordhavn --product Gen2
    python filtered_rag.py "..." --history     # also allow retired versions
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from config import Settings, get_settings
from llm import make_bedrock_client
from retrieval import Retriever, answer_question, make_retriever, print_result, scope_filter

MODE = "filtered"


def run(question: str, *, site: str | None = None, product: str | None = None, history: bool = False,
        trial: str | None = None, retriever: Retriever, client: Any, settings: Settings) -> dict[str, Any]:
    """Answer one question in a given scope; eval.py calls this with a shared retriever and client.

    trial (CORPUS=real) narrows the search to one protocol number, as the eval's clarification reply does.
    """
    flt = scope_filter(site, product, history)
    scope = {"site": site, "product": product, "history": history, "filter": flt}
    if trial:
        flt = {"$and": [*(flt["$and"] if "$and" in flt else [flt]), {"doc_number": {"$eq": trial}}]}
        scope.update(trial=trial, filter=flt)
    return answer_question(
        mode=MODE,
        question=question,
        scope=scope,
        search=lambda: retriever.hybrid_search(question, flt),
        client=client,
        settings=settings,
    )


def main() -> None:
    s = get_settings()
    taxonomy = json.loads(s.taxonomy_path.read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--site", choices=taxonomy["sites"])
    parser.add_argument("--product", choices=taxonomy["product_generations"])
    parser.add_argument("--history", action="store_true", help="also search retired versions")
    parser.add_argument("--trial", help="CORPUS=real: search only this protocol number")
    args = parser.parse_args()
    result = run(args.question, site=args.site, product=args.product, history=args.history, trial=args.trial,
                 retriever=make_retriever(s), client=make_bedrock_client(s), settings=s)
    print_result(result)
    if result["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
