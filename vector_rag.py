"""Baseline RAG: embed the question, take the most similar chunks, answer from them.

No filters at all, so retired versions, the draft and other sites' SOPs can all come
back. That is the point: this is the baseline the other two modes are measured against.

    python vector_rag.py "Which samples are taken on the granulator?"
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from config import Settings, get_settings
from llm import make_bedrock_client
from retrieval import Retriever, answer_question, make_retriever, print_result

MODE = "vector"


def run(question: str, *, retriever: Retriever, client: Any, settings: Settings) -> dict[str, Any]:
    """Answer one question; eval.py calls this with a shared retriever and client."""
    return answer_question(
        mode=MODE,
        question=question,
        scope={"site": None, "product": None, "history": False, "filter": None},
        search=lambda: retriever.vector_search(question),
        client=client,
        settings=settings,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    args = parser.parse_args()
    s = get_settings()
    result = run(args.question, retriever=make_retriever(s, hybrid=False), client=make_bedrock_client(s), settings=s)
    print_result(result)
    if result["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
