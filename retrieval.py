from vector_store import search as vector_search
from bm25_store import bm25_search
from reranker import rerank
from planner import analyze_query
import subprocess
import ast


def embed_text(text: str):
    result = subprocess.run(
        ["ollama", "run", "nomic-embed-text", text],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )
    return ast.literal_eval(result.stdout.strip())


def retrieve(query: str, plan: dict | None = None):
    # 🔑 Always ensure a valid plan
    if not plan or "strategy" not in plan:
        plan = analyze_query(query)

    strategy = plan["strategy"]

    if strategy == "bm25":
        return bm25_search(query, k=3)

    if strategy == "vector":
        return vector_search(embed_text(query), k=3)

    # Default: hybrid + rerank
    vector_docs = vector_search(embed_text(query), k=3)
    bm25_docs = bm25_search(query, k=3)

    candidates = []
    for d in vector_docs + bm25_docs:
        if d not in candidates:
            candidates.append(d)

    return rerank(query, candidates, top_k=3)
