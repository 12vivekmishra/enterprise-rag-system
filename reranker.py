import subprocess


RERANK_PROMPT = """
You are a relevance judge.

Question:
{query}

Document:
{doc}

Answer ONLY with a number from 0 to 10 indicating how relevant the document is to the question.
"""


def score_doc(query: str, doc: str) -> float:
    prompt = RERANK_PROMPT.format(query=query, doc=doc)

    result = subprocess.run(
        ["ollama", "run", "gemma3:4b", prompt],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )

    output = result.stdout.strip()

    try:
        score = float(output)
        return score
    except:
        return 0.0


def rerank(query: str, docs: list, top_k: int = 3):
    scored = [(doc, score_doc(query, doc)) for doc in docs]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored[:top_k]]
