from retrieval import retrieve
from generate import generate_answer


def precision_at_k(retrieved_docs, relevant_docs, k=3):
    retrieved_k = retrieved_docs[:k]

    def is_relevant(doc):
        return any(rel.lower() in doc.lower() for rel in relevant_docs)

    true_positives = sum(1 for d in retrieved_k if is_relevant(d))
    return true_positives / k


def recall_at_k(retrieved_docs, relevant_docs, k=3):
    retrieved_k = retrieved_docs[:k]

    hits = 0
    for rel in relevant_docs:
        if any(rel.lower() in doc.lower() for doc in retrieved_k):
            hits += 1

    return hits / len(relevant_docs) if relevant_docs else 0.0


def faithfulness(answer: str, sources: list):
    """
    Simple faithfulness check:
    Answer must be supported by at least one source.
    """
    answer_lower = answer.lower()

    for src in sources:
        if any(token in src.lower() for token in answer_lower.split()):
            return 1.0

    return 0.0


def evaluate_query(query: str, relevant_docs: list, k=3):
    retrieved_docs = retrieve(query, {})
    answer, sources = generate_answer(query, retrieved_docs)

    return {
        "precision@k": precision_at_k(retrieved_docs, relevant_docs, k),
        "recall@k": recall_at_k(retrieved_docs, relevant_docs, k),
        "faithfulness": faithfulness(answer, sources),
        "answer": answer
    }
