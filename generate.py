from llm import call_llm

def generate_answer(query: str, docs: list):
    if not docs:
        return {
            "answer": "Not found",
            "sources": []
        }

    context = "\n---\n".join(docs)

    prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say "Not found".

Context:
{context}

Question:
{query}
"""

    try:
        answer = call_llm(prompt)
    except Exception as e:
        return {
            "answer": f"LLM error: {str(e)}",
            "sources": docs
        }

    return {
        "answer": answer,
        "sources": docs
    }
