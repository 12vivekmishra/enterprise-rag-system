import re


def analyze_query(query: str) -> dict:
    """
    Decide retrieval strategy based on query intent.
    """

    q = query.lower()

    # Keyword-heavy / exact queries
    if any(word in q for word in ["policy", "leave", "section", "rule"]):
        return {
            "strategy": "bm25"
        }

    # Explanatory / semantic queries
    if any(word in q for word in ["explain", "describe", "overview", "how does"]):
        return {
            "strategy": "vector"
        }

    # Default: ambiguous QA
    return {
        "strategy": "hybrid"
    }
