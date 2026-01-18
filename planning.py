from llm import call_llm

def analyze_and_plan(query: str) -> dict:
    prompt = f"""
Classify the user query into one of the following categories:
- simple
- multi-hop

Query: {query}

Respond with ONLY the category name.
"""
    result = call_llm(prompt)
    return {"type": result.strip().lower()}
