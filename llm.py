import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma3:4b"

def call_llm(prompt: str, temperature: float = 0.2) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()

    return response.json()["message"]["content"].strip()
