from bm25_store import build_bm25
from pathlib import Path
import subprocess
import ast
from vector_store import build_index


def embed_text(text: str):
    result = subprocess.run(
        ["ollama", "run", "nomic-embed-text", text],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    output = result.stdout.strip()

    try:
        embedding = ast.literal_eval(output)
        if not isinstance(embedding, list) or len(embedding) == 0:
            raise ValueError("Invalid embedding")
        return embedding
    except Exception as e:
        raise RuntimeError(f"Failed to parse embedding:\n{output}") from e


def ingest_documents():
    print("Starting ingestion (full-doc embeddings)...")

    texts = []

    for file in Path("data/raw_docs").glob("*.txt"):
        content = file.read_text(encoding="utf-8", errors="ignore")
        print(f"Reading {file.name} | chars={len(content)}")
        texts.append(content)

    embeddings = [embed_text(t) for t in texts]
    build_index(embeddings, texts)
    build_bm25(texts)


    print(f"Ingestion completed. Documents indexed: {len(texts)}")


if __name__ == "__main__":
    ingest_documents()
