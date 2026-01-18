import faiss
import pickle
import numpy as np
from pathlib import Path

INDEX_PATH = Path("data/index/faiss.index")
DOCS_PATH = Path("data/index/docs.pkl")

index = None
documents = []


def build_index(embeddings, texts):
    global index, documents

    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)

    vectors = np.array(embeddings).astype("float32")
    index.add(vectors)

    documents = texts

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))
    with open(DOCS_PATH, "wb") as f:
        pickle.dump(documents, f)


def load_index():
    global index, documents

    if INDEX_PATH.exists() and DOCS_PATH.exists():
        index = faiss.read_index(str(INDEX_PATH))
        with open(DOCS_PATH, "rb") as f:
            documents = pickle.load(f)


def search(query_embedding, k=3):
    if index is None:
        load_index()

    if index is None:
        raise RuntimeError("Vector index not built.")

    vector = np.array([query_embedding]).astype("float32")
    distances, indices = index.search(vector, k)

    return [documents[i] for i in indices[0] if i < len(documents)]
