from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path

BM25_PATH = Path("data/index/bm25.pkl")

bm25 = None
documents = []


def build_bm25(texts):
    global bm25, documents

    tokenized = [doc.lower().split() for doc in texts]
    bm25 = BM25Okapi(tokenized)
    documents = texts

    BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump((bm25, documents), f)


def load_bm25():
    global bm25, documents

    if BM25_PATH.exists():
        with open(BM25_PATH, "rb") as f:
            bm25, documents = pickle.load(f)


def bm25_search(query, k=3):
    if bm25 is None:
        load_bm25()

    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    return [documents[i] for i in ranked[:k]]
