from fastapi import FastAPI
from models import QueryRequest, QueryResponse
from planning import analyze_and_plan
from retrieval import retrieve
from generate import generate_answer
from ingest import ingest_documents

app = FastAPI(title="Enterprise RAG System")

@app.on_event("startup")
def startup_event():
    ingest_documents()

@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    plan = analyze_and_plan(request.query)
    docs = retrieve(request.query, plan)
    return generate_answer(request.query, docs)

@app.get("/")
def health():
    return {"status": "ok"}
