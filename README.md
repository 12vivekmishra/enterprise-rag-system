# Enterprise-Grade RAG System (Local LLM)

This project implements an enterprise-style Retrieval Augmented Generation (RAG) system using:

- Ollama (local LLM)
- FAISS vector search
- Query analysis and planning
- FastAPI backend

## How to Run

1. Install dependencies  
   pip install -r requirements.txt

2. Add documents to  
   data/raw_docs/

3. Run ingestion  
   python ingest.py

4. Start API  
   uvicorn main:app --reload


   # Enterprise-Grade RAG System (Local LLMs)

An enterprise-style Retrieval-Augmented Generation (RAG) system built using:
- Local LLMs via Ollama
- Hybrid Retrieval (FAISS + BM25)
- LLM-based Reranking
- Query Planning
- Evaluation Metrics (Precision@K, Recall@K, Faithfulness)

## Features
- Hybrid semantic + keyword retrieval
- Dynamic query planning
- Source-grounded answer generation
- Evaluation framework for RAG quality
- Fully local (no external APIs)

## Tech Stack
- Python
- FastAPI
- FAISS
- BM25
- Ollama (nomic-embed-text, gemma)
- Local LLM-based reranking

## Project Structure

