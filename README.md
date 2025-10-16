# RAG – Weaviate + Hybrid + ReRank + Guardrails

**Features**
- Weaviate hybrid search (BM25 + embedding vectors)
- Local cross-encoder reranker for higher precision
- Guardrails: PII redaction, optional OpenAI moderation, and schema validation enforcing citations
- OpenAI for embeddings & answer generation

**Run**
```bash
docker compose up -d  # spins up Weaviate
pip install -r requirements.txt
python -m src.weaviate_setup
python -m src.ingest data/sample_docs
uvicorn src.app:app --reload --port 8000
Query
curl -s -X POST http://localhost:8000/query \
 -H 'Content-Type: application/json' \
 -d '{"query":"Explain pricing tiers","alpha":0.6,"k":12,"rerank_top_k":6}' | jq
Notes - Tweak CHUNK_SIZE, CHUNK_OVERLAP in .env for your corpus. - Replace the reranker with a managed one if preferred (Cohere Re-rank, etc.). - Add evaluation harness (Recall@k, MRR, groundedness) for production gates. ```
