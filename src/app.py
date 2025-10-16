from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from src.ingest import ingest_dir
from src.pipeline import pipeline

app = FastAPI(title="RAG – Weaviate + Hybrid + ReRank + Guardrails + OpenAI")

class IngestReq(BaseModel):
    dir_path: str

class QueryReq(BaseModel):
    query: str
    k: int = 20
    alpha: float = 0.5
    rerank_top_k: Optional[int] = 10

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/ingest")
async def ingest(req: IngestReq):
    ingest_dir(req.dir_path)
    return {"status": "ok"}

@app.post("/query")
async def query(req: QueryReq):
    result = pipeline.invoke({
        "query": req.query,
        "k": req.k,
        "alpha": req.alpha,
        "rerank_top_k": req.rerank_top_k,
    })
    return result
