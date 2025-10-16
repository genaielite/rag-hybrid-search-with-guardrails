from typing import List, Dict
from sentence_transformers import CrossEncoder
from src.config import RERANKER_MODEL, RERANK_TOP_K

_reranker = CrossEncoder(RERANKER_MODEL, trust_remote_code=True)

def rerank(query: str, candidates: List[Dict], top_k: int = None) -> List[Dict]:
    if top_k is None:
        top_k = RERANK_TOP_K
    if not candidates:
        return []

    pairs = [(query, c["text"]) for c in candidates]
    scores = _reranker.predict(pairs)

    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
