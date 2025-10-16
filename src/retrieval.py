from typing import List, Dict, Any
import weaviate
from src.config import WEAVIATE_URL, WEAVIATE_API_KEY, WEAVIATE_CLASS, WEAVIATE_TENANT, OPENAI_API_KEY, OPENAI_EMBED_MODEL
from openai import OpenAI

client_oa = OpenAI(api_key=OPENAI_API_KEY)


def connect() -> weaviate.WeaviateClient:
    if WEAVIATE_API_KEY:
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=weaviate.auth.AuthApiKey(api_key=WEAVIATE_API_KEY),
        )
    return weaviate.connect_to_local(
        http_host=WEAVIATE_URL.split("://")[-1].split(":")[0],
        http_port=int(WEAVIATE_URL.split(":")[-1])
    )


def embed_query(q: str) -> list[float]:
    return client_oa.embeddings.create(model=OPENAI_EMBED_MODEL, input=[q]).data[0].embedding


def hybrid_search(query: str, k: int = 20, alpha: float = 0.5) -> List[Dict[str, Any]]:
    client = connect()
    coll = client.collections.get(WEAVIATE_CLASS)
    qvec = embed_query(query)

    res = coll.query.hybrid(
        query=query,
        vector=qvec,
        alpha=alpha,
        limit=k,
        return_metadata=["score"],
        return_properties=["text", "source", "section", "doc_id"],
    )

    out = []
    for o in res.objects:
        out.append({
            "text": o.properties.get("text"),
            "source": o.properties.get("source"),
            "section": o.properties.get("section"),
            "doc_id": o.properties.get("doc_id"),
        })
    client.close()
    return out
