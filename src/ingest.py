import os
import glob
import time
from datetime import datetime
from typing import Iterable

import weaviate
from openai import OpenAI
from weaviate.classes.data import DataObject

from src.config import (
    WEAVIATE_URL, WEAVIATE_API_KEY, WEAVIATE_CLASS, WEAVIATE_TENANT,
    OPENAI_API_KEY, OPENAI_EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
)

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


def embed(texts: list[str]) -> list[list[float]]:
    resp = client_oa.embeddings.create(model=OPENAI_EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    tokens = text.split()
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
        if i <= 0:
            break
    return chunks


def load_files(dir_path: str) -> Iterable[tuple[str, str]]:
    for path in glob.glob(os.path.join(dir_path, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            yield os.path.basename(path), f.read()


def ingest_dir(dir_path: str):
    client = connect()
    coll = client.collections.get(WEAVIATE_CLASS)
    now = datetime.utcnow().isoformat() + "Z"

    objects: list[DataObject] = []
    vector_inputs: list[str] = []

    try:
        for fname, text in load_files(dir_path):
            doc_id = os.path.splitext(fname)[0]
            chunks = chunk_text(text)
            for idx, ch in enumerate(chunks):
                objects.append(DataObject(
                properties={
                    "doc_id": doc_id,
                    "source": fname,
                    "text": ch,
                    "section": f"{doc_id}#{idx}",
                    "created_at": now,
                },
            ))
                vector_inputs.append(ch)

        print(f"Preparing {len(objects)} chunks for embeddings…")
        vectors = []
        B = 64
        for i in range(0, len(vector_inputs), B):
            batch = vector_inputs[i:i+B]
            vectors.extend(embed(batch))
            time.sleep(0.05)

        print("Uploading to Weaviate…")
        with coll.batch.dynamic() as batch:
            for obj, vec in zip(objects, vectors):
                batch.add_object(properties=obj.properties, vector=vec)

        print("Ingestion complete.")

    except weaviate.exceptions.WeaviateError:
        pass

    finally:
        client.close()                 

# PS C:\workspace-python\Rag-Hybrid-Search-Guardrail> python -m src.ingest data/sample_docs
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs"
    ingest_dir(path)
