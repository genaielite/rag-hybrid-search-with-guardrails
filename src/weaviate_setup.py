from typing import Optional
import weaviate
from weaviate.classes.config import Property, DataType, Configure
from weaviate.classes.tenants import Tenant
from src.config import WEAVIATE_URL, WEAVIATE_API_KEY, WEAVIATE_CLASS, WEAVIATE_TENANT


def get_client() -> weaviate.WeaviateClient:
    if WEAVIATE_API_KEY:
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=weaviate.auth.AuthApiKey(api_key=WEAVIATE_API_KEY),
        )
    return weaviate.connect_to_local(
        http_host=WEAVIATE_URL.split("://")[-1].split(":")[0],
        http_port=int(WEAVIATE_URL.split(":")[-1])
    )


def ensure_schema(client: weaviate.WeaviateClient, class_name: str):
    existing = [c.name for c in client.collections.list_all()]
    if class_name in existing:
        print(f"Schema already exists for class {class_name}")
        return

    client.collections.create(
        name=class_name,
        vectorizer_config=Configure.Vectorizer.none(),  # we push our own vectors
        properties=[
            Property(name="doc_id", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="text", data_type=DataType.TEXT),
            Property(name="section", data_type=DataType.TEXT),
            Property(name="created_at", data_type=DataType.DATE),
        ],
        multi_tenancy_config=Configure.multi_tenancy(True),
    )
    print(f"Created class {class_name}")


def ensure_tenant(client: weaviate.WeaviateClient, class_name: str, tenant: str):
    coll = client.collections.get(class_name)
    tenants = [t.name for t in coll.tenants.get()] if coll else []
    if tenant not in tenants:
        coll.tenants.add(Tenant(name=tenant))
        print(f"Added tenant {tenant}")


if __name__ == "__main__":
    client = get_client()
    ensure_schema(client, WEAVIATE_CLASS)
    ensure_tenant(client, WEAVIATE_CLASS, WEAVIATE_TENANT)
    client.close()
