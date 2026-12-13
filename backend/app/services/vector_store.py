"""Qdrant 封装。

每个知识库一个 collection，同时存稠密向量（语义检索）和稀疏向量（关键词检索），
检索时由 Qdrant 在服务端做 RRF 融合（M3 实现），不再需要自己维护 BM25 索引和双写补偿。
"""

from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.core.config import get_settings

DENSE = "dense"
SPARSE = "sparse"


@lru_cache
def get_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)


def collection_name(kb_id: int) -> str:
    return f"kb_{kb_id}"


def ensure_collection(kb_id: int, dense_dim: int, client: QdrantClient | None = None) -> None:
    client = client or get_client()
    name = collection_name(kb_id)
    if client.collection_exists(name):
        return
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # 常用过滤字段建索引：按文档删除、按文件类型过滤
    for field, schema in (
        ("document_id", models.PayloadSchemaType.INTEGER),
        ("source_type", models.PayloadSchemaType.KEYWORD),
    ):
        client.create_payload_index(name, field_name=field, field_schema=schema)


def delete_document(kb_id: int, document_id: int, client: QdrantClient | None = None) -> None:
    client = client or get_client()
    name = collection_name(kb_id)
    if not client.collection_exists(name):
        return
    client.delete(
        collection_name=name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
            )
        ),
    )


def drop_collection(kb_id: int, client: QdrantClient | None = None) -> None:
    client = client or get_client()
    name = collection_name(kb_id)
    if client.collection_exists(name):
        client.delete_collection(name)


def healthy(client: QdrantClient | None = None) -> bool:
    try:
        (client or get_client()).get_collections()
        return True
    except Exception:
        return False
