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
    if settings.qdrant_path:
        return QdrantClient(path=settings.qdrant_path)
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


def upsert_chunks(
    kb_id: int,
    points: list[tuple[int, list[float], tuple[list[int], list[float]], dict]],
    client: QdrantClient | None = None,
    batch_size: int = 128,
) -> None:
    """写入子块向量。points: [(子块 id, 稠密向量, (稀疏下标, 稀疏值), payload)]"""
    client = client or get_client()
    name = collection_name(kb_id)
    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        client.upsert(
            collection_name=name,
            points=[
                models.PointStruct(
                    id=pid,
                    vector={
                        DENSE: dense,
                        SPARSE: models.SparseVector(indices=sparse[0], values=sparse[1]),
                    },
                    payload=payload,
                )
                for pid, dense, sparse, payload in batch
            ],
            wait=True,
        )


def hybrid_search(
    kb_id: int,
    dense: list[float] | None,
    sparse: tuple[list[int], list[float]],
    limit: int,
    candidates: int,
    client: QdrantClient | None = None,
) -> list[models.ScoredPoint]:
    """稠密 + 稀疏两路召回，在 Qdrant 服务端用 RRF 融合排序；只给一路时就是单路检索。"""
    client = client or get_client()
    name = collection_name(kb_id)
    if not client.collection_exists(name):
        return []
    prefetch = []
    if dense is not None:
        prefetch.append(models.Prefetch(query=dense, using=DENSE, limit=candidates))
    if sparse[0]:
        prefetch.append(
            models.Prefetch(
                query=models.SparseVector(indices=sparse[0], values=sparse[1]), using=SPARSE, limit=candidates
            )
        )
    if not prefetch:
        return []
    if len(prefetch) == 1:
        only = prefetch[0]
        resp = client.query_points(
            collection_name=name, query=only.query, using=only.using, limit=limit, with_payload=True
        )
    else:
        resp = client.query_points(
            collection_name=name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
    return resp.points
