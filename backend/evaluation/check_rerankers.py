"""探测网关上有哪些精排（rerank）模型可用，并用一道"表格 vs 叙述"的小题看排序是否靠谱。

    docker compose exec backend python -m evaluation.check_rerankers
    docker compose exec backend python -m evaluation.check_rerankers 模型A 模型B   # 只测指定模型

小题来自 vidore-123：问商业贷款占比，正确的是贷款总表，干扰项是"商业贷款增加了多少"的叙述段落。
每个模型一次很短的调用，花费可以忽略。
"""

import asyncio
import sys
import time

from app.core.config import get_settings
from app.services import llm

CANDIDATES = [
    "gte-rerank-v2",
    "qwen3-rerank",
    "qwen3-reranker-8b",
    "qwen3-reranker-4b",
    "qwen3-reranker-0.6b",
    "bge-reranker-v2-m3",
    "jina-reranker-v2-base-multilingual",
    "jina-reranker-m0",
    "rerank-v3.5",
    "rerank-multilingual-v3.0",
    "rerank-2.5",
    "rerank-2.5-lite",
]

QUERY = "Calculate the percentage of Bank of America's loan portfolio that is made up of commercial loans."
DOCS = [
    # 0：正确答案所在的表（只保留 10-K 第 74 页的合计行）
    "bank_of_america_2024 > Outstanding Loans and Leases\n"
    "| (Dollars in millions) | December 31, 2024 |\n|---|---|\n"
    "| Total consumer | 464,996 |\n| Total commercial | 630,839 |\n| Total loans and leases | 1,095,835 |",
    # 1：干扰项，叙述商业贷款变化（第 68 页风格）
    "bank_of_america_2024 > Commercial Portfolio Credit Risk Management\n"
    "Outstanding commercial loans and leases increased $37.1 billion during 2024, primarily in U.S. commercial "
    "and non-U.S. commercial, driven by growth in Global Banking and Global Markets.",
    # 2：无关
    "bank_of_america_2024 > Properties\nWe own or lease approximately 64.2 million square feet in over 19,700 "
    "facilities and ATM locations globally.",
]


async def probe(model: str) -> str:
    t0 = time.perf_counter()
    try:
        ranked = await llm.arerank(QUERY, DOCS, top_n=len(DOCS), model=model)
    except Exception as exc:  # noqa: BLE001 - 探测脚本，失败原因直接打印
        return f"✗ {model:38s} 不可用：{str(exc)[:90]}"
    ms = round((time.perf_counter() - t0) * 1000)
    order = [i for i, _ in ranked]
    scores = " ".join(f"{i}:{s:.3f}" for i, s in ranked)
    verdict = "表格排第一 ✓" if order and order[0] == 0 else "表格没排第一"
    return f"✓ {model:38s} {ms:5d}ms  {verdict}  [{scores}]"


async def main() -> None:
    models = sys.argv[1:] or CANDIDATES
    print(f"网关：{get_settings().llm_base_url}  当前 RERANK_MODEL={get_settings().rerank_model}")
    print("文档 0=贷款总表（正确） 1=商业贷款叙述（干扰） 2=无关\n")
    for line in await asyncio.gather(*(probe(m) for m in models)):
        print(line)


if __name__ == "__main__":
    asyncio.run(main())
