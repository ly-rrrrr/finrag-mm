"""稀疏向量（关键词检索）。

用 jieba 做中英文混合分词，词项哈希到 32 位整数作为维度，值为 BM25 风格的饱和词频；
IDF 由 Qdrant 的 ``Modifier.IDF`` 在服务端按集合统计计算。这样就是一个完整的 BM25，
且不需要像旧项目那样在应用层维护倒排索引和缓存。
"""

import re
import zlib
from collections import Counter
from functools import lru_cache

import jieba

K1 = 1.2
B = 0.75
AVG_DOC_LEN = 120  # 子块的大致词数，用于长度归一化

_TOKEN_OK = re.compile(r"[\w一-鿿]")
_STOPWORDS = frozenset(
    [
        "的",
        "了",
        "和",
        "是",
        "在",
        "与",
        "及",
        "或",
        "等",
        "对",
        "为",
        "以",
        "于",
        "其",
        "之",
        "也",
        "而",
        "并",
        "就",
        "都",
        "被",
        "把",
        "从",
        "由",
        "中",
        "上",
        "下",
        "这",
        "那",
        "有",
        "个",
        "将",
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "as",
        "at",
        "from",
        "that",
        "this",
        "it",
        "its",
    ]
)

jieba.setLogLevel(60)


@lru_cache(maxsize=1)
def _init() -> None:
    jieba.initialize()


def tokenize(text: str) -> list[str]:
    _init()
    tokens = []
    for tok in jieba.lcut_for_search(text.lower()):
        tok = tok.strip()
        if tok and _TOKEN_OK.search(tok) and tok not in _STOPWORDS:
            tokens.append(tok)
    return tokens


def _index(token: str) -> int:
    return zlib.crc32(token.encode("utf-8"))


def _to_sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    items = sorted(weights.items())
    return [i for i, _ in items], [v for _, v in items]


def document_vector(text: str) -> tuple[list[int], list[float]]:
    tokens = tokenize(text)
    if not tokens:
        return [], []
    norm = K1 * (1 - B + B * len(tokens) / AVG_DOC_LEN)
    weights: dict[int, float] = {}
    for tok, tf in Counter(tokens).items():
        idx = _index(tok)
        weights[idx] = weights.get(idx, 0.0) + tf * (K1 + 1) / (tf + norm)
    return _to_sparse(weights)


def query_vector(text: str) -> tuple[list[int], list[float]]:
    weights: dict[int, float] = {}
    for tok in set(tokenize(text)):
        weights[_index(tok)] = 1.0
    return _to_sparse(weights)
