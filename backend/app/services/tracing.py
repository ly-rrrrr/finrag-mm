"""链路追踪（Langfuse，可选）。

- 配了 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY 才开启，否则全部是空操作，不影响主流程。
- 每次问答 / 检索是一条 trace（带会话、用户维度），问答图（LangGraph）的每个节点是其中一个 span；
  API 进程里的 OpenAI 客户端换成 Langfuse 的封装版，生成 / Embedding 调用自动带上模型、token 和耗时，
  挂在所在节点下面。基于 OpenTelemetry 上下文传递，LangGraph 运行节点时会继承它。
- LANGFUSE_CAPTURE_CONTENT=false 时把输入输出替换成占位符，只保留结构、耗时和 token，
  适合个人金融文档这类不想把原文发到外部服务的场景。
"""

import functools
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from loguru import logger

from app.core.config import get_settings

REDACTED = "[已隐藏]"


def enabled() -> bool:
    s = get_settings()
    return bool(s.langfuse_public_key and s.langfuse_secret_key)


def _mask(*, data: Any, **_: Any) -> Any:
    return REDACTED if data not in (None, "", [], {}) else data


@lru_cache
def client():
    """初始化 Langfuse 单例；之后 langfuse.openai 和回调都通过 get_client() 用到它。"""
    if not enabled():
        return None
    from langfuse import Langfuse

    s = get_settings()
    lf = Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
        base_url=s.langfuse_base_url,
        mask=None if s.langfuse_capture_content else _mask,
    )
    logger.info(f"Langfuse 追踪已开启：{s.langfuse_base_url}（上报原文：{s.langfuse_capture_content}）")
    return lf


def openai_module():
    """返回 OpenAI SDK 模块：开启追踪时用 Langfuse 的封装版（接口完全一致）。"""
    if client() is not None:
        from langfuse import openai as traced

        return traced
    import openai

    return openai


class _NoopSpan:
    def update(self, **_: Any) -> None:
        pass


@contextmanager
def trace(
    name: str, *, input: Any = None, session_id: str | None = None, user_id: str | None = None, **metadata
) -> Iterator[Any]:
    """一次问答 / 检索的根 span；未开启追踪时返回空对象。"""
    lf = client()
    if lf is None:
        yield _NoopSpan()
        return
    from langfuse import propagate_attributes

    with (
        lf.start_as_current_observation(name=name, as_type="chain", input=input) as span,
        propagate_attributes(
            session_id=session_id,
            user_id=user_id,
            trace_name=name,
            metadata={k: str(v) for k, v in metadata.items()},
        ),
    ):
        yield span


def observe(name: str, as_type: str = "span"):
    """给异步函数（图节点）加 span；未开启追踪时直接调用原函数。"""

    def decorator(fn):
        traced = None

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            nonlocal traced
            if client() is None:
                return await fn(*args, **kwargs)
            if traced is None:
                from langfuse import observe as lf_observe

                traced = lf_observe(name=name, as_type=as_type)(fn)
            return await traced(*args, langfuse_public_key=get_settings().langfuse_public_key, **kwargs)

        return wrapper

    return decorator


def flush() -> None:
    if (lf := client()) is not None:
        lf.flush()


def shutdown() -> None:
    if (lf := client()) is not None:
        lf.shutdown()
