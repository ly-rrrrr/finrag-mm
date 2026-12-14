"""检查生成模型和 VLM 是否真的关闭了思考模式：各调一次，对比首字延迟和 token 数。

    docker compose exec backend python -m evaluation.check_models

花费：生成模型 2 次 + VLM 2 次短调用，不到 0.01 元。
"""

import base64
import time

import pymupdf

from app.core.config import get_settings
from app.services import llm

QUESTION = "用一句话说明什么是资本充足率。"


def chat_once(extra_body: dict | None) -> str:
    s = get_settings()
    t0 = time.perf_counter()
    first = None
    text, usage = "", None
    stream = llm.sync_client().chat.completions.create(
        model=s.chat_model,
        messages=[{"role": "user", "content": QUESTION}],
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=2000,
        extra_body=extra_body,
    )
    for ev in stream:
        if ev.usage:
            usage = ev.usage
        if ev.choices and ev.choices[0].delta.content:
            first = first or time.perf_counter()
            text += ev.choices[0].delta.content
    first_ms = round(((first or time.perf_counter()) - t0) * 1000)
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)
    return (
        f"首字 {first_ms}ms，输出 token {usage.completion_tokens if usage else '?'}"
        f"（推理 {reasoning}），回答：{text[:40]!r}"
    )


def sample_chart() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=200)
    for i, h in enumerate([40, 80, 120]):
        page.draw_rect(pymupdf.Rect(40 + i * 80, 170 - h, 90 + i * 80, 170), fill=(0.2, 0.4, 0.8))
        page.insert_text((50 + i * 80, 190), f"{2022 + i}", fontsize=10)
        page.insert_text((50 + i * 80, 165 - h), f"{h}", fontsize=10)
    return page.get_pixmap(dpi=96).tobytes("png")


def vlm_once(extra_body: dict | None) -> str:
    s = get_settings()
    t0 = time.perf_counter()
    url = "data:image/png;base64," + base64.b64encode(sample_chart()).decode()
    resp = llm.sync_client().chat.completions.create(
        model=s.vlm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "列出图中每根柱子的年份和数值。"},
                ],
            }
        ],
        max_tokens=1500,
        extra_body=extra_body,
    )
    u = resp.usage
    reasoning = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None)
    text = (resp.choices[0].message.content or "").replace("\n", " ")
    return (
        f"耗时 {round((time.perf_counter() - t0) * 1000)}ms，输出 token {u.completion_tokens if u else '?'}"
        f"（推理 {reasoning}），回答：{text[:60]!r}"
    )


def main() -> None:
    s = get_settings()
    for name, fn, extra in (
        (f"生成 {s.chat_model}", chat_once, s.chat_extra_body),
        (f"VLM {s.vlm_model}", vlm_once, s.vlm_extra_body),
    ):
        for label, body in (("默认参数", None), (f"extra_body={extra}", extra or None)):
            try:
                print(f"{name} · {label}：{fn(body)}")
            except Exception as exc:  # noqa: BLE001
                print(f"{name} · {label}：失败 {type(exc).__name__}: {str(exc)[:200]}")


if __name__ == "__main__":
    main()
