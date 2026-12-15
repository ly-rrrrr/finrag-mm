import json

import pytest

from app.db.session import get_sync_sessionmaker
from app.services import tasks_client
from app.worker.pipeline import run_pipeline
from app.worker.stages import INGEST_STAGES
from tests.samples import make_report_pdf


@pytest.fixture
async def kb_with_doc(auth_client, fake_llm, monkeypatch, tmp_path):
    """通过 API 上传并（同步）完成入库，返回知识库 id。"""

    def run_inline(job_id: int) -> str:
        with get_sync_sessionmaker()() as s:
            run_pipeline(s, job_id, INGEST_STAGES)
        return "inline"

    monkeypatch.setattr(tasks_client, "enqueue_ingest", run_inline)
    kb_id = (await auth_client.post("/api/knowledge-bases", json={"name": "年报"})).json()["id"]
    pdf = make_report_pdf(tmp_path / "招商银行2024年报.pdf").read_bytes()
    doc = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_id}/documents", files={"file": ("招商银行2024年报.pdf", pdf)}
        )
    ).json()
    assert doc["status"] == "completed", doc["latest_job"]
    return kb_id


def parse_sse(body: str, keep_progress: bool = False) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        if lines["event"] != "progress" or keep_progress:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


async def test_search_returns_reranked_hits_with_parent_context(auth_client, kb_with_doc):
    resp = await auth_client.post(
        f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良贷款率是多少"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["stats"]["candidates"] > 0
    top = body["hits"][0]
    assert "不良贷款率" in top["content"]
    assert top["filename"] == "招商银行2024年报.pdf"
    assert top["page_start"] == 2
    assert len(top["context"]) >= len(top["content"])  # 父块回填
    assert body["stats"]["recall"][0]["file"] == "招商银行2024年报.pdf"  # 精排前召回明细，评测用

    few = await auth_client.post(
        f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良贷款率是多少", "candidates": 5}
    )
    assert few.json()["stats"]["candidates"] <= 5


async def test_ask_streams_citations_answer_and_persists(auth_client, kb_with_doc, fake_llm):
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    resp = await auth_client.post(
        f"/api/conversations/{conv['id']}/messages", json={"content": "2024年营业收入是多少？"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    names = [e for e, _ in events]
    assert names[0] == "citations" and names[-1] == "done"
    citations = events[0][1]["citations"]
    assert citations and citations[0]["index"] == 1
    answer = "".join(d["text"] for e, d in events if e == "delta")
    assert answer == "".join(fake_llm.answer_pieces)

    # 发给大模型的提示里带有编号资料
    prompt = fake_llm.chat_requests[-1]["messages"][-1]["content"]
    assert "[1] 《招商银行2024年报.pdf》" in prompt

    messages = (await auth_client.get(f"/api/conversations/{conv['id']}/messages")).json()
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == answer
    assert messages[1]["citations"][0]["filename"] == "招商银行2024年报.pdf"
    assert messages[1]["stats"]["completion_tokens"] == 3

    convs = (await auth_client.get(f"/api/knowledge-bases/{kb_with_doc}/conversations")).json()
    assert convs[0]["title"] == "2024年营业收入是多少？"


async def test_follow_up_question_is_rewritten(auth_client, kb_with_doc, fake_llm):
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    url = f"/api/conversations/{conv['id']}/messages"
    await auth_client.post(url, json={"content": "招商银行2024年营业收入是多少？"})
    events = parse_sse((await auth_client.post(url, json={"content": "那净利润呢？"})).text)
    assert events[0][1]["query"] == "2024年招商银行的净利润是多少？"
    done = events[-1][1]
    assert done["stats"]["rewritten_query"] == "2024年招商银行的净利润是多少？"


async def test_rerank_failure_falls_back_to_rrf(auth_client, kb_with_doc, fake_llm):
    fake_llm.rerank_error = RuntimeError("rerank 503")
    resp = await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "营业收入"})
    body = resp.json()
    assert body["hits"]
    assert "rerank 503" in body["stats"]["rerank_error"]


async def test_generation_error_is_reported_as_event(auth_client, kb_with_doc, fake_llm, monkeypatch):
    from app.services import llm

    async def broken(text):
        raise RuntimeError("gateway down")

    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    monkeypatch.setattr(llm, "aembed_query", broken)
    events = parse_sse(
        (
            await auth_client.post(f"/api/conversations/{conv['id']}/messages", json={"content": "营业收入"})
        ).text
    )
    assert [e for e, _ in events] == ["error", "done"]
    assert "gateway down" in events[0][1]["message"]


async def test_conversation_isolation_and_delete(auth_client, kb_with_doc):
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    assert (await auth_client.delete(f"/api/conversations/{conv['id']}")).status_code == 204
    assert (await auth_client.get(f"/api/conversations/{conv['id']}/messages")).status_code == 404


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
async def test_search_modes_and_rerank_switch(auth_client, kb_with_doc, mode):
    url = f"/api/knowledge-bases/{kb_with_doc}/search"
    body = (
        await auth_client.post(url, json={"query": "不良贷款率", "mode": mode, "rerank": False, "top_n": 3})
    ).json()
    assert body["stats"]["mode"] == mode and body["stats"]["rerank"] is False
    assert 0 < len(body["hits"]) <= 3
    assert "rerank_ms" in body["stats"]


async def test_ask_accepts_retrieval_options(auth_client, kb_with_doc):
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    resp = await auth_client.post(
        f"/api/conversations/{conv['id']}/messages",
        json={"content": "营业收入", "retrieval": {"mode": "sparse", "rerank": False}},
    )
    done = parse_sse(resp.text)[-1][1]
    assert done["stats"]["mode"] == "sparse" and done["stats"]["rerank"] is False


# —— 自适应检索（LangGraph）——


@pytest.fixture
def agentic(monkeypatch):
    """自适应补检默认关闭（评测显示在本评测集上没有带来命中提升），这些用例显式打开。"""
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "agentic_retrieval", True)


async def test_agentic_off_by_default(auth_client, kb_with_doc, fake_llm):
    fake_llm.rerank_scale = 0.1
    body = (
        await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良率怎么样"})
    ).json()
    assert len(body["stats"]["rounds"]) == 1
    body = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良率怎么样", "agentic": True}
        )
    ).json()
    assert len(body["stats"]["rounds"]) == 2  # 请求里可以单独打开


async def test_confident_retrieval_takes_one_round(auth_client, kb_with_doc, fake_llm):
    body = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良贷款率是多少"}
        )
    ).json()
    assert len(body["stats"]["rounds"]) == 1
    assert not fake_llm.chat_requests  # 一轮检索不调用生成模型


@pytest.mark.usefixtures("agentic")
async def test_low_confidence_triggers_refine_and_multi_query(auth_client, kb_with_doc, fake_llm):
    fake_llm.rerank_scale = 0.1  # 精排分整体压低，低于 AGENTIC_MIN_SCORE
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    resp = await auth_client.post(
        f"/api/conversations/{conv['id']}/messages", json={"content": "不良率怎么样"}
    )
    events = parse_sse(resp.text, keep_progress=True)
    steps = [d["step"] for e, d in events if e == "progress" and d["step"] != "vision"]
    assert steps == ["retrieve", "refine", "retrieve"]
    stats = events[-1][1]["stats"]
    assert len(stats["rounds"]) == 2  # 最多补检 1 轮
    assert stats["rounds"][1]["queries"] == ["不良率怎么样", *fake_llm.refine_queries]
    assert stats["retrieve_ms"] == sum(r["retrieve_ms"] for r in stats["rounds"])
    assert [e for e, _ in events if e != "progress"][-1] == "done"


@pytest.mark.usefixtures("agentic")
@pytest.mark.parametrize("options", [{"agentic": False}, {"rerank": False}])
async def test_refine_skipped_when_disabled_or_scores_unreliable(auth_client, kb_with_doc, fake_llm, options):
    fake_llm.rerank_scale = 0.1
    body = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良率怎么样", **options}
        )
    ).json()
    assert len(body["stats"]["rounds"]) == 1
    assert not fake_llm.chat_requests


@pytest.mark.usefixtures("agentic")
async def test_refine_without_new_queries_answers_with_existing_hits(auth_client, kb_with_doc, fake_llm):
    fake_llm.rerank_scale = 0.1
    fake_llm.refine_queries = ["不良率怎么样"]  # 与原问题相同，没有新查询
    body = (
        await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "不良率怎么样"})
    ).json()
    assert len(body["stats"]["rounds"]) == 1 and body["hits"]


# —— 链路追踪（Langfuse）——


@pytest.mark.usefixtures("agentic")
@pytest.mark.parametrize("capture_content", [True, False])
async def test_langfuse_traces_graph_nodes(auth_client, kb_with_doc, fake_llm, monkeypatch, capture_content):
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from app.core.config import get_settings
    from app.services import tracing

    settings = get_settings()
    public_key = f"pk-lf-test-{capture_content}"  # Langfuse 按公钥复用实例，两组参数各用一个
    monkeypatch.setattr(settings, "langfuse_public_key", public_key)
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-test")
    exporter = InMemorySpanExporter()
    lf = Langfuse(
        public_key=public_key,
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",
        span_exporter=exporter,
        mask=None if capture_content else tracing._mask,
    )
    monkeypatch.setattr(tracing, "client", lambda: lf)

    fake_llm.rerank_scale = 0.1
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    await auth_client.post(f"/api/conversations/{conv['id']}/messages", json={"content": "不良率怎么样"})
    lf.flush()

    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    root = next(s for s in spans if s.name == "rag-answer")
    for node in ("rewrite", "retrieve", "refine", "generate"):
        span = next(s for s in spans if s.name == node)
        assert span.parent.span_id == root.context.span_id  # 节点挂在同一条 trace 的根 span 下
    assert names.count("retrieve") == 2
    session = {s.attributes.get("session.id") for s in spans}
    assert session == {f"conversation-{conv['id']}"}, session
    inputs = " ".join(str(s.attributes.get("langfuse.observation.input", "")) for s in spans)
    assert (json.dumps("不良率怎么样") in inputs) is capture_content
    lf.shutdown()


async def test_answer_rereads_chart_image_with_question(auth_client, kb_with_doc, fake_llm, monkeypatch):
    """命中图表切块时，问答带原图和问题再读一遍，结果追加到上下文。"""
    conv = (await auth_client.post(f"/api/knowledge-bases/{kb_with_doc}/conversations", json={})).json()
    resp = await auth_client.post(
        f"/api/conversations/{conv['id']}/messages", json={"content": "柱状图里 2024 年营业收入是多少"}
    )
    events = parse_sse(resp.text, keep_progress=True)
    assert any(e == "progress" and d["step"] == "vision" for e, d in events)
    stats = events[-1][1]["stats"]
    assert stats["vision_reread"] == 1
    vision_calls = [r for r in fake_llm.chat_requests if isinstance(r["messages"][-1]["content"], list)]
    assert len(vision_calls) == 1
    assert vision_calls[0]["messages"][-1]["content"][0]["type"] == "image_url"
    final_prompt = next(r for r in fake_llm.chat_requests if r.get("stream"))["messages"][-1]["content"]
    assert "针对本问题重新读图" in final_prompt

    # 关闭开关后不再读图
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "answer_vision_reread", False)
    fake_llm.chat_requests.clear()
    await auth_client.post(
        f"/api/conversations/{conv['id']}/messages", json={"content": "柱状图里 2024 年营业收入是多少"}
    )
    assert not [r for r in fake_llm.chat_requests if isinstance(r["messages"][-1]["content"], list)]


async def test_search_keeps_one_child_per_parent(auth_client, kb_with_doc):
    body = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_with_doc}/search", json={"query": "营业收入 不良贷款率"}
        )
    ).json()
    parents = [h["parent_id"] or h["chunk_id"] for h in body["hits"]]
    assert len(parents) == len(set(parents))
    raw = (
        await auth_client.post(
            f"/api/knowledge-bases/{kb_with_doc}/search",
            json={"query": "营业收入 不良贷款率", "dedupe": False},
        )
    ).json()
    assert len(raw["hits"]) >= len(body["hits"])


async def test_search_passes_rerank_model_and_rejects_unknown_options(auth_client, kb_with_doc, fake_llm):
    url = f"/api/knowledge-bases/{kb_with_doc}/search"
    resp = await auth_client.post(url, json={"query": "营业收入", "rerank_model": "qwen3-reranker-8b"})
    assert resp.status_code == 200
    assert fake_llm.rerank_models[-1] == "qwen3-reranker-8b"
    # 拼错 / 不支持的参数不能被悄悄忽略
    assert (await auth_client.post(url, json={"query": "营业收入", "rerank_modle": "x"})).status_code == 422


async def test_top_n_from_request_kb_config_or_env(auth_client, kb_with_doc):
    url = f"/api/knowledge-bases/{kb_with_doc}/search"
    default = (await auth_client.post(url, json={"query": "营业收入 不良贷款率"})).json()
    assert default["stats"]["top_n"] == 8

    await auth_client.patch(f"/api/knowledge-bases/{kb_with_doc}", json={"config": {"candidates": 20}})
    resp = await auth_client.patch(f"/api/knowledge-bases/{kb_with_doc}", json={"config": {"top_n": 1}})
    config = resp.json()["config"]
    assert config["top_n"] == 1 and config["candidates"] == 20  # 合并，不覆盖其他键
    by_kb = (await auth_client.post(url, json={"query": "营业收入 不良贷款率"})).json()
    assert by_kb["stats"]["top_n"] == 1 and len(by_kb["hits"]) == 1

    by_request = (await auth_client.post(url, json={"query": "营业收入 不良贷款率", "top_n": 2})).json()
    assert by_request["stats"]["top_n"] == 2

    reset = await auth_client.patch(f"/api/knowledge-bases/{kb_with_doc}", json={"config": {"top_n": None}})
    assert "top_n" not in reset.json()["config"]
