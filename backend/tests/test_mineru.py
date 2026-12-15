"""MinerU 接入、图表区域截图、表格 / 图片与标题绑定的测试。"""

import io
import json
import zipfile

import httpx
import pymupdf
import pytest

from app.core.config import get_settings
from app.ingest import mineru_client
from app.ingest.chunking import build_chunks, document_title, embedding_text
from app.ingest.mineru_parser import html_table_to_markdown, zip_to_blocks
from app.ingest.parsers import Block, page_images, parse_file


def _png(w: int = 300, h: int = 200) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h), False)
    pix.set_rect(pix.irect, (30, 80, 200))
    return pix.tobytes("png")


def _result_zip() -> bytes:
    content = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {"type": "header", "content": "某银行 2023 年度报告"},
                    {"type": "doc_title", "level": 1, "content": "第五节 财务报表"},
                    {"type": "paragraph_title", "level": 2, "content": "5.1 信用风险"},
                    {"type": "text", "content": "本集团按外部评级划分的债券投资如下。"},
                    {
                        "type": "table",
                        "content": (
                            "<table><tr><td rowspan=2>评级</td><td colspan=2>2023年</td></tr>"
                            "<tr><td>本集团</td><td>本行</td></tr>"
                            "<tr><td>AAA</td><td>1,234</td><td>1,126</td></tr></table>"
                        ),
                        "captions": [{"content": "表 12 债券投资按评级分布（单位：人民币百万元）"}],
                        "footnotes": [{"content": "注：不含应计利息。"}],
                    },
                    {
                        "type": "chart",
                        "bbox": [0.1, 0.5, 0.9, 0.9],
                        "content": "",
                        "image_source": "images/chart1.png",
                        "captions": [{"content": "图 3 不良贷款率走势"}],
                        "footnotes": [{"content": "资料来源：公司公告"}],
                    },
                    {"type": "page_number", "content": "12"},
                ],
            },
            {
                "page_idx": 1,
                "blocks": [
                    {
                        "type": "table",
                        "continues_prev": True,
                        "content": "| AA | 50 | 40 |\n|---|---|---|\n| A | 5 | 4 |",
                    }
                ],
            },
        ]
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("structured_content.json", json.dumps(content, ensure_ascii=False))
        z.writestr("images/chart1.png", _png())
    return buf.getvalue()


def test_html_table_expands_merged_cells():
    md = html_table_to_markdown(
        "<table><tr><th rowspan=2>项目</th><th colspan=2>2023年</th></tr>"
        "<tr><th>本集团</th><th>本行</th></tr><tr><td>AAA</td><td>1</td><td>2</td></tr></table>"
    )
    lines = md.splitlines()
    # 两层表头合并成一行完整列名；跨行的"项目"不重复
    assert lines[0] == "| 项目 | 2023年·本集团 | 2023年·本行 |"
    assert lines[2] == "| AAA | 1 | 2 |"


def test_html_table_three_column_groups():
    md = html_table_to_markdown(
        "<table><tr><td rowspan=2>项目</td><td colspan=3>期末余额</td><td colspan=3>期初余额</td></tr>"
        "<tr><td>账面余额</td><td>跌价准备</td><td>账面价值</td><td>账面余额</td><td>跌价准备</td><td>账面价值</td></tr>"
        "<tr><td>原材料</td><td>145,301,523.29</td><td>3,719,791.64</td><td>141,581,731.65</td>"
        "<td>131,292,647.38</td><td>1,076,737.88</td><td>130,215,909.50</td></tr></table>"
    )
    lines = md.splitlines()
    assert lines[0] == (
        "| 项目 | 期末余额·账面余额 | 期末余额·跌价准备 | 期末余额·账面价值 "
        "| 期初余额·账面余额 | 期初余额·跌价准备 | 期初余额·账面价值 |"
    )
    assert lines[2].startswith("| 原材料 | 145,301,523.29 |")
    # 单层表头、第二行是数据：不误合并
    simple = html_table_to_markdown(
        "<table><tr><td>项目</td><td>金额</td></tr><tr><td>A</td><td>1</td></tr></table>"
    )
    assert simple.splitlines() == ["| 项目 | 金额 |", "|---|---|", "| A | 1 |"]


def test_zip_to_blocks_maps_structure_captions_and_continued_tables():
    stats: dict = {}
    blocks, pages = zip_to_blocks(_result_zip(), stats)
    assert pages == 2
    kinds = [(b.kind, b.page) for b in blocks]
    assert kinds == [("heading", 1), ("heading", 1), ("text", 1), ("table", 1), ("image", 1)]
    assert [b.level for b in blocks[:2]] == [1, 2]
    table = blocks[3]
    assert "表 12" in table.caption and "不含应计利息" in table.caption
    assert table.text.splitlines()[0] == "| 评级 | 2023年·本集团 | 2023年·本行 |"
    assert table.text.splitlines()[-2:] == ["| AA | 50 | 40 |", "| A | 5 | 4 |"]  # 续表接上，去掉分隔行
    image = blocks[4]
    assert image.caption == "图 3 不良贷款率走势 资料来源：公司公告"
    assert image.image.area_ratio == pytest.approx(0.32)
    assert (image.image.width, image.image.height) == (300, 200)
    assert stats["tables_continued"] == 1


def test_broken_table_detection():
    from app.ingest.mineru_parser import broken_table

    good = "| 项目 | 第一季度 | 第四季度 |\n|---|---|---|\n| 个人存款 | 1 356 212.53 | 359 022.53 |\n| 变动 | (5.98%) | 4.25% |"
    assert not broken_table(good)  # 空格千分位不算多个数
    assert not broken_table(
        "| 日期 | 2023年12月31日 | 2024-09-26 |\n|---|---|---|\n| 附表10 | 2024-09-26 | 2024-09-27 |"
    )
    jammed = (
        "| 项目 | 工商银行 | 建设银行 |\n|---|---|---|\n"
        "| 总资本净额 |  | 48,124 41,751 40,801 35,054 12,193 |\n| 变动 |  | 2.24% 3.84% 6.58% |"
    )
    assert broken_table(jammed)


def test_broken_table_goes_to_vlm_as_image():
    content = {
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "table",
                        "content": "| 项目 | A | B |\n|---|---|---|\n| 总资本净额 |  | 48,124 41,751 40,801 35,054 12,193 |",
                        "image_source": "images/t1.png",
                        "captions": [{"content": "表 3 总资本净额"}],
                    }
                ],
            }
        ]
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("structured_content.json", json.dumps(content, ensure_ascii=False))
        z.writestr("images/t1.png", _png())
    stats: dict = {}
    blocks, _ = zip_to_blocks(buf.getvalue(), stats)
    assert [b.kind for b in blocks] == ["image"]
    assert blocks[0].caption == "表 3 总资本净额" and stats["tables_broken"] == 1


def test_mineru_client_protocol(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    calls = []
    state = {"polls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            body = json.loads(request.content)
            assert body["tier"] == "basic" and body["files"][0]["bytes"] == pdf.stat().st_size
            assert body.get("ocr_mode") == state.get("ocr_mode")
            return httpx.Response(
                201,
                json={
                    "task_id": "t1",
                    "status": "waiting-file",
                    "files": [
                        {"file_name": "a.pdf", "status": "waiting-file", "upload": {"url": "/v1/uploads/t1"}}
                    ],
                },
            )
        if request.method == "PUT":
            assert request.content == pdf.read_bytes()
            return httpx.Response(200, json={})
        if request.url.path == "/v1/tasks/t1":
            state["polls"] += 1
            done = state["polls"] >= 2
            file = {"file_name": "a.pdf", "status": "completed" if done else "running"}
            if done:
                file["result_url"] = "/v1/results/t1.zip"
            return httpx.Response(200, json={"task_id": "t1", "status": file["status"], "files": [file]})
        return httpx.Response(200, content=b"ZIPDATA")

    real_client = httpx.Client
    monkeypatch.setattr(
        mineru_client.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    monkeypatch.setattr(mineru_client.time, "sleep", lambda _s: None)
    assert mineru_client.parse_to_zip(pdf, "http://mineru:8000", tier="basic") == b"ZIPDATA"
    assert calls[:2] == [("POST", "/v1/tasks"), ("PUT", "/v1/uploads/t1")]
    assert calls[-1] == ("GET", "/v1/results/t1.zip")

    state.update(polls=0, ocr_mode="ocr")
    assert mineru_client.parse_to_zip(pdf, "http://mineru:8000", tier="basic", ocr_mode="ocr") == b"ZIPDATA"


def test_pdf_parser_mineru_falls_back_when_service_down(tmp_path, monkeypatch):
    from tests.samples import make_report_pdf

    monkeypatch.setattr(get_settings(), "mineru_api_url", "http://127.0.0.1:9")
    parsed = parse_file(make_report_pdf(tmp_path / "r.pdf"), "pdf", pdf_mode="mineru")
    assert parsed.stats.get("mineru_error")
    assert any(b.kind == "table" for b in parsed.blocks)


def _chart_page_pdf(path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_font(fontname="cjk", fontbuffer=pymupdf.Font("china-s").buffer)
    page.insert_text((72, 100), "图 3 医疗行业并购数量（件）", fontname="cjk", fontsize=11)
    page.insert_image(pymupdf.Rect(72, 110, 472, 350), stream=_png(400, 240))
    page.insert_text((300, 200), "95", fontname="cjk", fontsize=9)  # 叠在位图上的数值标签
    page.insert_text((72, 368), "资料来源：IT 桔子", fontname="cjk", fontsize=9)
    page.insert_text((72, 420), "正文段落，与图表无关。", fontname="cjk", fontsize=10.5)
    doc.save(path)
    return path


def test_page_images_capture_title_and_source(tmp_path):
    doc = pymupdf.open(_chart_page_pdf(tmp_path / "c.pdf"))
    results = page_images(doc[0], set(), {})
    assert len(results) == 1
    block, title = results[0]
    assert title == "图 3 医疗行业并购数量（件）"
    assert block.caption == "图 3 医疗行业并购数量（件） 资料来源：IT 桔子"
    # 截图是页面区域渲染（含叠加文字和标题），不是原始位图
    shot = pymupdf.Pixmap(block.image.data)
    assert shot.height > 240 * 200 / 72 * 0.9
    assert (block.image.width, block.image.height) == (400, 240)


def test_fast_parse_puts_image_after_its_title(tmp_path):
    parsed = parse_file(_chart_page_pdf(tmp_path / "c.pdf"), "pdf", pdf_mode="fast")
    kinds = [b.kind for b in parsed.blocks]
    idx = kinds.index("image")
    assert "图 3" in parsed.blocks[idx - 1].text


def test_chunks_bind_table_and_image_with_title_and_notes():
    blocks = [
        Block("heading", "第五节", 1, level=1),
        Block("text", "正文" * 50 + "。", 1),
        Block("text", "合同资产 单位：元", 1),
        Block("table", "|项目|期末|\n|---|---|\n|原材料|145,301,523.29|", 1),
        Block("text", "注：期末余额不含减值准备。", 1),
        Block("image", "[图片] 柱状图……", 1, caption="图 3 不良贷款率 资料来源：公司公告"),
        Block("text", "后续正文。", 1),
    ]
    parents = build_chunks(blocks, parent_chars=2000, child_chars=400, overlap=0)
    children = parents[0].children
    assert [c.source_type for c in children] == ["text", "table", "image", "text"]
    table = children[1].content
    assert table.startswith("合同资产 单位：元\n|项目|期末|")
    assert table.endswith("注：期末余额不含减值准备。")
    assert children[2].content.startswith("图 3 不良贷款率 资料来源：公司公告\n[图片]")
    assert "合同资产" not in children[0].content and "注：" not in children[3].content


def test_table_title_survives_parent_boundary_and_reaches_parent():
    """报告里十几张同结构的表只有表名不同：表名分成几行、又刚好落在父块边界上时，也要和表格在一起。"""
    table = "|项目|第一季度|第四季度|\n|---|---|---|\n|个人存款|352,897.78|359,022.53|"
    blocks = [
        Block("heading", "附录", 1, level=1),
        Block("text", "上一张表的说明。" * 30, 1),
        Block("text", "附表10 2016年中资大型银行资产负债表", 2),
        Block("text", "（季末余额）", 2),
        Block("text", "单位：亿元", 2),
        Block("table", table, 2),
        Block("text", "注：数据来源于人民银行。", 2),
    ]
    parents = build_chunks(blocks, parent_chars=260, child_chars=400, overlap=0)
    owner = next(p for p in parents if any(c.source_type == "table" for c in p.children))
    child = next(c for c in owner.children if c.source_type == "table")
    assert child.content.startswith("附表10 2016年中资大型银行资产负债表 （季末余额） 单位：亿元\n|项目|")
    assert child.content.endswith("注：数据来源于人民银行。")
    assert owner.content.startswith("附表10 2016年中资大型银行资产负债表")  # 交给大模型的父块里也有表名
    assert not any(
        c.content.startswith("附表10") for p in parents for c in p.children if c.source_type == "text"
    )


def test_split_table_pieces_all_carry_title():
    rows = "\n".join(f"|r{i}|{i}|" for i in range(60))
    blocks = [Block("table", f"|项目|值|\n|---|---|\n{rows}", 1, caption="表 5 合同资产")]
    children = build_chunks(blocks, parent_chars=5000, child_chars=100, overlap=0)[0].children
    assert len(children) > 1
    assert all(c.content.startswith("表 5 合同资产\n|项目|值|") for c in children)


def test_document_title_in_embedding_text():
    title = document_title("2021-03-23__苏州科达科技股份有限公司__603660__苏州科达__2020年__年度报告.pdf")
    assert title == "2021-03-23 苏州科达科技股份有限公司 603660 苏州科达 2020年 年度报告"
    assert embedding_text("第十节 > 外币", "内容", title).startswith(f"{title} > 第十节 > 外币\n")
    assert embedding_text("", "内容") == "内容"


def test_full_pipeline_with_mineru_result(tmp_path, fake_llm, memory_qdrant, monkeypatch):
    """MinerU 模式走完整入库流程：解析器统计与通用统计同名（tables）时不能冲突。"""
    from sqlalchemy import select

    from app.db.session import get_sync_sessionmaker
    from app.ingest import mineru_parser
    from app.models import Chunk, IngestJob, JobStatus
    from app.worker.pipeline import run_pipeline
    from app.worker.stages import INGEST_STAGES
    from tests.samples import make_report_pdf
    from tests.test_ingest import _make_job

    def fake_mineru(path, progress=None, stats=None):
        return mineru_parser.zip_to_blocks(_result_zip(), stats)

    monkeypatch.setattr(mineru_parser, "parse_pdf_with_mineru", fake_mineru)
    monkeypatch.setattr(get_settings(), "pdf_parser", "mineru")
    job_id, _ = _make_job(make_report_pdf(tmp_path / "m.pdf"))
    with get_sync_sessionmaker()() as s:
        assert run_pipeline(s, job_id, INGEST_STAGES) == JobStatus.succeeded
        job = s.get(IngestJob, job_id)
        assert job.stats["parser"] == "mineru" and job.stats["tables"] == 1
        assert "MinerU" in (job.message or "") or job.stats.get("mineru_tables") == 1
        table = s.scalar(
            select(Chunk).where(Chunk.document_id == job.document_id, Chunk.source_type == "table")
        )
        first_line = table.content.splitlines()[0]
        assert "表 12 债券投资按评级分布" in first_line and "不含应计利息" in first_line
        image = s.scalar(
            select(Chunk).where(Chunk.document_id == job.document_id, Chunk.source_type == "image")
        )
        assert image.content.startswith("图 3 不良贷款率走势")


def test_mineru_client_cancels_task_when_aborted(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/v1/tasks":
            return httpx.Response(
                201,
                json={
                    "task_id": "t9",
                    "status": "pending",
                    "files": [{"file_name": "a.pdf", "status": "pending"}],
                },
            )
        if request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={"task_id": "t9", "status": "canceled"})
        return httpx.Response(
            200,
            json={
                "task_id": "t9",
                "status": "running",
                "files": [{"file_name": "a.pdf", "status": "running"}],
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        mineru_client.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(mineru_client.time, "sleep", lambda _s: None)

    class UserCancelled(Exception):
        pass

    def on_status(_s):
        raise UserCancelled()

    with pytest.raises(UserCancelled):
        mineru_client.parse_to_zip(pdf, "http://mineru:8010", on_status=on_status)
    assert calls[-1] == ("POST", "/v1/tasks/t9/cancel")


def test_garbled_text_layer_forces_ocr(tmp_path, monkeypatch):
    from app.ingest import mineru_client, mineru_parser
    from tests.samples import make_report_pdf

    class Page:
        def __init__(self, text):
            self.text = text

        def get_text(self):
            return self.text

    class Doc:
        def __init__(self, texts):
            self.pages = [Page(t) for t in texts]
            self.page_count = len(texts)

        def __getitem__(self, i):
            return self.pages[i]

    # 德勤报告的真实情况：「银行」被抽成「ᆀႜ」
    assert mineru_parser.garbled_ratio(Doc(["ጨԨ߾ਏ ᆀႜ 资本工具 2024"])) >= 0.4
    assert mineru_parser.garbled_ratio(Doc(["中国银行 Bank of America 2024年"])) == 0

    seen = {}

    def fake_zip(path, api_url, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(mineru_client, "parse_to_zip", fake_zip)
    monkeypatch.setattr(mineru_parser, "garbled_ratio", lambda doc, max_pages=30: 0.75)
    stats: dict = {}
    with pytest.raises(RuntimeError):
        mineru_parser.parse_pdf_with_mineru(make_report_pdf(tmp_path / "r.pdf"), stats=stats)
    assert seen["ocr_mode"] == "ocr" and stats["text_layer_garbled"] == 0.75


def test_mineru_result_is_cached_by_file_and_options(tmp_path, monkeypatch):
    from app.ingest import mineru_client, mineru_parser
    from tests.samples import make_report_pdf

    monkeypatch.setattr(get_settings(), "upload_dir", tmp_path / "up")
    calls = []

    def fake_zip(path, api_url, **kw):
        calls.append(kw["ocr_mode"])
        raise RuntimeError("stop")  # 首次调用失败：不应写缓存

    monkeypatch.setattr(mineru_client, "parse_to_zip", fake_zip)
    pdf = make_report_pdf(tmp_path / "r.pdf")
    with pytest.raises(RuntimeError):
        mineru_parser.parse_pdf_with_mineru(pdf)
    assert not (tmp_path / "up" / "mineru_cache").exists()

    data = _result_zip()
    monkeypatch.setattr(mineru_client, "parse_to_zip", lambda path, api_url, **kw: calls.append(kw) or data)
    first_stats: dict = {}
    blocks1 = mineru_parser.parse_pdf_with_mineru(pdf, stats=first_stats)
    second_stats: dict = {}
    blocks2 = mineru_parser.parse_pdf_with_mineru(pdf, stats=second_stats)
    assert len(calls) == 2  # 第二次命中缓存，没有再调 MinerU
    assert "mineru_sec" in first_stats and second_stats.get("mineru_cached")
    assert [b.text for b in blocks1[0]] == [b.text for b in blocks2[0]]
