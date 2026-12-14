import pymupdf
import pytest

from app.ingest import docling_parser
from app.ingest.parsers import Block, parse_pdf
from app.ingest.pdf_router import classify_page, route_pages

FONT = pymupdf.Font("china-s")


def _page(doc):
    page = doc.new_page()
    page.insert_font(fontname="cjk", fontbuffer=FONT.buffer)
    return page


def _text_page(doc):
    page = _page(doc)
    for i in range(20):
        page.insert_text(
            (72, 72 + i * 16),
            "本行坚持稳健经营，持续推进数字化转型，服务实体经济质效不断提升。",
            fontname="cjk",
            fontsize=10,
        )


def _table_page(doc):
    page = _page(doc)
    page.insert_text((72, 60), "合并资产负债表", fontname="cjk", fontsize=14)
    for r in range(6):
        for c in range(4):
            rect = pymupdf.Rect(72 + c * 110, 80 + r * 22, 72 + (c + 1) * 110, 80 + (r + 1) * 22)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text(
                (rect.x0 + 4, rect.y1 - 6),
                f"项{r}{c}" if c == 0 else f"{r * 1000 + c:,}",
                fontname="cjk",
                fontsize=9,
            )


def _scanned_page(doc):
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 600, 800), False)
    pix.set_rect(pix.irect, (250, 250, 250))
    page.insert_image(page.rect, pixmap=pix)


def _numeric_page(doc):
    page = _page(doc)
    for i in range(30):
        page.insert_text(
            (72, 60 + i * 20),
            f"项目{i}    {i * 12345:,}    {i * 2345.67:,.2f}    {i * 3.21:.2f}%",
            fontname="cjk",
            fontsize=9,
        )


def _two_column_page(doc):
    page = _page(doc)
    left = "左栏正文内容讲述公司治理结构与董事会运作情况。" * 20
    right = "右栏正文内容讲述风险管理体系与内部控制建设。" * 20
    page.insert_textbox(pymupdf.Rect(40, 60, 290, 700), left, fontname="cjk", fontsize=10)
    page.insert_textbox(pymupdf.Rect(320, 60, 570, 700), right, fontname="cjk", fontsize=10)


def _complex_table_page(doc):
    """两层表头：「项目」跨两行，「2024年」「2023年」各跨两列。"""
    page = _page(doc)
    x0, w, h, y = 72, 90, 22, 80

    def cell(rect, text):
        page.draw_rect(rect, color=(0, 0, 0), width=0.8)
        page.insert_text((rect.x0 + 4, rect.y1 - 6), text, fontname="cjk", fontsize=9)

    cell(pymupdf.Rect(x0, y, x0 + w, y + 2 * h), "项目")
    for k, year in enumerate(["2024年", "2023年"]):
        rx = x0 + w + k * 2 * w
        cell(pymupdf.Rect(rx, y, rx + 2 * w, y + h), year)
        for j, sub in enumerate(["金额", "占比"]):
            cell(pymupdf.Rect(rx + j * w, y + h, rx + (j + 1) * w, y + 2 * h), sub)
    for r in range(5):
        for c in range(5):
            yy = y + (2 + r) * h
            cell(
                pymupdf.Rect(x0 + c * w, yy, x0 + (c + 1) * w, yy + h),
                f"科目{r}" if c == 0 else f"{r * 1000 + c:,}",
            )


@pytest.fixture
def mixed_pdf(tmp_path):
    """6 页：文字、规整表格、扫描、无框线数字报表、双栏、多层表头的复杂表格。"""
    doc = pymupdf.open()
    for build in (
        _text_page,
        _table_page,
        _scanned_page,
        _numeric_page,
        _two_column_page,
        _complex_table_page,
    ):
        build(doc)
    path = tmp_path / "mixed.pdf"
    doc.save(path)
    return path


def test_classify_pages(mixed_pdf):
    doc = pymupdf.open(mixed_pdf)
    assert [classify_page(page) for page in doc] == [
        [],
        [],  # 规整表格 PyMuPDF 能切对，不必走 Docling
        ["scanned"],
        ["numeric_table"],
        [],  # 多栏交给 PyMuPDF4LLM 的版面模型
        ["complex_table"],
    ]


def test_classify_pages_all_tables_strategy(mixed_pdf):
    doc = pymupdf.open(mixed_pdf)
    assert classify_page(doc[1], tables="all") == ["table"]
    assert "multi_column" in classify_page(doc[4], tables="all")
    assert classify_page(doc[5], tables="all") == ["table"]


def test_route_modes(mixed_pdf):
    doc = pymupdf.open(mixed_pdf)
    assert [r.engine for r in route_pages(doc, "fast")] == ["fast"] * 6
    assert [r.engine for r in route_pages(doc, "docling")] == ["docling"] * 6
    assert [r.engine for r in route_pages(doc, "auto")] == [
        "fast",
        "fast",
        "docling",
        "docling",
        "fast",
        "docling",
    ]


def test_falls_back_to_fast_when_docling_unavailable(mixed_pdf, monkeypatch):
    monkeypatch.setattr(docling_parser, "unavailable_reason", lambda: "未安装 docling")
    parsed = parse_pdf(mixed_pdf, mode="auto")
    assert parsed.stats["docling_unavailable"] == "未安装 docling"
    assert parsed.stats["pages_docling"] == 0
    assert parsed.stats["pages_fast"] == 6


def test_auto_mode_merges_docling_pages_in_order(mixed_pdf, monkeypatch):
    calls = []

    def fake_convert(src_doc, pages, ocr):
        calls.append((pages, ocr))
        return {p: [Block("text", f"docling-{p}", p)] for p in pages}

    monkeypatch.setattr(docling_parser, "unavailable_reason", lambda: None)
    monkeypatch.setattr(docling_parser, "convert_pages", fake_convert)
    seen = []
    parsed = parse_pdf(mixed_pdf, progress=seen.append, mode="auto")

    assert calls == [([3, 4, 6], True)]  # 批次里有扫描页才开 OCR
    pages = [b.page for b in parsed.blocks]
    assert pages == sorted(pages)
    assert [b.text for b in parsed.blocks if b.text.startswith("docling-")] == [
        f"docling-{p}" for p in (3, 4, 6)
    ]
    assert parsed.stats["pages_docling"] == 3
    assert parsed.stats["route_reasons"]["scanned"] == 1
    assert seen[-1] == pytest.approx(1.0)


def test_docling_batches_and_ocr_only_for_scanned(mixed_pdf, monkeypatch):
    from app.core.config import get_settings

    calls = []
    monkeypatch.setattr(get_settings(), "docling_batch_pages", 2)
    monkeypatch.setattr(docling_parser, "unavailable_reason", lambda: None)
    monkeypatch.setattr(
        docling_parser,
        "convert_pages",
        lambda d, pages, ocr: calls.append((pages, ocr)) or {p: [] for p in pages},
    )
    parse_pdf(mixed_pdf, mode="auto")
    assert calls == [([3, 4], True), ([6], False)]


def test_docling_to_blocks_maps_pages_and_skips_furniture():
    from docling_core.types.doc import (
        BoundingBox,
        DocItemLabel,
        DoclingDocument,
        ProvenanceItem,
        Size,
        TableCell,
        TableData,
    )
    from docling_core.types.doc import ImageRef as DlImageRef
    from PIL import Image

    doc = DoclingDocument(name="x")
    for p in (1, 2):
        doc.add_page(page_no=p, size=Size(width=600, height=800))

    def prov(page, left=0, t=0, r=100, b=20):
        return ProvenanceItem(page_no=page, bbox=BoundingBox(l=left, t=t, r=r, b=b), charspan=(0, 1))

    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="招商银行股份有限公司", prov=prov(1))
    doc.add_title(text="2024 年度报告", prov=prov(1))
    doc.add_heading(text="第一节 经营情况", level=1, prov=prov(1))
    doc.add_text(label=DocItemLabel.TEXT, text="营业收入 3,375 亿元。", prov=prov(1))
    cells = [
        TableCell(
            text=t,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
        )
        for r, row in enumerate([["项目", "2024"], ["净利润", "1,484"]])
        for c, t in enumerate(row)
    ]
    doc.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=cells), prov=prov(2))
    img = Image.new("RGB", (400, 240), (200, 220, 255))
    doc.add_picture(image=DlImageRef.from_pil(img, dpi=144), prov=prov(2, 0, 0, 300, 400))

    out = docling_parser.docling_to_blocks(doc, {1: 7, 2: 9})
    assert [(b.kind, b.level) for b in out[7]] == [("heading", 1), ("heading", 2), ("text", 0)]
    assert all("股份有限公司" not in b.text for b in out[7])  # 页眉被跳过
    kinds = [b.kind for b in out[9]]
    assert kinds == ["table", "image"]
    assert "净利润" in out[9][0].text and out[9][0].page == 9
    image = out[9][1].image
    assert image.mime == "image/png" and image.area_ratio == pytest.approx(0.25)


def test_docling_error_falls_back_to_fast_for_that_batch(mixed_pdf, monkeypatch):
    def broken(src_doc, pages, ocr):
        raise RuntimeError("model file missing")

    monkeypatch.setattr(docling_parser, "unavailable_reason", lambda: None)
    monkeypatch.setattr(docling_parser, "convert_pages", broken)
    parsed = parse_pdf(mixed_pdf, mode="auto")
    assert parsed.stats["docling_errors"] == 3
    assert {b.page for b in parsed.blocks if b.kind != "image"} >= {1, 2, 4, 5, 6}


def test_unavailable_when_models_dir_empty(tmp_path, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "docling_artifacts_path", str(tmp_path))
    reason = docling_parser.unavailable_reason()
    assert reason is not None  # 未安装 docling 或目录为空，都应判为不可用


def test_vector_chart_regions_are_rendered_for_vlm(tmp_path):
    from app.ingest.parsers import vector_chart_images

    doc = pymupdf.open()
    page = _page(doc)
    page.insert_text((72, 60), "2014-2018年并购项目情况", fontname="cjk", fontsize=12)
    for i, h in enumerate([8, 20, 47, 67, 95]):
        bar = pymupdf.Rect(90 + i * 80, 400 - h * 3, 140 + i * 80, 400)
        page.draw_rect(bar, color=None, fill=(0.4, 0.3, 0.8))  # 彩色填充的柱子
        page.insert_text((bar.x0 + 10, bar.y0 - 4), str(h), fontname="cjk", fontsize=9)
    page.draw_line((80, 400), (500, 400), color=(0.5, 0.5, 0.5))
    images = vector_chart_images(page)
    assert len(images) == 1
    assert images[0].mime == "image/png" and images[0].width > 300

    table_doc = pymupdf.open()
    _table_page(table_doc)
    assert vector_chart_images(table_doc[0]) == []  # 只有框线的表格不当图表


def test_fast_parse_adds_vector_chart_blocks(tmp_path):
    doc = pymupdf.open()
    _text_page(doc)
    page = doc[0]
    for i in range(4):
        page.draw_rect(
            pymupdf.Rect(100 + i * 72, 500, 160 + i * 72, 700 - i * 30), color=None, fill=(0.9, 0.3, 0.2)
        )
    path = tmp_path / "chart.pdf"
    doc.save(path)
    parsed = parse_pdf(path, mode="fast")
    assert parsed.stats["vector_charts"] == 1
    assert [b.kind for b in parsed.blocks].count("image") == 1
