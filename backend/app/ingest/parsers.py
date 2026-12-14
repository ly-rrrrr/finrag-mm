"""文档解析：把各种格式统一成按阅读顺序排列的 Block 列表。

PDF 用 PyMuPDF4LLM：本地 CPU 运行、无需下载模型，能识别标题层级（按字号）和表格（转 Markdown）。
图片不直接抽取 PDF 里嵌入的位图，而是按页面区域"截图"：嵌入图片和矢量图表的区域合并后，连同上方标题、
下方资料来源一起渲染成 PNG 交给 VLM。很多报告的坐标轴数值、图例是叠在位图上的 PDF 文字，只抽位图会丢掉它们。
"""

import hashlib
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from app.core.config import get_settings


@dataclass
class ImageRef:
    data: bytes
    mime: str
    width: int
    height: int
    area_ratio: float  # 占页面（或幻灯片）面积的比例；独立图片文件为 1
    sha256: str = ""

    def __post_init__(self) -> None:
        if not self.sha256:
            self.sha256 = hashlib.sha256(self.data).hexdigest()


@dataclass
class Block:
    kind: str  # heading | text | table | image
    text: str
    page: int | None = None  # 从 1 开始
    level: int = 0  # 标题层级
    image: ImageRef | None = None
    caption: str = ""  # 图表 / 表格的标题、单位、资料来源等邻近说明文字（切块时和内容绑在一起）


@dataclass
class ParsedDocument:
    blocks: list[Block]
    page_count: int | None = None
    stats: dict = field(default_factory=dict)


ProgressFn = Callable[[float], None]

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _clean_inline(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).strip()


def markdown_to_blocks(md: str, page: int | None = None) -> list[Block]:
    blocks: list[Block] = []
    para: list[str] = []
    table: list[str] = []

    def flush_para() -> None:
        if para:
            text = _clean_inline(" ".join(line.strip() for line in para))
            if text:
                blocks.append(Block("text", text, page))
            para.clear()

    def flush_table() -> None:
        if table:
            blocks.append(Block("table", "\n".join(table), page))
            table.clear()

    for raw in md.splitlines():
        line = raw.rstrip()
        if line.lstrip().startswith("|"):
            flush_para()
            table.append(line.strip())
            continue
        flush_table()
        if m := _HEADING.match(line.strip()):
            flush_para()
            title = _clean_inline(m.group(2))
            if title:
                blocks.append(Block("heading", title, page, level=len(m.group(1))))
        elif not line.strip() or line.strip().startswith("![") or set(line.strip()) <= set("-*_ "):
            flush_para()
        else:
            para.append(line)
    flush_para()
    flush_table()
    return blocks


_NOTE_PREFIX = re.compile(r"^\s*(资料来源|数据来源|来源|注[:：\s]|备注|单位[:：]|Source|Note)", re.I)
_TITLE_MAX_CHARS = 80
_RENDER_DPI = 200
_RENDER_MAX_SIDE = 2000


def _image_regions(page, seen_xrefs: set[int], stats: dict) -> list[tuple[object, float, int, int]]:
    """页面上需要交给 VLM 的区域：嵌入图片 + 矢量图表，相互重叠或紧邻（≤6pt）的合并成一个区域。

    返回 (区域, 面积占比, 宽, 高)。宽高取区域内原始位图的最大像素尺寸（矢量图表按渲染尺寸），
    供"小图过滤"判断 logo / 图标。
    """
    import pymupdf

    rect = page.rect
    page_area = max(rect.width * rect.height, 1.0)
    regions: list[list] = []  # [Rect, width, height]
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref") or 0
        stats["images_found"] = stats.get("images_found", 0) + 1
        if xref <= 0:
            continue
        if xref in seen_xrefs:  # 同一图片对象在多页出现（页眉 logo 等），只处理一次
            stats["images_repeated"] = stats.get("images_repeated", 0) + 1
            continue
        seen_xrefs.add(xref)
        box = pymupdf.Rect(info["bbox"]) & rect
        if box.is_empty:
            continue
        regions.append([box, int(info.get("width", 0)), int(info.get("height", 0))])
    if get_settings().vector_charts_enabled:
        for box in vector_chart_rects(page):
            stats["vector_charts"] = stats.get("vector_charts", 0) + 1
            regions.append([box, int(box.width * 2), int(box.height * 2)])

    merged = True
    while merged:
        merged = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i][0], regions[j][0]
                if pymupdf.Rect(a.x0 - 6, a.y0 - 6, a.x1 + 6, a.y1 + 6).intersects(b):
                    regions[i] = [a | b, max(regions[i][1], regions[j][1]), max(regions[i][2], regions[j][2])]
                    del regions[j]
                    merged = True
                    break
            if merged:
                break
    return [(box, (box.width * box.height) / page_area, w, h) for box, w, h in regions]


def _nearby_text(page, region) -> tuple[str, str, object]:
    """区域上方最近的一行短文字当标题，下方以"资料来源 / 注 / 单位"开头的文字当注释；返回 (标题, 注释, 截图范围)。"""
    title, note, clip = "", "", region
    best_gap = 46.0
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        text = " ".join(text.split())
        if not text or min(x1, region.x1) - max(x0, region.x0) <= 0:  # 水平方向不重叠
            continue
        if y1 <= region.y0 + 2 and region.y0 - y1 < best_gap and len(text) <= _TITLE_MAX_CHARS:
            best_gap, title, title_box = region.y0 - y1, text, (x0, y0, x1, y1)
        elif y0 >= region.y1 - 2 and y0 - region.y1 < 30 and _NOTE_PREFIX.match(text) and len(text) <= 200:
            note = f"{note} {text}".strip()
            clip = clip | (x0, y0, x1, y1)
    if title:
        clip = clip | title_box
    return title, note, clip


def _render_region(page, clip) -> bytes:
    import pymupdf

    clip = pymupdf.Rect(clip.x0 - 6, clip.y0 - 6, clip.x1 + 6, clip.y1 + 6) & page.rect
    dpi = min(_RENDER_DPI, int(_RENDER_MAX_SIDE * 72 / max(clip.width, clip.height, 1)))
    return page.get_pixmap(clip=clip, dpi=max(dpi, 72)).tobytes("png")


def _insert_after_anchor(blocks: list[Block], new: Block, anchor: str) -> None:
    """按标题文字把图片块插回阅读顺序（标题所在段落之后）；找不到就放在页末。"""
    key = anchor[:12]
    if key:
        for i in range(len(blocks) - 1, -1, -1):
            if key in blocks[i].text:
                blocks.insert(i + 1, new)
                return
    blocks.append(new)


def page_images(page, seen_xrefs: set[int], stats: dict) -> list[tuple[Block, str]]:
    """把页面上的图片 / 图表区域截图成图片块，带上标题和资料来源；返回 (图片块, 标题)。"""
    out = []
    for region, ratio, w, h in _image_regions(page, seen_xrefs, stats):
        title, note, clip = _nearby_text(page, region)
        if ratio > 0.85:  # 整页背景图：截整页没有意义，按原区域渲染（多为扫描件或封面）
            clip = region
        image = ImageRef(_render_region(page, clip), "image/png", w, h, round(ratio, 4))
        caption = " ".join(x for x in (title, note) if x)
        out.append((Block("image", "", page.number + 1, image=image, caption=caption), title))
    return out


def _fast_page_blocks(doc, index: int, seen_xrefs: set[int], stats: dict) -> list[Block]:
    """PyMuPDF4LLM 解析单页：Markdown 文本 + 按区域截图的图片 / 图表。"""
    import pymupdf4llm

    page = doc[index]
    md = pymupdf4llm.to_markdown(
        doc, pages=[index], write_images=False, embed_images=False, show_progress=False, ignore_images=True
    )
    blocks = markdown_to_blocks(md, page=index + 1)
    for image_block, title in page_images(page, seen_xrefs, stats):
        _insert_after_anchor(blocks, image_block, title)
    return blocks


def _is_saturated(color) -> bool:
    return bool(color) and max(color) - min(color) > 0.15


def vector_chart_rects(page, max_charts: int = 3) -> list:
    """找出页面上用矢量路径画的图表（研报里的柱状图、折线图、饼图大多不是嵌入图片）。

    PyMuPDF 的 cluster_drawings 把相邻的路径聚成区域；区域面积 ≥ 4% 且含彩色填充 / 曲线 / 斜线才算图表，
    只有横竖细线的区域（表格框线、分隔线）不算。返回的区域四周外扩，把坐标轴标签和图例一起带上。
    """
    import pymupdf

    settings = get_settings()
    rect = page.rect
    page_area = max(rect.width * rect.height, 1.0)
    drawings = page.get_drawings()
    if len(drawings) < 3:
        return []
    found: list[tuple[float, pymupdf.Rect]] = []
    # 容差放宽到 20pt：柱状图的柱子之间常有空隙，默认 3pt 会被拆成一根根柱子
    for cluster in page.cluster_drawings(drawings=drawings, x_tolerance=20, y_tolerance=20):
        ratio = cluster.width * cluster.height / page_area
        if ratio < settings.image_min_area_ratio:
            continue
        inside = [d for d in drawings if cluster.contains(d["rect"])]
        items = [it for d in inside for it in d["items"]]
        curves = sum(1 for it in items if it[0] == "c")
        diagonal = sum(
            1
            for it in items
            if it[0] == "l" and abs(it[1].x - it[2].x) > 1.5 and abs(it[1].y - it[2].y) > 1.5
        )
        colored = sum(1 for d in inside if _is_saturated(d.get("fill")))
        if colored >= 3 or curves >= 10 or diagonal >= 10:
            found.append((ratio, cluster))
    rects = []
    for _, cluster in sorted(found, key=lambda x: -x[0])[:max_charts]:
        pad_x, pad_y = cluster.width * 0.08 + 6, cluster.height * 0.12 + 6
        rects.append(
            pymupdf.Rect(cluster.x0 - pad_x, cluster.y0 - pad_y, cluster.x1 + pad_x, cluster.y1 + pad_y)
            & rect
        )
    return rects


def vector_chart_images(page, max_charts: int = 3) -> list[ImageRef]:
    """矢量图表区域渲染成 PNG（测试和审计脚本用；入库走 page_images，会和嵌入图片合并并带上标题）。"""
    page_area = max(page.rect.width * page.rect.height, 1.0)
    images = []
    for box in vector_chart_rects(page, max_charts):
        data = _render_region(page, box)
        images.append(
            ImageRef(
                data,
                "image/png",
                int(box.width * 2),
                int(box.height * 2),
                round(box.width * box.height / page_area, 4),
            )
        )
    return images


def parse_pdf(path: Path, progress: ProgressFn | None = None, mode: str | None = None) -> ParsedDocument:
    import time

    import pymupdf

    from app.ingest import docling_parser
    from app.ingest.pdf_router import DOCLING, route_pages

    settings = get_settings()
    mode = mode or settings.pdf_parser
    if mode == "mineru":
        from app.ingest.mineru_parser import parse_pdf_with_mineru

        stats: dict = {"parser": "mineru"}
        try:
            blocks, page_count = parse_pdf_with_mineru(path, progress, stats)
            return ParsedDocument(blocks, page_count, stats)
        except Exception as exc:  # noqa: BLE001 - MinerU 没启动或解析失败：整份文档退回快速解析
            if type(exc).__name__ == "JobCancelled":  # 用户取消，不退回
                raise
            logger.warning(f"MinerU 解析失败，改用 PyMuPDF4LLM: {exc}")
            mode = "fast"
            fallback_error = str(exc)[:300]
    else:
        fallback_error = ""
    doc = pymupdf.open(path)
    page_count = doc.page_count
    stats: dict = {"images_found": 0, "images_repeated": 0}

    routes = route_pages(doc, mode, settings.docling_tables)
    docling_pages = [r.page for r in routes if r.engine == DOCLING]
    if docling_pages and (reason := docling_parser.unavailable_reason()):
        stats["docling_unavailable"] = reason
        docling_pages = []
    reasons: dict[str, int] = {}
    for r in routes:
        if r.page in docling_pages:
            for reason in r.reasons:
                reasons[reason] = reasons.get(reason, 0) + 1
    stats.update(pages_fast=page_count - len(docling_pages), pages_docling=len(docling_pages))
    if reasons:
        stats["route_reasons"] = reasons

    # 进度按"工作量"计：Docling 页按 4 倍权重
    total = (page_count - len(docling_pages)) + 4 * len(docling_pages) or 1
    done = 0
    by_page: dict[int, list[Block]] = {}
    seen_xrefs: set[int] = set()
    docling_set = set(docling_pages)
    for i in range(page_count):
        if i + 1 in docling_set:
            continue
        by_page[i + 1] = _fast_page_blocks(doc, i, seen_xrefs, stats)
        done += 1
        if progress:
            progress(done / total)

    if docling_pages:
        t0 = time.perf_counter()
        scanned = {r.page for r in routes if "scanned" in r.reasons}
        batch = max(1, settings.docling_batch_pages)
        for start in range(0, len(docling_pages), batch):
            pages = docling_pages[start : start + batch]
            # 只有含扫描页的批次才开 OCR，OCR 在 CPU 上很慢
            try:
                by_page.update(docling_parser.convert_pages(doc, pages, ocr=bool(scanned & set(pages))))
            except Exception as exc:  # noqa: BLE001 - Docling 出错时这批页退回快速解析，不让整份文档失败
                logger.warning(f"Docling 解析失败，第 {pages} 页改用 PyMuPDF4LLM: {exc}")
                stats["docling_errors"] = stats.get("docling_errors", 0) + len(pages)
                for p in pages:
                    by_page[p] = _fast_page_blocks(doc, p - 1, seen_xrefs, stats)
            done += 4 * len(pages)
            if progress:
                progress(done / total)
        stats["docling_sec"] = round(time.perf_counter() - t0, 2)

    doc.close()
    if fallback_error:
        stats["mineru_error"] = fallback_error
    blocks = [b for p in range(1, page_count + 1) for b in by_page.get(p, [])]
    return ParsedDocument(blocks, page_count, stats)


def _table_to_markdown(rows: list[list[str]]) -> str:
    rows = [[(c or "").replace("\n", " ").replace("|", "/").strip() for c in r] for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["|" + "|".join(rows[0]) + "|", "|" + "|".join(["---"] * width) + "|"]
    lines += ["|" + "|".join(r) + "|" for r in rows[1:]]
    return "\n".join(lines)


def parse_docx(path: Path, progress: ProgressFn | None = None) -> ParsedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[Block] = []
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = (item.style.name if item.style is not None else "") or ""
            m = re.search(r"(?:Heading|标题)\s*(\d)", style)
            if m or style == "Title":
                blocks.append(Block("heading", text, level=int(m.group(1)) if m else 1))
            else:
                blocks.append(Block("text", text))
        elif isinstance(item, Table):
            md = _table_to_markdown([[cell.text for cell in row.cells] for row in item.rows])
            if md:
                blocks.append(Block("table", md))
    for rel in document.part.rels.values():
        if "image" in rel.reltype and not rel.is_external:
            blob = rel.target_part.blob
            mime = rel.target_part.content_type
            if mime in ("image/png", "image/jpeg"):
                blocks.append(Block("image", "", image=ImageRef(blob, mime, 0, 0, area_ratio=1.0)))
    if progress:
        progress(1.0)
    return ParsedDocument(blocks)


def parse_pptx(path: Path, progress: ProgressFn | None = None) -> ParsedDocument:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    prs = Presentation(str(path))
    slide_area = max((prs.slide_width or 1) * (prs.slide_height or 1), 1)
    blocks: list[Block] = []
    total = len(prs.slides) or 1
    for i, slide in enumerate(prs.slides, start=1):
        title_shape = slide.shapes.title
        blocks.append(
            Block("heading", (title_shape.text.strip() if title_shape else "") or f"第 {i} 页", i, level=2)
        )
        for shape in slide.shapes:
            if shape is title_shape:
                continue
            if shape.has_text_frame and shape.text_frame.text.strip():
                blocks.append(Block("text", shape.text_frame.text.strip(), i))
            elif getattr(shape, "has_table", False) and shape.has_table:
                md = _table_to_markdown([[c.text for c in r.cells] for r in shape.table.rows])
                if md:
                    blocks.append(Block("table", md, i))
            elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                img = shape.image
                if img.content_type in ("image/png", "image/jpeg"):
                    ratio = (shape.width or 0) * (shape.height or 0) / slide_area
                    w, h = img.size
                    blocks.append(
                        Block("image", "", i, image=ImageRef(img.blob, img.content_type, w, h, ratio))
                    )
        if progress:
            progress(i / total)
    return ParsedDocument(blocks, page_count=len(prs.slides))


def parse_xlsx(path: Path, progress: ProgressFn | None = None, rows_per_block: int = 30) -> ParsedDocument:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    blocks: list[Block] = []
    for ws in wb.worksheets:
        rows = [["" if v is None else str(v) for v in row] for row in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c.strip() for c in r)]
        if not rows:
            continue
        blocks.append(Block("heading", ws.title, level=1))
        header, body = rows[0], rows[1:] or [[]]
        for start in range(0, len(body), rows_per_block):
            md = _table_to_markdown([header, *body[start : start + rows_per_block]])
            if md:
                blocks.append(Block("table", md))
    wb.close()
    if progress:
        progress(1.0)
    return ParsedDocument(blocks)


def parse_text(path: Path, progress: ProgressFn | None = None) -> ParsedDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".md":
        blocks = markdown_to_blocks(text)
    else:
        blocks = [Block("text", p.strip()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    if progress:
        progress(1.0)
    return ParsedDocument(blocks)


def parse_image(path: Path, progress: ProgressFn | None = None) -> ParsedDocument:
    import pymupdf

    data = path.read_bytes()
    pix = pymupdf.Pixmap(io.BytesIO(data).getvalue())
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    image = ImageRef(data, mime, pix.width, pix.height, area_ratio=1.0)
    if progress:
        progress(1.0)
    return ParsedDocument([Block("image", "", 1, image=image)], page_count=1)


PARSERS: dict[str, Callable[..., ParsedDocument]] = {
    "pdf": parse_pdf,
    "docx": parse_docx,
    "pptx": parse_pptx,
    "xlsx": parse_xlsx,
    "md": parse_text,
    "txt": parse_text,
    "png": parse_image,
    "jpg": parse_image,
    "jpeg": parse_image,
}


def parse_file(
    path: Path, file_type: str, progress: ProgressFn | None = None, pdf_mode: str | None = None
) -> ParsedDocument:
    parser = PARSERS.get(file_type.lower())
    if parser is None:
        raise ValueError(f"不支持的文件类型: {file_type}")
    if parser is parse_pdf:
        return parse_pdf(path, progress, mode=pdf_mode)
    return parser(path, progress)
