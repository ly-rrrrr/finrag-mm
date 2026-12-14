"""文档解析：把各种格式统一成按阅读顺序排列的 Block 列表。

PDF 用 PyMuPDF4LLM：本地 CPU 运行、无需下载模型，能识别标题层级（按字号）和表格（转 Markdown）。
嵌入图片单独抽取，带上页面面积占比，供后续过滤小图；矢量绘制的图表按区域渲染成图片，一并交给 VLM。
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


def _fast_page_blocks(doc, index: int, seen_xrefs: set[int], stats: dict) -> list[Block]:
    """PyMuPDF4LLM 解析单页：Markdown 文本 + 单独抽取的图片。"""
    import pymupdf
    import pymupdf4llm

    page = doc[index]
    md = pymupdf4llm.to_markdown(
        doc, pages=[index], write_images=False, embed_images=False, show_progress=False, ignore_images=True
    )
    blocks = markdown_to_blocks(md, page=index + 1)

    page_area = max(page.rect.width * page.rect.height, 1.0)
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref") or 0
        stats["images_found"] = stats.get("images_found", 0) + 1
        if xref <= 0:
            continue
        if xref in seen_xrefs:  # 同一图片对象在多页出现（页眉 logo 等），只处理一次
            stats["images_repeated"] = stats.get("images_repeated", 0) + 1
            continue
        seen_xrefs.add(xref)
        x0, y0, x1, y1 = info["bbox"]
        area_ratio = max(0.0, (x1 - x0) * (y1 - y0)) / page_area
        try:
            extracted = doc.extract_image(xref)
        except Exception:  # noqa: BLE001 - 个别损坏的图片对象跳过
            continue
        if not extracted or not extracted.get("image"):
            continue
        data, ext = extracted["image"], extracted.get("ext", "png")
        if ext not in ("png", "jpeg", "jpg"):
            # JPX / JBIG2 等格式 VLM 不认识，统一转 PNG
            pix = pymupdf.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            data, ext = pix.tobytes("png"), "png"
        image = ImageRef(
            data=data,
            mime="image/jpeg" if ext in ("jpeg", "jpg") else "image/png",
            width=int(info.get("width", 0)),
            height=int(info.get("height", 0)),
            area_ratio=round(area_ratio, 4),
        )
        blocks.append(Block("image", "", index + 1, image=image))
    if get_settings().vector_charts_enabled:
        for image in vector_chart_images(page):
            stats["vector_charts"] = stats.get("vector_charts", 0) + 1
            blocks.append(Block("image", "", index + 1, image=image))
    return blocks


def _is_saturated(color) -> bool:
    return bool(color) and max(color) - min(color) > 0.15


def vector_chart_images(page, max_charts: int = 3) -> list[ImageRef]:
    """找出页面上用矢量路径画的图表（研报里的柱状图、折线图、饼图大多不是嵌入图片），渲染成 PNG 交给 VLM。

    PyMuPDF 的 cluster_drawings 把相邻的路径聚成区域；区域面积 ≥ 4% 且含彩色填充 / 曲线 / 斜线才算图表，
    只有横竖细线的区域（表格框线、分隔线）不算。裁剪时四周外扩，把坐标轴标签和图例一起带上。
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
    images = []
    for ratio, cluster in sorted(found, key=lambda x: -x[0])[:max_charts]:
        pad_x, pad_y = cluster.width * 0.08 + 6, cluster.height * 0.12 + 6
        clip = (
            pymupdf.Rect(cluster.x0 - pad_x, cluster.y0 - pad_y, cluster.x1 + pad_x, cluster.y1 + pad_y)
            & rect
        )
        pix = page.get_pixmap(clip=clip, dpi=144)
        images.append(
            ImageRef(
                data=pix.tobytes("png"),
                mime="image/png",
                width=pix.width,
                height=pix.height,
                area_ratio=round(ratio, 4),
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
