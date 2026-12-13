"""文档解析：把各种格式统一成按阅读顺序排列的 Block 列表。

PDF 用 PyMuPDF4LLM：本地 CPU 运行、无需下载模型，能识别标题层级（按字号）和表格（转 Markdown）。
图片单独抽取，带上页面面积占比，供后续过滤小图。
"""

import hashlib
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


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


def parse_pdf(path: Path, progress: ProgressFn | None = None) -> ParsedDocument:
    import pymupdf
    import pymupdf4llm

    doc = pymupdf.open(path)
    page_count = doc.page_count
    blocks: list[Block] = []
    seen_xrefs: set[int] = set()
    stats = {"images_found": 0, "images_repeated": 0}
    for i, page in enumerate(doc):
        md = pymupdf4llm.to_markdown(
            doc, pages=[i], write_images=False, embed_images=False, show_progress=False, ignore_images=True
        )
        blocks.extend(markdown_to_blocks(md, page=i + 1))

        page_area = max(page.rect.width * page.rect.height, 1.0)
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref") or 0
            stats["images_found"] += 1
            if xref <= 0:
                continue
            if xref in seen_xrefs:  # 同一图片对象在多页出现（页眉 logo 等），只处理一次
                stats["images_repeated"] += 1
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
            blocks.append(Block("image", "", i + 1, image=image))
        if progress:
            progress((i + 1) / page_count)
    doc.close()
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


def parse_file(path: Path, file_type: str, progress: ProgressFn | None = None) -> ParsedDocument:
    parser = PARSERS.get(file_type.lower())
    if parser is None:
        raise ValueError(f"不支持的文件类型: {file_type}")
    return parser(path, progress)
