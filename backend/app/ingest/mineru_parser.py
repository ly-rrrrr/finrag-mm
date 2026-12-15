"""把 MinerU 的解析结果（structured_content.json + images/）转换成项目统一的 Block 列表。

为什么用 structured_content 而不是 markdown.md：它保留了块类型（标题层级、表格、图表、页眉页脚）、
表格和图表各自的标题（captions）与注释（footnotes），以及跨页表格的续表标记（continues_prev），
切块时才能做到"表格 / 图表和它的标题、单位、资料来源在同一块"。

- 标题：doc_title / paragraph_title → heading（带层级）
- 表格：MinerU 输出 GFM 或 HTML（有合并单元格时），HTML 统一转 Markdown，合并单元格把值复制到每个格子；
  续表（continues_prev）接到上一张表后面，去掉重复表头
- 图片 / 图表：用 MinerU 裁好的图（images/ 里），标题 + 注释作为 caption，交给 VLM 转写；
  若 MinerU 已经识别出图表数据（standard 档以上），作为正文一并保留
- 页眉、页脚、页码、边栏文字丢弃
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from html.parser import HTMLParser

from app.ingest.parsers import Block, ImageRef

_SKIP = {"header", "footer", "page_number", "aside_text", "page_footnote"}
_HEADINGS = {"doc_title", "paragraph_title", "title"}
_VISUAL = {"image", "chart"}


class _TableHTML(HTMLParser):
    """极简 HTML 表格解析：收集行 / 单元格及 rowspan、colspan。"""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._span = (1, 1)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            a = dict(attrs)

            def num(key: str) -> int:
                try:
                    return max(1, int(a.get(key) or 1))
                except ValueError:
                    return 1

            self._cell, self._span = [], (num("rowspan"), num("colspan"))
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            if not self.rows:
                self.rows.append([])
            text = " ".join("".join(self._cell).split())
            self.rows[-1].append((text, *self._span))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


_NUMERIC = re.compile(r"^[\d,.\-−()%％\s]+$")
_MAX_HEADER_ROWS = 4


def _header_rows(parser_rows: list, grid: dict, n_rows: int, n_cols: int) -> int:
    """多层表头的行数：第一行总是表头；上一行有横向合并（colspan）或有纵向合并延伸下来、
    且这一行基本没有数字时，这一行也是表头（如"期末余额"下面的"账面余额 / 跌价准备 / 账面价值"）。"""
    h = 1
    while h < min(n_rows, _MAX_HEADER_ROWS):
        prev = parser_rows[h - 1] if h - 1 < len(parser_rows) else []
        spans_down = any(rowspan > 1 for row in parser_rows[:h] for _, rowspan, _ in row)
        has_colspan = any(colspan > 1 for _, _, colspan in prev)
        cells = [grid.get((h, c), "") for c in range(n_cols)]
        numeric = sum(1 for x in cells if x and _NUMERIC.match(x))
        if (has_colspan or spans_down) and numeric == 0:
            h += 1
        else:
            break
    return h


def html_table_to_markdown(html: str) -> str:
    """HTML 表格 → Markdown。合并单元格把值复制到它覆盖的每个格子；多层表头合并成一行完整列名
    （"期末余额·账面余额"），保证每一行、每一列都能独立读懂，模型不会把"账面价值"当成"账面余额"。"""
    parser = _TableHTML()
    parser.feed(html)
    grid: dict[tuple[int, int], str] = {}
    for r, row in enumerate(parser.rows):
        c = 0
        for text, rowspan, colspan in row:
            while (r, c) in grid:
                c += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    grid[(r + dr, c + dc)] = text
            c += colspan
    if not grid:
        return ""
    n_rows = max(r for r, _ in grid) + 1
    n_cols = max(c for _, c in grid) + 1
    h = _header_rows(parser.rows, grid, n_rows, n_cols)
    header = []
    for c in range(n_cols):
        parts: list[str] = []
        for r in range(h):
            text = grid.get((r, c), "")
            if text and (not parts or parts[-1] != text):
                parts.append(text)
        header.append("·".join(parts))
    lines = ["| " + " | ".join(x.replace("|", "/") for x in header) + " |", "|" + "---|" * n_cols]
    for r in range(h, n_rows):
        cells = [grid.get((r, c), "").replace("|", "/") for c in range(n_cols)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _table_markdown(content: str) -> str:
    content = (content or "").strip()
    if "<table" in content.lower():
        return html_table_to_markdown(content)
    return content


# 一个数：可带千分位（逗号或空格，如"1 356 212.53"）、小数、百分号、括号负数
_NUMBER = re.compile(r"\(?-?\d{1,3}(?:[, ]\d{3})*(?:\.\d+)?%?\)?|\(?-?\d+(?:\.\d+)?%?\)?")


_DATE = re.compile(r"^\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?$")


def broken_table(markdown: str) -> bool:
    """表格结构是否被识别坏了：一整列 / 一整行的数字挤进了同一个单元格。

    典型情况是扫描件或文字层乱码走 OCR 时，表格线没识别出来，某一列塞进"48,124 41,751 40,801 ……"，
    数字和行名、列名都对不上。这种表与其给大模型错位的数据，不如把截图交给 VLM 重新转写。
    """
    jammed = 0
    for line in markdown.splitlines():
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        for cell in line.strip("|").split("|"):
            cell = cell.strip()
            if not cell or _DATE.match(cell) or _NUMBER.sub("", cell).strip():
                continue  # 只看纯数字的格子；"2023年12月31日""附表10"这类带文字的不算
            n = len(_NUMBER.findall(cell))
            if n >= 5:
                return True
            jammed += n >= 3
    return jammed >= 2


def _annotations(block: dict, key: str) -> str:
    return " ".join(
        " ".join(str(a.get("content", "")).split()) for a in block.get(key) or [] if a.get("content")
    )


def _append_continued(prev: Block, table: str) -> None:
    """续表接到上一张表后面：续表第一行和上一张表的表头相同就去掉（含分隔行）。"""
    prev_lines, lines = prev.text.splitlines(), table.splitlines()
    if len(lines) >= 2 and prev_lines and lines[0] == prev_lines[0]:
        lines = lines[2:]
    elif len(lines) >= 2 and set(lines[1].replace("|", "")) <= set("-: "):
        lines = [lines[0], *lines[2:]]  # 续表的"表头"其实是数据行，只去掉分隔行
    prev.text = "\n".join([*prev_lines, *lines])


def _image_size(data: bytes) -> tuple[int, int]:
    try:
        import pymupdf

        pix = pymupdf.Pixmap(data)
        return pix.width, pix.height
    except Exception:  # noqa: BLE001 - 读不出尺寸就不参与"小图"过滤
        return 0, 0


def zip_to_blocks(data: bytes, stats: dict | None = None) -> tuple[list[Block], int]:
    """解析 MinerU 结果 zip，返回 (blocks, 页数)。"""
    stats = stats if stats is not None else {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        content = json.loads(z.read("structured_content.json"))
        names = set(z.namelist())

        def read_image(source: str | None) -> bytes | None:
            if not source:
                return None
            name = source.lstrip("./")
            if name not in names:
                name = next((n for n in names if n.endswith("/" + name.rsplit("/", 1)[-1])), "")
            return z.read(name) if name else None

        blocks: list[Block] = []
        pages = content.get("pages") or []
        last_table: Block | None = None
        for page in pages:
            page_no = int(page.get("page_idx", 0)) + 1
            for b in page.get("blocks") or []:
                kind = b.get("type", "")
                text = (b.get("content") or "").strip() if isinstance(b.get("content"), str) else ""
                if kind in _SKIP:
                    continue
                if kind in _HEADINGS:
                    if text:
                        blocks.append(
                            Block(
                                "heading", text.lstrip("# ").strip(), page_no, level=int(b.get("level") or 2)
                            )
                        )
                    continue
                if kind == "table":
                    table = _table_markdown(text)
                    caption = " ".join(
                        x for x in (_annotations(b, "captions"), _annotations(b, "footnotes")) if x
                    )
                    image = read_image(b.get("image_source")) if not table or broken_table(table) else None
                    if table and image:  # 结构识别坏了：改用截图交给 VLM 转写
                        stats["tables_broken"] = stats.get("tables_broken", 0) + 1
                        table = ""
                    if b.get("continues_prev") and last_table is not None and table:
                        _append_continued(last_table, table)
                        stats["tables_continued"] = stats.get("tables_continued", 0) + 1
                        continue
                    if table:
                        last_table = Block("table", table, page_no, caption=caption)
                        blocks.append(last_table)
                        stats["mineru_tables"] = stats.get("mineru_tables", 0) + 1
                    elif image:  # 表格结构没识别出来：当图片交给 VLM
                        w, h = _image_size(image)
                        blocks.append(
                            Block("image", "", page_no, image=_ref(image, w, h, b), caption=caption)
                        )
                    continue
                if kind in _VISUAL:
                    caption = " ".join(
                        x for x in (_annotations(b, "captions"), _annotations(b, "footnotes")) if x
                    )
                    image = read_image(b.get("image_source"))
                    if image:
                        w, h = _image_size(image)
                        blocks.append(
                            Block("image", "", page_no, image=_ref(image, w, h, b), caption=caption)
                        )
                        stats["mineru_images"] = stats.get("mineru_images", 0) + 1
                    if text and not text.startswith("!["):  # MinerU 识别出的图表数据
                        body = _table_markdown(text)
                        blocks.append(
                            Block("table" if body.startswith("|") else "text", body, page_no, caption=caption)
                        )
                    continue
                if text:
                    blocks.append(Block("text", text, page_no))
    return blocks, len(pages)


def _plausible(ch: str) -> bool:
    o = ord(ch)
    return (
        o < 0x250  # 拉丁
        or 0x370 <= o <= 0x4FF  # 希腊、西里尔
        or 0x3040 <= o <= 0x30FF  # 日文假名
        or 0x3400 <= o <= 0x9FFF  # 中日韩统一汉字
        or 0xAC00 <= o <= 0xD7AF  # 韩文
        or 0xF900 <= o <= 0xFAFF
        or 0xFF00 <= o <= 0xFFEF  # 全角
    )


def garbled_ratio(doc, max_pages: int = 30) -> float:
    """文字层乱码比例：字体缺 ToUnicode 映射时，汉字会被抽成叙利亚文、泰文之类的字符。"""
    total = bad = 0
    step = max(1, doc.page_count // max_pages)
    for i in range(0, doc.page_count, step):
        for ch in doc[i].get_text():
            if ch.isalpha():
                total += 1
                bad += not _plausible(ch)
    return bad / total if total else 0.0


def parse_pdf_with_mineru(path, progress=None, stats: dict | None = None) -> tuple[list[Block], int]:
    """调用本机 mineru-api 解析整份 PDF。进度按"已用时间 / 预计时间"估算，同时让取消操作能及时生效。"""
    import time

    import pymupdf

    from app.core.config import get_settings
    from app.ingest.mineru_client import parse_to_zip

    s = get_settings()
    with pymupdf.open(path) as doc:
        expected = max(doc.page_count, 1) * s.mineru_sec_per_page
        garbled = garbled_ratio(doc)
    # 文字层是乱码时不能直接抽文字，强制整份 OCR（MinerU 的 auto 按整份文档判断，会漏掉这种情况）
    ocr_mode = "ocr" if garbled >= s.garbled_text_threshold else "auto"
    if stats is not None and ocr_mode == "ocr":
        stats["text_layer_garbled"] = round(garbled, 3)
    # 解析结果缓存：同一份文件、同样的解析参数只调用一次 MinerU。
    # 我们自己的转换逻辑（表头合并、图片绑定等）在 zip_to_blocks 里，改了它重新入库也不用重跑 MinerU
    import hashlib

    from app.ingest.mineru_client import _sha256

    key = hashlib.sha256(f"{_sha256(path)}|{s.mineru_tier}|{ocr_mode}".encode()).hexdigest()
    cache = s.upload_dir / "mineru_cache" / f"{key}.zip"
    if s.mineru_cache and cache.exists():
        if stats is not None:
            stats["mineru_cached"] = True
        return zip_to_blocks(cache.read_bytes(), stats)
    t0 = time.perf_counter()

    def on_status(_status: str) -> None:
        if progress:
            progress(min(0.95, (time.perf_counter() - t0) / expected))

    data = parse_to_zip(
        path,
        s.mineru_api_url,
        tier=s.mineru_tier,
        api_key=s.mineru_api_key or None,
        timeout=s.mineru_timeout,
        ocr_mode=ocr_mode,
        on_status=on_status,
    )
    if stats is not None:
        stats["mineru_sec"] = round(time.perf_counter() - t0, 2)
    if s.mineru_cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(cache)
        except OSError:
            pass  # 缓存写不进去不影响本次入库
    return zip_to_blocks(data, stats)


def _ref(data: bytes, w: int, h: int, block: dict) -> ImageRef:
    bbox = block.get("bbox") or [0, 0, 1, 1]
    try:
        ratio = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    except (TypeError, IndexError):
        ratio = 1.0
    mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    return ImageRef(data, mime, w, h, round(min(ratio, 1.0), 4))
