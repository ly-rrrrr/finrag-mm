"""PDF 按页路由：先用几毫秒的启发式判断每页的版面复杂度，再决定交给哪个解析器。

- 简单文字页、规整表格页、多栏页 → PyMuPDF4LLM（每页 < 0.5 秒；版面模型能处理多栏阅读顺序，规整表格能直接转 Markdown）
- 复杂表格页（合并单元格多）、无框线的数字报表、扫描页 → Docling（表格结构识别更准，CPU 上每页数秒）

第一版把所有带框线表格的页和多栏页都交给 Docling，20 题评测集 553 页里路由了 341 页，入库花了 2.3 小时；
抽查发现多栏几乎都是"左标签右数字"的表格误判，大多数表格 PyMuPDF 也能正确切出行列。
DOCLING_TABLES=all 可恢复旧策略做对比。
"""

from dataclasses import dataclass, field

FAST = "fast"
DOCLING = "docling"


@dataclass
class PageRoute:
    page: int  # 从 1 开始
    engine: str
    reasons: list[str] = field(default_factory=list)


def _image_coverage(page) -> float:
    rect = page.rect
    area = max(rect.width * rect.height, 1.0)
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        x0, y0, x1, y1 = max(x0, rect.x0), max(y0, rect.y0), min(x1, rect.x1), min(y1, rect.y1)
        covered += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return min(covered / area, 1.0)


def _grid_lines(page) -> int:
    """水平 / 竖直的细线和矩形数量：表格框线的信号。只取矢量路径，代价约 0.2 毫秒。"""
    count = 0
    for d in page.get_drawings():
        for item in d.get("items", []):
            op = item[0]
            if op == "re":
                count += 1
            elif op == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) < 1.5 or abs(p1.x - p2.x) < 1.5:
                    count += 1
    return count


def _is_multi_column(page) -> bool:
    """左右两半各有成段文字（每侧 ≥150 字），且两栏在纵向上大面积重叠，判为多栏排版。"""
    width = page.rect.width
    left, right = [], []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        n = len(text.strip())
        if n < 20 or (x1 - x0) > width * 0.48:
            continue
        if x1 <= width * 0.55:
            left.append((y0, y1, n))
        elif x0 >= width * 0.45:
            right.append((y0, y1, n))
    if sum(n for *_, n in left) < 150 or sum(n for *_, n in right) < 150:
        return False
    top = max(min(b[0] for b in left), min(b[0] for b in right))
    bottom = min(max(b[1] for b in left), max(b[1] for b in right))
    return bottom - top > page.rect.height * 0.2


def is_complex_table(table) -> bool:
    """PyMuPDF 对合并单元格返回 None。合并单元格占比 ≥ 10%，或有两行以上含合并单元格（多层表头），
    说明表格结构复杂，PyMuPDF 容易错列；单行合并（如表格标题行）不算。"""
    rows = table.extract()
    cells = [c for row in rows for c in row]
    if not cells:
        return False
    merged_rows = sum(1 for row in rows if any(c is None for c in row))
    return sum(c is None for c in cells) / len(cells) >= 0.1 or merged_rows >= 2


def classify_page(page, tables: str = "complex") -> list[str]:
    """返回需要走 Docling 的原因；空列表表示交给 PyMuPDF4LLM。

    tables="complex"：只有合并单元格多、表头多层的表格才算复杂表格；"all"：有框线表格就走 Docling（第一版策略）。
    """
    text = page.get_text("text")
    chars = sum(1 for c in text if not c.isspace())
    if chars < 30 and _image_coverage(page) > 0.6:
        return ["scanned"]
    reasons: list[str] = []
    found = page.find_tables().tables if _grid_lines(page) >= 6 else []
    if found:
        if tables == "all":
            reasons.append("table")
        elif any(is_complex_table(t) for t in found):
            reasons.append("complex_table")
    elif chars > 200 and sum(c.isdigit() for c in text) / chars > 0.3:
        reasons.append("numeric_table")  # 没有框线、PyMuPDF 切不出来的财务报表：数字占比高
    if tables == "all" and _is_multi_column(page):
        reasons.append("multi_column")
    return reasons


def route_pages(doc, mode: str = "auto", tables: str = "complex") -> list[PageRoute]:
    routes = []
    for i, page in enumerate(doc, start=1):
        if mode == FAST:
            routes.append(PageRoute(i, FAST))
        elif mode == DOCLING:
            routes.append(PageRoute(i, DOCLING, ["forced"]))
        else:
            reasons = classify_page(page, tables)
            routes.append(PageRoute(i, DOCLING if reasons else FAST, reasons))
    return routes
