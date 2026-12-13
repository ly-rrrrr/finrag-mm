"""PDF 按页路由：先用几毫秒的启发式判断每页的版面复杂度，再决定交给哪个解析器。

- 简单文字页 → PyMuPDF4LLM（每页 < 0.5 秒）
- 表格页（有框线表格，或数字密集的无框线报表）、扫描页、多栏排版 → Docling（每页约 2 秒，版面与表格识别更准）

金融年报里大部分是纯文字页，按页分流能把慢的解析只花在真正需要的页上。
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


def classify_page(page) -> list[str]:
    """返回需要走 Docling 的原因；空列表表示简单页。"""
    reasons: list[str] = []
    text = page.get_text("text")
    chars = sum(1 for c in text if not c.isspace())
    if chars < 30 and _image_coverage(page) > 0.6:
        return ["scanned"]
    if _grid_lines(page) >= 6 and page.find_tables().tables:
        reasons.append("table")
    elif chars > 200 and sum(c.isdigit() for c in text) / chars > 0.3:
        reasons.append("numeric_table")  # 无框线的财务报表：数字占比高
    if _is_multi_column(page):
        reasons.append("multi_column")
    return reasons


def route_pages(doc, mode: str = "auto") -> list[PageRoute]:
    routes = []
    for i, page in enumerate(doc, start=1):
        if mode == FAST:
            routes.append(PageRoute(i, FAST))
        elif mode == DOCLING:
            routes.append(PageRoute(i, DOCLING, ["forced"]))
        else:
            reasons = classify_page(page)
            routes.append(PageRoute(i, DOCLING if reasons else FAST, reasons))
    return routes
