"""生成测试用 PDF：两页，含标题、正文、表格、一张大图（图表）和一个小 logo。"""

from pathlib import Path

import pymupdf


def make_report_pdf(path: Path, company: str = "招商银行", revenue: str = "3,375") -> Path:
    doc = pymupdf.open()
    font = pymupdf.Font("china-s")
    chart = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 240), False)
    chart.set_rect(chart.irect, (200, 220, 255))
    for x in range(40, 360, 60):
        chart.set_rect(pymupdf.IRect(x, 240 - (x % 200) - 20, x + 30, 240), (30, 80, 200))
    logo = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 24, 24), False)
    logo.set_rect(logo.irect, (255, 0, 0))

    sections = [
        (
            "第一节 经营情况",
            "1.1 收入与利润",
            f"{company}2024年营业收入为人民币{revenue}亿元，净利润1,484亿元。",
        ),
        ("第二节 风险管理", "2.1 资产质量", f"{company}2024年末不良贷款率0.95%，拨备覆盖率411.98%。"),
    ]
    for title, sub, sentence in sections:
        page = doc.new_page()
        page.insert_font(fontname="cjk", fontbuffer=font.buffer)
        y = 72
        page.insert_text((72, y), title, fontname="cjk", fontsize=20)
        y += 40
        page.insert_text((72, y), sub, fontname="cjk", fontsize=15)
        y += 28
        for _ in range(4):
            page.insert_text((72, y), sentence, fontname="cjk", fontsize=10.5)
            y += 16
        rows = [["项目", "2024年", "2023年"], ["营业收入", revenue, "3,391"], ["净利润", "1,484", "1,466"]]
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                rect = pymupdf.Rect(72 + c * 120, y + r * 20, 72 + (c + 1) * 120, y + (r + 1) * 20)
                page.draw_rect(rect, color=(0, 0, 0), width=0.8)
                page.insert_text((rect.x0 + 4, rect.y1 - 6), val, fontname="cjk", fontsize=10)
        y += 80
        page.insert_image(pymupdf.Rect(72, y, 472, y + 240), pixmap=chart)
        page.insert_image(pymupdf.Rect(540, 20, 564, 44), pixmap=logo)
    doc.save(path)
    return path
