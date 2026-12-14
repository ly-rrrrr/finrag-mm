"""路由审计：检验"哪些页交给 Docling"的规则是否靠谱。

从评测文档里抽样含表格的页（一半被路由给 Docling，一半没有），每页同时用 PyMuPDF4LLM 和 Docling 解析，
以 Docling 的表格为参照，按"行"比对 PyMuPDF 切出的表格：

- 行匹配 F1 < 0.7 记为"快速解析切坏了"（列错位、行合并、整张表没识别出来都会体现为行对不上）
- 路由了且确实切坏了 = 该路由；路由了但其实没坏 = 浪费；没路由但切坏了 = 漏判（影响答案的那种错误）

输出 route_audit.json（每页特征 + 结果，用于调阈值）和 route_audit.html（页面截图与两种解析结果并排，供人工复核）。
Docling 只在 Worker 镜像里有，所以在 Worker 容器中运行：

    docker compose exec worker python -m evaluation.route_audit --n 60

60 页约 10 分钟（每页都要过一遍 Docling），不调用任何付费模型。
"""

import argparse
import base64
import html
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import pymupdf

from app.core.config import get_settings
from app.ingest import docling_parser
from app.ingest.parsers import _fast_page_blocks
from app.ingest.pdf_router import _grid_lines, classify_page

DATA = Path("/data/eval/finrag20")
RESULTS = Path("/data/eval/results")
BAD_F1 = 0.7


# —— 表格比对 ——


def _norm(cell: str) -> str:
    return re.sub(r"[\s,，*`]", "", cell or "")


def table_rows(blocks) -> list[tuple[str, ...]]:
    """取出页面上所有 Markdown 表格的行（去掉分隔行和空单元格），每行是规范化后的单元格元组。"""
    rows = []
    for b in blocks:
        if b.kind != "table":
            continue
        for line in b.text.splitlines():
            cells = [_norm(c) for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("-:") for c in cells):
                continue  # 分隔行 |---|---|
            cells = tuple(c for c in cells if c)
            if cells:
                rows.append(cells)
    return rows


def row_f1(reference: list[tuple], candidate: list[tuple]) -> float | None:
    """以参照表格的行为准，按行精确匹配（多重集）。参照没有表格时返回 None（无从比较）。"""
    if not reference:
        return None
    if not candidate:
        return 0.0
    ref, cand = Counter(reference), Counter(candidate)
    hit = sum((ref & cand).values())
    precision, recall = hit / sum(cand.values()), hit / sum(ref.values())
    return round(2 * precision * recall / (precision + recall), 3) if hit else 0.0


# —— 抽样 ——


def page_features(page) -> dict:
    text = page.get_text("text")
    chars = sum(1 for c in text if not c.isspace())
    grid = _grid_lines(page)
    tables = page.find_tables().tables if grid >= 6 else []
    merged_ratio, merged_rows = 0.0, 0
    for t in tables:
        rows = t.extract()
        cells = [c for r in rows for c in r]
        if cells:
            merged_ratio = max(merged_ratio, sum(c is None for c in cells) / len(cells))
            merged_rows = max(merged_rows, sum(1 for r in rows if any(c is None for c in r)))
    return {
        "chars": chars,
        "digit_ratio": round(sum(c.isdigit() for c in text) / chars, 3) if chars else 0.0,
        "grid_lines": grid,
        "tables_found": len(tables),
        "max_merged_ratio": round(merged_ratio, 3),
        "max_merged_rows": merged_rows,
    }


def sample_pages(data: Path, n: int, seed: int) -> list[dict]:
    """只在"像表格"的页里抽：有框线表格，或数字占比高。被路由 / 未被路由各占一半。"""
    routed, kept = [], []
    for pdf in sorted((data / "docs").glob("*.pdf")):
        doc = pymupdf.open(pdf)
        for i, page in enumerate(doc, start=1):
            feats = page_features(page)
            if not feats["tables_found"] and feats["digit_ratio"] <= 0.3:
                continue
            reasons = classify_page(page, get_settings().docling_tables)
            item = {"file": pdf.name, "page": i, "reasons": reasons, **feats}
            (routed if reasons else kept).append(item)
        doc.close()
    rng = random.Random(seed)
    half = n // 2
    picked = rng.sample(routed, min(half, len(routed))) + rng.sample(kept, min(n - half, len(kept)))
    return sorted(picked, key=lambda x: (x["file"], x["page"]))


# —— 报告 ——


def _thumb(doc, page_no: int) -> str:
    pix = doc[page_no - 1].get_pixmap(dpi=80)
    return "data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode()


def _blocks_text(blocks) -> str:
    return "\n\n".join(b.text for b in blocks if b.kind in ("table", "text", "heading"))[:4000]


def render_html(items: list[dict], summary: dict) -> str:
    head = f"""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>路由审计</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;width:100%;table-layout:fixed}}th:nth-child(1){{width:280px}}th:nth-child(2){{width:170px}}
td,th{{border:1px solid #ddd;padding:4px 8px;vertical-align:top}}pre{{white-space:pre-wrap;font-size:12px;max-height:420px;overflow:auto;margin:0}}
.miss{{background:#fde2e1}}.waste{{background:#fff4d6}}.ok{{background:#e7f6ea}}img{{width:260px}}</style>
<h1>路由审计</h1><pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=2))}</pre>
<p>红色 = 漏判（快速解析切坏了但没路由），黄色 = 浪费（路由了但快速解析其实没问题），绿色 = 判断正确。</p>
<table><tr><th>页面</th><th>判定</th><th>PyMuPDF4LLM</th><th>Docling（参照）</th></tr>"""
    rows = []
    for it in items:
        css = {"miss": "miss", "waste": "waste"}.get(it["verdict"], "ok")
        rows.append(
            f'<tr class="{css}"><td>{html.escape(it["file"][:30])}<br>第 {it["page"]} 页<br>'
            f'<a href="{it["thumb"]}" target="_blank"><img src="{it.pop("thumb")}"></a></td>'
            f"<td>{it['verdict']}<br>路由原因：{it['reasons'] or '无'}<br>行 F1：{it['row_f1']}<br>"
            f"合并单元格占比 {it['max_merged_ratio']}<br>含合并行 {it['max_merged_rows']}<br>"
            f"数字占比 {it['digit_ratio']}</td>"
            f"<td><pre>{html.escape(it.pop('fast_text'))}</pre></td>"
            f"<td><pre>{html.escape(it.pop('docling_text'))}</pre></td></tr>"
        )
    return head + "".join(rows) + "</table></html>"


def main() -> None:
    ap = argparse.ArgumentParser(description="检验 PDF 页路由规则")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if reason := docling_parser.unavailable_reason():
        raise SystemExit(f"Docling 不可用：{reason}（请在 worker 容器里运行）")
    items = sample_pages(args.data, args.n, args.seed)
    print(
        f"抽样 {len(items)} 页：路由 {sum(1 for x in items if x['reasons'])}，未路由 {sum(1 for x in items if not x['reasons'])}"
    )

    t0 = time.perf_counter()
    by_file: dict[str, list[dict]] = {}
    for it in items:
        by_file.setdefault(it["file"], []).append(it)
    for file, its in by_file.items():
        doc = pymupdf.open(args.data / "docs" / file)
        pages = [it["page"] for it in its]
        docling_blocks = docling_parser.convert_pages(doc, pages, ocr=False)
        for it in its:
            fast = _fast_page_blocks(doc, it["page"] - 1, set(), {})
            ref = docling_blocks.get(it["page"], [])
            it["row_f1"] = row_f1(table_rows(ref), table_rows(fast))
            it["fast_rows"], it["docling_rows"] = len(table_rows(fast)), len(table_rows(ref))
            bad = it["row_f1"] is not None and it["row_f1"] < BAD_F1
            it["fast_bad"] = bad
            it["verdict"] = ("needed" if bad else "waste") if it["reasons"] else ("miss" if bad else "ok")
            it["thumb"] = _thumb(doc, it["page"])
            it["fast_text"], it["docling_text"] = _blocks_text(fast), _blocks_text(ref)
        doc.close()
        print(f"  {file[:30]}：{len(its)} 页，累计 {time.perf_counter() - t0:.0f}s")

    verdicts = Counter(it["verdict"] for it in items)
    routed = [it for it in items if it["reasons"]]
    kept = [it for it in items if not it["reasons"]]
    summary = {
        "settings": {"docling_tables": get_settings().docling_tables, "bad_if_row_f1_below": BAD_F1},
        "pages": len(items),
        "verdicts": dict(verdicts),
        # 路由精确率：路由的页里真正需要 Docling 的比例；漏判率：没路由的页里其实被切坏的比例
        "routing_precision": round(verdicts["needed"] / len(routed), 3) if routed else None,
        "miss_rate": round(verdicts["miss"] / len(kept), 3) if kept else None,
        "docling_sec": round(time.perf_counter() - t0, 1),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = render_html(items, summary)
    (RESULTS / "route_audit.json").write_text(
        json.dumps({"summary": summary, "pages": items}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS / "route_audit.html").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"报告：{RESULTS / 'route_audit.html'}（在 data/eval/results 下用浏览器打开）")


if __name__ == "__main__":
    main()
