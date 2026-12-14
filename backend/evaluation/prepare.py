"""从原始数据集抽取 20 道评测题，生成可直接入库的评测语料。

- ViDoRe V3 金融（英文）：美国银行 2024 年 10-K 全本（305 页），抽 10 道单文档题，按题型分层。
- FinRAGBench-V（中文）：10 份不同的报告各抽 1 题，按类别配额（表格计算 / 表格比较 / 图表抽取 / 图表计算）；
  为控制入库规模，每份只截取答案页前后各 ``--window`` 页，题目的标准页码随之换算。

用法（在有原始数据的机器上运行一次）：
    python -m evaluation.prepare --vidore-dir <vidore_v3_finance_en> --finrag-dir <finragbench_v> --out data/eval/finrag20
ViDoRe 的 corpus 很大（1.2GB），可以用 ``--vidore-corpus-map`` 传入预先导出的 {corpus_id, doc_id, page} JSON。
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

FINRAG_QUOTA = {
    "Table-Numerical Calculation": 4,
    "Table-Compare and Sort": 2,
    "Chart-Information Extraction": 2,
    "Chart-Numerical Calculation": 2,
}
FINRAG_DOCS = [
    "2021-03-23__苏州科达科技股份有限公司__603660__苏州科达__2020年__年度报告",
    "中国银行股份有限公司2024年半年度报告",
    "2022金融行业薪酬趋势报告（上半年）",
    "中国工商银行股份有限公司2023年度报告",
    "周期、重构、起航-2018年中国新经济创投白皮书",
    "德勤：中国银行业2024年上半年发展回顾与展望报告",
    "2021-04-16__德尔未来科技控股集团股份有限公司__002631__德尔未来__2020年__年度报告",
    "东吴证券：保险行业2025年投资策略：资负共振，长期可期",
    "中国金融稳定报告2017",
    "《中国经济观察》",
]
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _stratified(items: list[dict], key, n: int, seed: int = 42) -> list[dict]:
    rnd = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    for g in groups.values():
        rnd.shuffle(g)
    picked: list[dict] = []
    while len(picked) < n and any(groups.values()):
        for name in sorted(groups):
            if groups[name] and len(picked) < n:
                picked.append(groups[name].pop())
    return picked


def _load_vidore_corpus(vidore_dir: Path, corpus_map: Path | None) -> dict[int, tuple[str, int]]:
    if corpus_map:
        return {r["c"]: (r["d"], r["p"]) for r in json.loads(corpus_map.read_text(encoding="utf-8"))}
    import pyarrow.parquet as pq

    out = {}
    for f in sorted((vidore_dir / "corpus").glob("*.parquet")):
        for r in pq.read_table(f, columns=["corpus_id", "doc_id", "page_number_in_doc"]).to_pylist():
            out[r["corpus_id"]] = (r["doc_id"], r["page_number_in_doc"])
    return out


def prepare_vidore(
    vidore_dir: Path, out_dir: Path, n: int, doc_id: str, corpus_map: Path | None
) -> list[dict]:
    import pyarrow.parquet as pq

    corpus = _load_vidore_corpus(vidore_dir, corpus_map)
    queries = pq.read_table(next((vidore_dir / "queries").glob("*.parquet"))).to_pylist()
    qrels = pq.read_table(
        next((vidore_dir / "qrels").glob("*.parquet")), columns=["query_id", "corpus_id", "score"]
    )
    gold: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for r in qrels.to_pylist():
        if r["score"] >= 2 and r["corpus_id"] in corpus:
            gold[r["query_id"]].append(corpus[r["corpus_id"]])

    candidates = []
    for q in queries:
        pages = gold.get(q["query_id"])
        if q.get("language") != "english" or not pages or not q.get("answer"):
            continue
        if {d for d, _ in pages} != {doc_id}:
            continue
        candidates.append(
            {"q": q, "pages": sorted({p + 1 for _, p in pages})}
        )  # page_number_in_doc 从 0 开始

    src = vidore_dir / "pdfs" / f"{doc_id}.pdf"
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)
    (out_dir / "docs" / src.name).write_bytes(src.read_bytes())
    picked = _stratified(candidates, lambda c: (c["q"].get("query_types") or ["other"])[0], n)
    return [
        {
            "id": f"vidore-{c['q']['query_id']}",
            "dataset": "vidore_v3_finance_en",
            "lang": "en",
            "category": (c["q"].get("query_types") or ["other"])[0],
            "question": c["q"]["query"],
            "answer": c["q"]["answer"],
            "file": src.name,
            "gold_pages": c["pages"],
            "source_pages": c["pages"],
        }
        for c in picked
    ]


def _best_offset(pdf, page: int, text: str) -> int:
    """FinRAGBench 的页码来自截图文件名，与 PDF 页码可能差 1，用答案中的数字核对。"""
    nums = {n for n in _NUM.findall(text) if len(n) >= 2}
    scores = {}
    for off in (0, -1, 1):
        p = page + off
        if 1 <= p <= pdf.page_count:
            page_text = pdf[p - 1].get_text()
            scores[off] = sum(n in page_text for n in nums)
    return max(scores, key=lambda o: (scores[o], o == 0)) if scores else 0


def prepare_finrag(finrag_dir: Path, out_dir: Path, window: int, seed: int = 42) -> list[dict]:
    queries = json.loads((finrag_dir / "queries" / "queries_ch.json").read_text(encoding="utf-8"))
    qrels: dict[str, list[str]] = defaultdict(list)
    for line in (finrag_dir / "qrels" / "qrels_ch.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 2:
            qrels[parts[0]].append(parts[1])

    by_doc: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        docs, pages = set(), []
        for cid in qrels.get(q["query-id"], []):
            if m := re.match(r"(.+)_(\d+)\.png$", cid):
                docs.add(m.group(1))
                pages.append(int(m.group(2)))
        if len(docs) == 1 and q.get("answer_type") == "short" and q.get("category") in FINRAG_QUOTA:
            by_doc[docs.pop()].append({"q": q, "pages": sorted(set(pages))})

    rnd = random.Random(seed)
    filled: Counter = Counter()
    items = []
    for name in FINRAG_DOCS:
        cands = by_doc.get(name, [])
        rnd.shuffle(cands)
        # 选当前最缺的类别；同类别里优先单页题
        cands.sort(
            key=lambda c: (filled[c["q"]["category"]] - FINRAG_QUOTA[c["q"]["category"]], len(c["pages"]))
        )
        if not cands:
            continue
        c = cands[0]
        filled[c["q"]["category"]] += 1

        src = finrag_dir / "pdfs_for_QA_ch_first50" / f"{name}.pdf"
        pdf = pymupdf.open(src)
        off = _best_offset(pdf, c["pages"][0], f"{c['q']['query']} {c['q']['answer']}")
        gold = [p + off for p in c["pages"]]
        lo, hi = max(1, min(gold) - window), min(pdf.page_count, max(gold) + window)
        excerpt = pymupdf.open()
        excerpt.insert_pdf(pdf, from_page=lo - 1, to_page=hi - 1)
        excerpt.save(out_dir / "docs" / src.name, garbage=3, deflate=True)
        items.append(
            {
                "id": f"finrag-{c['q']['query-id']}",
                "dataset": "finragbench_v_ch",
                "lang": "zh",
                "category": c["q"]["category"],
                "question": c["q"]["query"],
                "answer": str(c["q"]["answer"]),
                "file": src.name,
                "gold_pages": [p - lo + 1 for p in gold],
                "source_pages": gold,
                "excerpt": [lo, hi],
            }
        )
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vidore-dir", type=Path, required=True)
    ap.add_argument("--finrag-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/eval/finrag20"))
    ap.add_argument("--vidore-doc", default="bank_of_america_2024")
    ap.add_argument("--vidore-corpus-map", type=Path)
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--window", type=int, default=12)
    args = ap.parse_args()

    (args.out / "docs").mkdir(parents=True, exist_ok=True)
    items = prepare_vidore(args.vidore_dir, args.out, args.n, args.vidore_doc, args.vidore_corpus_map)
    items += prepare_finrag(args.finrag_dir, args.out, args.window)
    (args.out / "questions.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pages = sum(pymupdf.open(p).page_count for p in (args.out / "docs").glob("*.pdf"))
    print(
        f"已写入 {args.out}：{len(items)} 题，{len(list((args.out / 'docs').glob('*.pdf')))} 份文档，共 {pages} 页"
    )
    for it in items:
        print(f"  [{it['lang']}] {it['category'][:28]:28s} 页 {it['gold_pages']}  {it['question'][:50]}")


if __name__ == "__main__":
    main()
