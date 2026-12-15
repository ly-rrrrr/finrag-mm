"""从原始数据集抽取评测题，生成可直接入库的评测语料。

两套题：
- finrag20（开发集）：下面固定的 10 份中文报告 + 美国银行 10-K，调参、看错题都用它；
- finrag50（留出集）：``--exclude`` 传入开发集，只从开发集**没用过**的中文报告里抽题，英文题按
  ``--vidore-plan`` 从多份 10-K 里抽（可以加一家开发时没见过的银行），只在最后报告效果时跑一次。

- ViDoRe V3 金融（英文）：美国银行 2024 年 10-K 全本（305 页），抽 10 道单文档题，按题型分层。
- FinRAGBench-V（中文）：10 份不同的报告各抽 1 题，按类别配额（表格计算 / 表格比较 / 图表抽取 / 图表计算）；
  为控制入库规模，每份只截取答案页前后各 ``--window`` 页，题目的标准页码随之换算。

用法（在有原始数据的机器上运行一次）：
    python -m evaluation.prepare --vidore-dir <vidore_v3_finance_en> --finrag-dir <finragbench_v> --out data/eval/finrag20
    python -m evaluation.prepare --vidore-dir ... --finrag-dir ... --out data/eval/finrag50 \\
        --exclude data/eval/finrag20/questions.json --finrag-n 25 --per-doc 2 --window 10 \\
        --vidore-plan bank_of_america_2024:13,morgan_stanley_2024:12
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
    vidore_dir: Path,
    out_dir: Path,
    plan: dict[str, int],
    corpus_map: Path | None,
    exclude_ids: set[str] | None = None,
) -> list[dict]:
    """plan: {doc_id: 题数}。只取标准页全部落在同一份文档里的英文题，按题型分层抽样。"""
    import pyarrow.parquet as pq

    exclude_ids = exclude_ids or set()
    corpus = _load_vidore_corpus(vidore_dir, corpus_map)
    queries = pq.read_table(next((vidore_dir / "queries").glob("*.parquet"))).to_pylist()
    qrels = pq.read_table(
        next((vidore_dir / "qrels").glob("*.parquet")), columns=["query_id", "corpus_id", "score"]
    )
    gold: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for r in qrels.to_pylist():
        if r["score"] >= 2 and r["corpus_id"] in corpus:
            gold[r["query_id"]].append(corpus[r["corpus_id"]])

    items = []
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)
    for doc_id, n in plan.items():
        candidates = []
        for q in queries:
            pages = gold.get(q["query_id"])
            if q.get("language") != "english" or not pages or not q.get("answer"):
                continue
            if {d for d, _ in pages} != {doc_id} or f"vidore-{q['query_id']}" in exclude_ids:
                continue
            if _names_other_bank(q["query"], doc_id):  # 数据集标注错误：问 A 银行，标准页却在 B 银行的年报里
                continue
            candidates.append({"q": q, "pages": sorted({p + 1 for _, p in pages})})  # 页码从 0 开始

        src = vidore_dir / "pdfs" / f"{doc_id}.pdf"
        (out_dir / "docs" / src.name).write_bytes(src.read_bytes())
        picked = _stratified(candidates, lambda c: _qtype(c["q"]), n)
        items += [
            {
                "id": f"vidore-{c['q']['query_id']}",
                "dataset": "vidore_v3_finance_en",
                "lang": "en",
                "category": _qtype(c["q"]),
                "question": c["q"]["query"],
                "answer": c["q"]["answer"],
                "file": src.name,
                "gold_pages": c["pages"],
                "source_pages": c["pages"],
            }
            for c in picked
        ]
    return items


_BANKS = {
    "bank_of_america": ("bank of america",),
    "jpmorgan": ("jpmorgan", "jp morgan"),
    "wells_fargo": ("wells fargo",),
    "citi": ("citigroup", "citi"),
    "goldman": ("goldman",),
    "morgan_stanley": ("morgan stanley",),
}


def _names_other_bank(question: str, doc_id: str) -> bool:
    text = question.lower().replace("jpmorgan chase", "jpmorgan")
    for key, names in _BANKS.items():
        if doc_id.startswith(key):
            continue
        if key == "citi" and re.search(r"\bciti(group)?\b", text):
            return True
        if key != "citi" and any(n in text for n in names):
            return True
    return False


def _qtype(q: dict) -> str:
    types = q.get("query_types") or ["other"]
    if isinstance(types, str):  # 有的版本存成了字符串 "['boolean', 'numerical']"
        types = re.findall(r"[a-z_-]+", types) or ["other"]
    return types[0]


def _finrag_candidates(finrag_dir: Path) -> dict[str, list[dict]]:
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
    return by_doc


def _excerpt(src: Path, gold: list[int], window: int, out: Path) -> int:
    """只截取标准页前后各 window 页，返回起始页（1 起）。截图文件名里的页码就是 PDF 的 1 起页码。"""
    pdf = pymupdf.open(src)
    lo, hi = max(1, min(gold) - window), min(pdf.page_count, max(gold) + window)
    excerpt = pymupdf.open()
    excerpt.insert_pdf(pdf, from_page=lo - 1, to_page=hi - 1)
    excerpt.save(out, garbage=3, deflate=True)
    return lo


def _finrag_item(c: dict, name: str, lo: int, hi: int) -> dict:
    return {
        "id": f"finrag-{c['q']['query-id']}",
        "dataset": "finragbench_v_ch",
        "lang": "zh",
        "category": c["q"]["category"],
        "question": c["q"]["query"],
        "answer": str(c["q"]["answer"]),
        "file": f"{name}.pdf",
        "gold_pages": [p - lo + 1 for p in c["pages"]],
        "source_pages": c["pages"],
        "excerpt": [lo, hi],
    }


def prepare_finrag(finrag_dir: Path, out_dir: Path, window: int, seed: int = 42) -> list[dict]:
    """开发集：固定的 10 份报告各抽 1 题，按类别配额。"""
    by_doc = _finrag_candidates(finrag_dir)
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
        lo = _excerpt(src, c["pages"], window, out_dir / "docs" / src.name)
        hi = lo + pymupdf.open(out_dir / "docs" / src.name).page_count - 1
        items.append(_finrag_item(c, name, lo, hi))
    return items


def prepare_finrag_holdout(
    finrag_dir: Path,
    out_dir: Path,
    n: int,
    exclude_docs: set[str],
    per_doc: int = 2,
    window: int = 10,
    max_span: int = 20,
    seed: int = 42,
) -> list[dict]:
    """留出集：只用开发集没用过、且本机有 PDF 的报告；类别按开发集比例放大，尽量每份报告都有题。

    同一份报告最多 per_doc 题，且这几题的标准页相距不超过 max_span 页，截取的片段才不会太长。
    """
    pdf_dir = finrag_dir / "pdfs_for_QA_ch_first50"
    available = {p.stem for p in pdf_dir.glob("*.pdf")} - exclude_docs
    by_doc = {d: c for d, c in _finrag_candidates(finrag_dir).items() if d in available}
    total = sum(FINRAG_QUOTA.values())
    quota = {k: round(v * n / total) for k, v in FINRAG_QUOTA.items()}
    quota[max(quota, key=quota.get)] += n - sum(quota.values())

    rnd = random.Random(seed)
    for cands in by_doc.values():
        rnd.shuffle(cands)
        cands.sort(key=lambda c: len(c["pages"]))  # 优先单页题
    picked: dict[str, list[dict]] = defaultdict(list)
    filled: Counter = Counter()

    def fits(doc: str, c: dict) -> bool:
        pages = [p for x in picked[doc] for p in x["pages"]] + c["pages"]
        return len(picked[doc]) < per_doc and c not in picked[doc] and max(pages) - min(pages) <= max_span

    progress = True
    while sum(filled.values()) < n and progress:
        progress = False
        # 每轮先补最缺的类别，从题最少的报告里挑
        for cat in sorted(quota, key=lambda k: filled[k] - quota[k]):
            if filled[cat] >= quota[cat] or sum(filled.values()) >= n:
                continue
            for doc in sorted(by_doc, key=lambda d: (len(picked[d]), d)):
                c = next((c for c in by_doc[doc] if c["q"]["category"] == cat and fits(doc, c)), None)
                if c:
                    picked[doc].append(c)
                    filled[cat] += 1
                    progress = True
                    break
    if sum(filled.values()) < n:  # 某类题不够：其余类别补齐总数
        for doc in sorted(by_doc, key=lambda d: (len(picked[d]), d)):
            for c in by_doc[doc]:
                if sum(filled.values()) < n and fits(doc, c):
                    picked[doc].append(c)
                    filled[c["q"]["category"]] += 1

    items = []
    for doc, cs in sorted(picked.items()):
        if not cs:
            continue
        gold = [p for c in cs for p in c["pages"]]
        out = out_dir / "docs" / f"{doc}.pdf"
        lo = _excerpt(pdf_dir / f"{doc}.pdf", gold, window, out)
        hi = lo + pymupdf.open(out).page_count - 1
        items += [_finrag_item(c, doc, lo, hi) for c in cs]
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vidore-dir", type=Path, required=True)
    ap.add_argument("--finrag-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/eval/finrag20"))
    ap.add_argument("--vidore-doc", default="bank_of_america_2024")
    ap.add_argument("--vidore-corpus-map", type=Path)
    ap.add_argument("-n", type=int, default=10, help="开发集：英文题数")
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument(
        "--exclude", type=Path, help="留出集：开发集的 questions.json，其中的题和中文报告都不再使用"
    )
    ap.add_argument("--finrag-n", type=int, default=25, help="留出集：中文题数")
    ap.add_argument("--per-doc", type=int, default=2, help="留出集：每份中文报告最多几题")
    ap.add_argument(
        "--vidore-plan", help="留出集：英文题来源，如 bank_of_america_2024:13,morgan_stanley_2024:12"
    )
    args = ap.parse_args()

    (args.out / "docs").mkdir(parents=True, exist_ok=True)
    if args.exclude:
        dev = json.loads(args.exclude.read_text(encoding="utf-8"))
        exclude_ids = {it["id"] for it in dev}
        exclude_docs = {Path(it["file"]).stem for it in dev if it["lang"] == "zh"}
        plan = dict(
            (d, int(k))
            for d, k in (x.split(":") for x in (args.vidore_plan or f"{args.vidore_doc}:25").split(","))
        )
        items = prepare_vidore(args.vidore_dir, args.out, plan, args.vidore_corpus_map, exclude_ids)
        items += prepare_finrag_holdout(
            args.finrag_dir, args.out, args.finrag_n, exclude_docs, args.per_doc, args.window
        )
        assert not exclude_ids & {it["id"] for it in items}, "留出集与开发集有重复题"
    else:
        items = prepare_vidore(args.vidore_dir, args.out, {args.vidore_doc: args.n}, args.vidore_corpus_map)
        items += prepare_finrag(args.finrag_dir, args.out, args.window)
    (args.out / "questions.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pages = sum(pymupdf.open(p).page_count for p in (args.out / "docs").glob("*.pdf"))
    print(
        f"已写入 {args.out}：{len(items)} 题，{len(list((args.out / 'docs').glob('*.pdf')))} 份文档，共 {pages} 页"
    )
    print("类别：" + "，".join(f"{k} {v}" for k, v in Counter(it["category"] for it in items).items()))
    for it in items:
        print(f"  [{it['lang']}] {it['category'][:28]:28s} 页 {it['gold_pages']}  {it['question'][:50]}")


if __name__ == "__main__":
    main()
