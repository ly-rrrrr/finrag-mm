"""评测（默认 finrag20 开发集，--data 指定其他评测集）：通过真实 API 入库与问答，计算检索命中率并用大模型裁判打分。

在后端容器里运行（容器已挂载 ./data/eval 到 /data/eval）：

    # 1. 入库（每种入库配置一个知识库，只需做一次）
    docker compose exec backend python -m evaluation.run ingest --kb eval-auto --parser auto
    # 2. 评测（检索配置可切换，不用重新入库）
    docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-hybrid-rerank
    docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-dense --mode dense --no-rerank
    docker compose exec backend python -m evaluation.run run --kb eval-auto --tag auto-agentic --agentic
    # 3. 汇总所有结果（裁判规则升级后先用 rejudge 给旧结果重新打分）
    docker compose exec backend python -m evaluation.run rejudge
    docker compose exec backend python -m evaluation.run compare

指标：
- Hit@k：前 k 条检索结果中有标准页（文件名 + 页码都对）的题目比例（页码必须完全一致）
  （FinRAGBench 的页码来自截图编号，与 PDF 页码可能差 1 页）
- MRR：第一条命中结果排名的倒数的平均
- 补检率：精排分偏低、触发自适应补检（改写 / 拆分问题再检索）的题目比例
- 答案准确率：裁判模型判 2 分（完全正确）的比例；平均分为 0–2 分。裁判每题投票 3 次取中位数
"""

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

from app.core.config import get_settings

DATA = Path("/data/eval/finrag20")
RESULTS = Path("/data/eval/results")
API = "http://localhost:8000/api"

# 判分标准参照 OpenAI SimpleQA（correct / incorrect / not attempted 三分类、数值按有效数字判）
# 和 Meta CRAG（"答错"比"不答"罚得更重：truthfulness = 准确率 − 幻觉率），
# 列举 / 开放题加一个 partial（参照 RAGAS factual correctness 的要点召回）。
JUDGE_PROMPT = """你是 RAG 问答评测员。把【模型回答】判为四类之一：
- correct：给出了参考答案中回答问题所需的全部要点，且与参考答案没有任何矛盾。
- partial：给出了部分要点（如列举题只答出一部分），其余缺失，但没有与参考答案矛盾的内容。
- incorrect：有任何一处与参考答案矛盾（选错对象 / 年份 / 数值、是否相反），即使措辞含糊或同时附带了正确信息。
- missing：没有给出参考答案的要点，例如"资料中没有找到 / 无法计算 / 需要更多信息"，且没有矛盾内容。

判定规则：
1. 只看语义，不看措辞、顺序和语言（中英文等价）。
2. 数值以参考答案的最后一位有效数字为准，四舍五入后一致即可，等价的单位换算也算一致；"约 / 超过"之类不能确认也不矛盾的模糊数值按未给出处理。
3. 参考答案里的计算过程、分项数字和括号中的补充说明不是要点，除非问题明确问到；写明"答出其一即可"的满足其一即可。
4. 回答里额外的正确信息不扣分；但额外内容里出现与参考答案矛盾的结论，判 incorrect。
5. 回答先说"资料中没有"、随后又给出了答案的，按给出的答案判。
6. 不要被回答的语气、篇幅、引用格式或"已说明局限"影响。

{points_rule}只输出 JSON：
{{"points": [{{"point": "要点", "covered": true}}], "grade": "correct", "reason": "一句话理由"}}

【问题】{question}
【参考答案】{reference}{key_points}
【模型回答】{answer}"""
POINTS_FREE = "先在 points 里列出参考答案的要点（1–6 条，列举题每一项一条）并标注是否覆盖，再给出 grade。"
POINTS_FIXED = (
    "points 必须逐条对应下面的【验收要点】（人工核对过，不要增删改写），标注是否覆盖，再给出 grade。"
)

# 忠实度（RAGAS Faithfulness）：回答拆成原子陈述，逐条判断能否从送给生成模型的资料推出。
# 和"答案正确性"分开看：答错但忠实 = 资料给错 / 读错；答错且不忠实 = 模型编造（幻觉）
FAITH_PROMPT = """把【回答】拆成独立的事实陈述（每条一个数值、对象或结论；"根据资料""请确认"之类的套话、对问题的复述不算），
逐条判断它能否从【参考资料】直接得出或经简单计算得出。资料里没有、或与资料矛盾的，supported 为 false。
回答只说"资料中没有找到"、没有任何事实陈述时，statements 为空数组。
只输出 JSON：{{"statements": [{{"text": "陈述", "supported": true}}]}}

【参考资料】
{contexts}

【回答】
{answer}"""
FAITH_CONTEXT_CHARS = 16000


def faithfulness(answer: str, contexts: str) -> dict:
    from app.services import llm

    resp = llm.sync_client().chat.completions.create(
        model=get_settings().judge_model,
        messages=[{"role": "user", "content": FAITH_PROMPT.format(contexts=contexts, answer=answer)}],
        temperature=0,
        max_tokens=1500,
    )
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        items = (
            [x for x in json.loads(m.group(0)).get("statements") or [] if isinstance(x, dict)] if m else []
        )
    except (ValueError, TypeError):
        return {"score": None, "error": f"无法解析：{text[:100]}"}
    if not items:
        return {"score": None, "statements": 0}  # 没有事实陈述（如"没找到"），不计入平均
    bad = [str(x.get("text", ""))[:120] for x in items if x.get("supported") is not True]
    return {"score": round(1 - len(bad) / len(items), 3), "statements": len(items), "unsupported": bad}


def format_contexts(citations: list[dict]) -> str:
    """按送给生成模型时的样子拼参考资料（父块上下文，含回看原图的补充），截断到裁判能吃下的长度。"""
    parts = [
        f"[{c.get('index', i)}] {c.get('filename', '')} 第{c.get('page_start')}页\n"
        + (f"（说明：{c['summary']}）\n" if c.get("summary") else "")
        + (c.get("context") or c.get("content", ""))
        for i, c in enumerate(citations, 1)
    ]
    return "\n\n".join(parts)[:FAITH_CONTEXT_CHARS]


# 验收要点：每题一次性生成、人工核对后固定下来，裁判只逐条打勾。
# 依据 RubricBench（2026）：人工核对过的逐题评分点比裁判临场自拟的要点与人工判断一致率高 20+ 个百分点
KEYPOINT_PROMPT = """为下面这道 RAG 评测题写"验收要点"：判断一个回答是否正确时必须逐条核对的点。
要求：
- 1–6 条，每条是一个可以用"有 / 没有"判断的原子事实（一个数值、一个对象、一个结论）；
- 数值题只写最终结果（带单位），不写计算过程和分项；列举题每一项一条；
- 参考答案写明"答出其一即可"的，合并成一条并写明"其一即可"；
- 只写参考答案里有的内容，不要补充。
只输出 JSON：{{"key_points": ["……", "……"]}}

【问题】{question}
【参考答案】{reference}"""

GRADE_SCORE = {"correct": 2, "partial": 1, "missing": 0, "incorrect": 0}
GRADE_LABEL = {"correct": "正确", "partial": "部分正确", "incorrect": "答错", "missing": "未作答"}
CRAG_SCORE = {"correct": 1.0, "partial": 0.5, "missing": 0.0, "incorrect": -1.0}


def normalize_grade(grade: str, points: list[dict]) -> str:
    """裁判偶尔给出和要点自相矛盾的标签：标了 correct 却有要点没覆盖，按 partial / missing 处理。"""
    grade = grade if grade in GRADE_SCORE else "missing"
    if grade == "correct" and points:
        covered = sum(1 for p in points if p.get("covered") is True)
        if covered < len(points):
            grade = "partial" if covered else "missing"
    return grade


def client() -> httpx.Client:
    s = get_settings()
    c = httpx.Client(base_url=API, timeout=300, trust_env=False)
    token = c.post("/auth/login", data={"username": s.admin_username, "password": s.admin_password})
    token.raise_for_status()
    c.headers["Authorization"] = f"Bearer {token.json()['access_token']}"
    return c


def find_kb(c: httpx.Client, name: str) -> dict | None:
    return next((kb for kb in c.get("/knowledge-bases").json() if kb["name"] == name), None)


def load_questions(data: Path) -> list[dict]:
    return json.loads((data / "questions.json").read_text(encoding="utf-8"))


# —— 入库 ——


def cmd_ingest(args) -> None:
    c = client()
    kb = find_kb(c, args.kb)
    config = {"pdf_parser": args.parser, "vlm_enabled": not args.no_vlm}
    if kb is None:
        kb = c.post(
            "/knowledge-bases", json={"name": args.kb, "description": "评测知识库", "config": config}
        ).json()
        print(f"新建知识库 {args.kb}（id={kb['id']}，配置 {config}）")
    existing = {d["filename"]: d for d in c.get(f"/knowledge-bases/{kb['id']}/documents").json()}
    for pdf in sorted((args.data / "docs").glob("*.pdf")):
        if pdf.name in existing:
            d = existing[pdf.name]
            if args.reingest or (d["latest_job"] and d["latest_job"]["status"] in ("failed", "cancelled")):
                # 上次失败的自动重新入库；--reingest 时全部按新版本增量更新（未变的切片复用向量）
                c.post(f"/documents/{d['id']}/reingest").raise_for_status()
                print(f"重新入库 {pdf.name}")
            continue
        with pdf.open("rb") as fh:
            resp = c.post(
                f"/knowledge-bases/{kb['id']}/documents", files={"file": (pdf.name, fh, "application/pdf")}
            )
        resp.raise_for_status()
        print(f"已上传 {pdf.name}")

    t0 = time.time()
    while True:
        docs = c.get(f"/knowledge-bases/{kb['id']}/documents").json()
        active = [d for d in docs if d["latest_job"] and d["latest_job"]["status"] in ("queued", "running")]
        done = len(docs) - len(active)
        print(f"\r入库进度 {done}/{len(docs)}，已等待 {time.time() - t0:.0f}s", end="", flush=True)
        if not active:
            break
        time.sleep(5)
    print()

    label = f"{args.kb}（增量更新）" if args.reingest else args.kb
    summary = {"kb": label, "config": config, "documents": []}
    for d in docs:
        job = d["latest_job"] or {}
        stats = job.get("stats", {})
        summary["documents"].append(
            {"file": d["filename"], "status": d["status"], "chunks": d["chunk_count"], **stats}
        )
        flag = "" if d["status"] == "completed" else f"  ← {job.get('message')}"
        print(f"  {d['status']:10s} {d['filename'][:40]:40s} 子块 {d['chunk_count']}{flag}")
    totals = _ingest_totals(summary["documents"])
    summary["totals"] = totals
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"ingest_{args.kb}{'-update' if args.reingest else ''}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("合计：" + "，".join(f"{k} {v}" for k, v in totals.items()))


def _ingest_totals(docs: list[dict]) -> dict:
    def total(key: str) -> float:
        return round(sum(d.get(key) or 0 for d in docs if isinstance(d.get(key), int | float)), 1)

    return {
        "pages": total("pages"),
        "pages_docling": total("pages_docling"),
        "vlm_calls": total("vlm_calls"),
        "vector_charts": total("vector_charts"),
        "child_chunks": total("child_chunks"),
        "chunks_reused": total("chunks_reused"),
        "chunks_embedded": total("chunks_embedded"),
        "context_calls": total("context_calls"),
        "mineru_failed": sum(1 for d in docs if d.get("mineru_error")),
        "parse_sec": total("parse_sec"),
        "caption_sec": total("caption_sec"),
        "embed_sec": total("embed_sec"),
        "total_sec": round(
            sum(
                total(k)
                for k in (
                    "validate_sec",
                    "parse_sec",
                    "caption_sec",
                    "chunk_sec",
                    "context_sec",
                    "embed_sec",
                    "index_sec",
                )
            ),
            1,
        ),
    }


# —— 评测 ——


def first_hit_rank(hits: list[dict], item: dict, tolerance: int = 0) -> int | None:
    for rank, h in enumerate(hits, start=1):
        if h["filename"] != item["file"] or h["page_start"] is None:
            continue
        lo, hi = h["page_start"] - tolerance, (h["page_end"] or h["page_start"]) + tolerance
        if any(lo <= g <= hi for g in item["gold_pages"]):
            return rank
    return None


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            events.append((fields["event"], json.loads(fields.get("data", "{}"))))
    return events


JUDGE_VOTES = 3


def _judge_once(prompt: str, temperature: float) -> dict:
    from app.services import llm

    resp = llm.sync_client().chat.completions.create(
        model=get_settings().judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=800,
    )
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        points = [p for p in data.get("points") or [] if isinstance(p, dict)]
        grade = normalize_grade(str(data.get("grade", "")).strip().lower(), points)
        missing = [str(p.get("point", ""))[:40] for p in points if p.get("covered") is not True]
        reason = str(data.get("reason", ""))[:200]
        if missing:
            reason += f"（未覆盖：{'；'.join(missing)}）"
        return {"score": GRADE_SCORE[grade], "grade": grade, "reason": reason[:300]}
    except (ValueError, TypeError):
        return {"score": 0, "grade": "missing", "reason": f"裁判输出无法解析：{text[:100]}"}


def judge(
    question: str, reference: str, answer: str, votes: int = JUDGE_VOTES, key_points: list[str] | None = None
) -> dict:
    """裁判投票取中位数。单次打分在 20 题上会有 1–2 题的波动（同样"资料中没有找到"的回答一次 0 分一次 2 分），
    对 20 题来说就是 ±10% 的准确率，足以淹没真实改进；投 3 票取中位数把这部分噪声压下去。"""
    prompt = JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        answer=answer,
        points_rule=POINTS_FIXED if key_points else POINTS_FREE,
        key_points=("\n【验收要点】\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(key_points, 1)))
        if key_points
        else "",
    )
    results = [_judge_once(prompt, 0 if i == 0 else 0.7) for i in range(votes)]
    scores = sorted(r["score"] for r in results)
    median = scores[len(scores) // 2]
    chosen = next(r for r in results if r["score"] == median)
    out = {"score": median, "reason": chosen["reason"], "votes": [r["score"] for r in results]}
    if "grade" in chosen:
        out["grade"] = chosen["grade"]
    return out


def cmd_run(args) -> None:
    c = client()
    kb = find_kb(c, args.kb)
    if kb is None:
        raise SystemExit(f"知识库 {args.kb} 不存在，请先运行 ingest")
    items = load_questions(args.data)
    if args.limit:
        items = items[: args.limit]
    options = {
        "mode": args.mode,
        "rerank": not args.no_rerank,
        "top_n": args.top_n,
        "candidates": args.candidates,
        "rerank_model": args.rerank_model,
        "dedupe": False if args.no_dedupe else None,
        "context_notes": True if args.context_notes else None,
        "agentic": args.agentic,
    }
    rows = []
    for i, item in enumerate(items, start=1):
        search = c.post(
            f"/knowledge-bases/{kb['id']}/search", json={"query": item["question"], **options}
        ).json()
        hits = search["hits"]
        row = {
            "id": item["id"],
            "lang": item["lang"],
            "category": item["category"],
            "question": item["question"],
            "reference": item["answer"],
            "gold": {"file": item["file"], "pages": item["gold_pages"]},
            "rank": first_hit_rank(hits, item),
            "rank_tol1": first_hit_rank(hits, item, tolerance=1),
            "retrieved": [
                {"file": h["filename"], "pages": [h["page_start"], h["page_end"]], "score": h["score"]}
                for h in hits
            ],
            "search_stats": search["stats"],
        }
        row["recall_rank"] = _stored_rank({"retrieved": search["stats"].pop("recall", None) or []}, item)
        if not args.no_answer:
            conv = c.post(
                f"/knowledge-bases/{kb['id']}/conversations", json={"title": f"[评测] {item['id']}"}
            ).json()
            resp = c.post(
                f"/conversations/{conv['id']}/messages",
                json={"content": item["question"], "retrieval": options},
            )
            events = parse_sse(resp.text)
            answer = "".join(d["text"] for e, d in events if e == "delta")
            done = next((d for e, d in events if e == "done"), {})
            citations = next((d["citations"] for e, d in events if e == "citations"), [])
            contexts = format_contexts(citations)
            row.update(
                answer=answer,
                answer_stats={k: v for k, v in done.get("stats", {}).items() if k != "recall"},
                citation_hit=first_hit_rank(citations, item, tolerance=1) is not None,
                judge=judge(item["question"], item["answer"], answer, key_points=item.get("key_points")),
                contexts=contexts,
                faithfulness=faithfulness(answer, contexts) if answer.strip() else {"score": None},
            )
            c.delete(f"/conversations/{conv['id']}")
        rows.append(row)
        score = row.get("judge", {}).get("score", "-")
        print(f"[{i:2d}/{len(items)}] {item['id'][:28]:28s} 命中排名 {row['rank'] or '-':>2}  得分 {score}")

    result = {
        "tag": args.tag,
        "kb": args.kb,
        "kb_config": kb.get("config", {}),
        "options": options,
        "time": datetime.now().isoformat(timespec="seconds"),
        "judge_version": JUDGE_VERSION,
        "summary": summarize(rows),
        "by_lang": {lang: summarize([r for r in rows if r["lang"] == lang]) for lang in ("en", "zh")},
        "rows": rows,
    }
    ingest = RESULTS / f"ingest_{args.kb}.json"
    if ingest.exists():
        result["ingest"] = json.loads(ingest.read_text(encoding="utf-8"))["totals"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M}_{args.tag}"
    (RESULTS / f"{stem}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / f"{stem}.md").write_text(render_report(result), encoding="utf-8")
    print(f"\n报告：{RESULTS / (stem + '.md')}")
    print(render_summary_table([result]))


def _avg_faith(rows: list[dict]) -> float | None:
    vals = [
        r["faithfulness"]["score"] for r in rows if (r.get("faithfulness") or {}).get("score") is not None
    ]
    return round(statistics.mean(vals), 3) if vals else None


def _grade_rates(judged: list[dict]) -> dict:
    """CRAG 风格：幻觉率（答错）、未答率，truthfulness = 1 / 0.5 / 0 / −1 的平均。旧结果没有 grade 时不统计。"""
    grades = [r["judge"].get("grade") for r in judged]
    if not all(grades):
        return {}
    n = len(grades)
    return {
        "hallucination": round(grades.count("incorrect") / n, 3),
        "missing": round(grades.count("missing") / n, 3),
        "truthfulness": round(sum(CRAG_SCORE[g] for g in grades) / n, 2),
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    n = len(rows)

    def hit(k: int, key: str = "rank") -> float:
        return round(sum(1 for r in rows if r[key] and r[key] <= k) / n, 3)

    def avg(values: list) -> float | None:
        values = [v for v in values if isinstance(v, int | float)]
        return round(statistics.mean(values)) if values else None

    out = {
        "n": n,
        "hit@1": hit(1),
        "hit@3": hit(3),
        "hit@8": hit(8),
        "hit@8±1": hit(8, "rank_tol1"),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        "recall@cand": (
            round(sum(1 for r in rows if r.get("recall_rank")) / n, 3)
            if any("recall_rank" in r for r in rows)
            else None
        ),
        "retrieve_ms": avg([r["search_stats"].get("retrieve_ms") for r in rows]),
        "rerank_ms": avg([r["search_stats"].get("rerank_ms") for r in rows]),
        "refine_rate": round(sum(len(r["search_stats"].get("rounds") or []) > 1 for r in rows) / n, 3),
    }
    judged = [r for r in rows if "judge" in r]
    if judged:
        out.update(
            accuracy=round(sum(r["judge"]["score"] == 2 for r in judged) / len(judged), 3),
            avg_score=round(statistics.mean(r["judge"]["score"] for r in judged), 2),
            citation_hit=round(sum(r["citation_hit"] for r in judged) / len(judged), 3),
            **_grade_rates(judged),
            faithfulness=_avg_faith(judged),
            first_token_ms=avg([r["answer_stats"].get("first_token_ms") for r in judged]),
            total_ms=avg([r["answer_stats"].get("total_ms") for r in judged]),
            completion_tokens=avg([r["answer_stats"].get("completion_tokens") for r in judged]),
        )
    return out


COLUMNS = [
    ("hit@1", "Hit@1"),
    ("hit@3", "Hit@3"),
    ("hit@8", "Hit@8"),
    ("mrr", "MRR"),
    ("recall@cand", "精排前召回"),
    ("refine_rate", "补检率"),
    ("accuracy", "答案准确率"),
    ("avg_score", "平均分(0-2)"),
    ("faithfulness", "忠实度"),
    ("hallucination", "答错率"),
    ("missing", "未答率"),
    ("truthfulness", "CRAG得分"),
    ("citation_hit", "引用命中"),
    ("retrieve_ms", "检索ms"),
    ("rerank_ms", "重排ms"),
    ("first_token_ms", "首字ms"),
    ("total_ms", "总耗时ms"),
]


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and 0 <= v <= 1:
        return f"{v:.0%}"
    return str(v)


def render_summary_table(results: list[dict]) -> str:
    head = "| 配置 | " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 1)
    lines = [head, sep]
    for r in results:
        s = r["summary"]
        cells = []
        for key, _ in COLUMNS:
            v = s.get(key)
            cells.append(f"{v:.2f}" if key in ("mrr", "avg_score") and v is not None else _fmt(v))
        lines.append(f"| {r['tag']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(result: dict) -> str:
    lines = [
        f"# 评测报告：{result['tag']}",
        "",
        f"- 时间：{result['time']}",
        f"- 知识库：{result['kb']}（入库配置 {result['kb_config']}）",
        f"- 检索配置：{result['options']}",
    ]
    if ing := result.get("ingest"):
        lines.append(
            f"- 入库：{ing['pages']:.0f} 页（Docling {ing['pages_docling']:.0f} 页），VLM 调用 {ing['vlm_calls']:.0f} 次，"
            f"子块 {ing['child_chunks']:.0f}，累计耗时 {ing['total_sec']}s"
        )
    lines += ["", "## 总体", "", render_summary_table([result]), "", "## 分语言", ""]
    lines.append(
        render_summary_table(
            [{"tag": f"{lang}（{s.get('n', 0)} 题）", "summary": s} for lang, s in result["by_lang"].items()]
        )
    )
    lines += ["", "## 逐题", "", "| 题目 | 类别 | 命中排名 | 得分 | 裁判理由 |", "|---|---|---|---|---|"]
    for r in result["rows"]:
        j = r.get("judge", {})
        q = r["question"].replace("|", "/")[:60]
        reason = j.get("reason", "").replace("|", "/")
        lines.append(f"| {q} | {r['category']} | {r['rank'] or '-'} | {j.get('score', '-')} | {reason} |")
    lines += ["", "## 逐题详情", ""]
    lines += render_details(result["rows"])
    return "\n".join(lines) + "\n"


def _pages(item: dict) -> str:
    pages = item.get("pages") or []
    if not pages:
        return "?"
    return f"{pages[0]}" if len(pages) == 1 or pages[0] == pages[-1] else f"{pages[0]}-{pages[-1]}"


def _faith_line(r: dict) -> list[str]:
    f = r.get("faithfulness")
    if not f or f.get("score") is None:
        return []
    bad = f.get("unsupported") or []
    tail = f"；资料里找不到依据的陈述：{'；'.join(bad[:3])}" if bad else ""
    return [f"- **忠实度**：{f['score']:.0%}（{f.get('statements')} 条陈述）{tail}"]


def render_details(rows: list[dict]) -> list[str]:
    """每题完整展示：问题、参考答案、系统回答、裁判投票与理由、标准页与检索命中页。"""
    out: list[str] = []
    for i, r in enumerate(rows, start=1):
        j = r.get("judge", {})
        votes = j.get("votes")
        mark = {2: "✅", 1: "🟡", 0: "❌"}.get(j.get("score"), "")
        gold = r.get("gold") or {}
        gold_pages = "、".join(str(p) for p in gold.get("pages", []))
        retrieved = r.get("retrieved") or []
        if isinstance(retrieved, str):
            retrieved_text = retrieved[:300]
        else:
            retrieved_text = "；".join(
                f"{k}. {Path(str(x.get('file', ''))).stem[:24]} 第{_pages(x)}页（{x.get('score')}）"
                for k, x in enumerate(retrieved, start=1)
            )
        out += [
            f"### {i}. {mark} {r['id']}（{r['category']}）",
            "",
            f"- **得分**：{j.get('score', '-')}"
            + (f" {GRADE_LABEL.get(j['grade'], j['grade'])}" if j.get("grade") else "")
            + (f"（投票 {votes}）" if votes else ""),
            *_faith_line(r),
            f"- **检索**：标准页 {Path(str(gold.get('file', ''))).stem[:30]} 第 {gold_pages} 页，"
            f"命中排名 {r.get('rank') or '未命中'}"
            + (f"（±1 页：{r.get('rank_tol1')}）" if r.get("rank_tol1") else "")
            + (f"；精排前召回排名 {r.get('recall_rank') or '未进候选'}" if "recall_rank" in r else ""),
            f"- **检索结果**：{retrieved_text}",
            "",
            f"**问题**：{r['question']}",
            "",
            f"**参考答案**：{r['reference']}",
            "",
            "**系统回答**：",
            "",
            "\n".join(f"> {line}" for line in (r.get("answer") or "（未生成）").splitlines()),
            "",
            f"**裁判理由**：{j.get('reason', '')}",
            "",
        ]
    return out


GROUPS = {
    "表格题（中文）": lambda r: r["category"].startswith("Table"),
    "图表题（中文）": lambda r: r["category"].startswith("Chart"),
    "英文 10-K": lambda r: r["lang"] == "en",
}


def render_group_table(results: list[dict]) -> list[str]:
    """按题型拆开：解析路由主要影响表格题，矢量图表主要影响图表题。"""
    head = "| 配置 | " + " | ".join(f"{g} Hit@8 | {g} 准确率" for g in GROUPS) + " |"
    lines = ["## 按题型", "", head, "|" + "---|" * (2 * len(GROUPS) + 1)]
    for r in results:
        cells = []
        for pick in GROUPS.values():
            s = summarize([row for row in r["rows"] if pick(row)])
            cells += [_fmt(s.get("hit@8")), _fmt(s.get("accuracy"))]
        lines.append(f"| {r['tag']} | " + " | ".join(cells) + " |")
    return lines


# 2：三票取中位数，"无法回答"一律 0 分；3：拆要点逐条核对；4：计算过程和分项不算要点；
# 5：参照 SimpleQA / CRAG 的四分类（correct / partial / incorrect / missing），统计答错率和 CRAG 得分
# 6：有人工核对过的验收要点时，裁判按固定要点逐条打勾
# 7：苏州科达、vidore-280 改用固定的验收要点（regold 写入）
JUDGE_VERSION = 7


def cmd_keypoints(args) -> None:
    """为每道题生成验收要点（已有的跳过，--force 重新生成），写回 questions.json 并打印出来供人工核对。"""
    from app.services import llm

    path = args.data / "questions.json"
    items = load_questions(args.data)
    made = 0
    for it in items:
        if it.get("key_points") and not args.force:
            continue
        resp = llm.sync_client().chat.completions.create(
            model=get_settings().judge_model,
            messages=[
                {
                    "role": "user",
                    "content": KEYPOINT_PROMPT.format(question=it["question"], reference=it["answer"]),
                }
            ],
            temperature=0,
            max_tokens=600,
        )
        text = resp.choices[0].message.content or ""
        m = re.search(r"\{.*\}", text, re.S)
        try:
            pts = (
                [str(p).strip() for p in json.loads(m.group(0))["key_points"] if str(p).strip()] if m else []
            )
        except (ValueError, KeyError, TypeError):
            pts = []
        if pts:
            it["key_points"] = pts[:6]
            made += 1
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"生成 {made} 题的验收要点，已写入 {path}。请逐题核对，有问题直接改 questions.json 里的 key_points：\n"
    )
    for i, it in enumerate(items, 1):
        print(f"[{i:2d}] {it['id'][:40]}\n     问：{it['question'][:80]}\n     参考：{it['answer'][:120]}")
        for p in it.get("key_points") or ["（未生成）"]:
            print(f"     - {p}")
        print()


def cmd_rejudge(args) -> None:
    """用当前裁判重新给已有结果打分（不重新检索和生成），让不同时间跑的配置用同一把尺子比较。"""
    files = [
        f
        for f in sorted(RESULTS.glob("*.json"))
        if not f.name.startswith(("ingest_", "route_audit"))
        and (not args.tags or json.loads(f.read_text(encoding="utf-8"))["tag"] in args.tags)
    ]
    qfile = args.data / "questions.json"
    points = {it["id"]: it.get("key_points") for it in load_questions(args.data)} if qfile.exists() else {}
    for f in files:
        result = json.loads(f.read_text(encoding="utf-8"))
        rows = [r for r in result["rows"] if "answer" in r]
        if not rows or (result.get("judge_version") == JUDGE_VERSION and not args.force):
            continue
        changed = 0
        for r in rows:
            if r.get("contexts") and (args.force or "faithfulness" not in r):
                r["faithfulness"] = (
                    faithfulness(r["answer"], r["contexts"]) if r["answer"].strip() else {"score": None}
                )
            old = r["judge"]["score"]
            r["judge"] = judge(r["question"], r["reference"], r["answer"], key_points=points.get(r["id"]))
            changed += old != r["judge"]["score"]
        result["judge_version"] = JUDGE_VERSION
        result["summary"] = summarize(result["rows"])
        result["by_lang"] = {
            lang: summarize([r for r in result["rows"] if r["lang"] == lang]) for lang in ("en", "zh")
        }
        f.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        f.with_suffix(".md").write_text(render_report(result), encoding="utf-8")
        print(
            f"{result['tag']}：{len(rows)} 题重新打分，{changed} 题分数变化，准确率 {_fmt(result['summary'].get('accuracy'))}"
        )


# 对照原文核实过的参考答案更正（12-14）：键是题目 id 里的唯一片段。原答案保留在 answer_original 里。
REFERENCE_FIXES = {
    "苏州科达科技股份有限公司__603660__苏州科达__2020年__年度报告_153.png-1": (
        "原参考答案算式自相矛盾（算出来是 8,153,385.34，写的是 352,492.45，且漏了其他应收款）。",
        "28,767,316.75 元（外币货币性资产折算人民币合计）或 8,226,057.78 元（扣除外币负债后的净额），"
        "题意有歧义，答出其一即可。",
        # 模型生成的要点把两个口径拆成了两条必答项，这里固定成一条
        [
            "期末外币余额折算人民币为 28,767,316.75 元（资产合计）或 8,226,057.78 元（扣除负债后的净额），答出其一即可"
        ],
    ),
    "德勤：中国银行业2024年上半年发展回顾与展望报告_58.png-2": (
        "表 3 中兴业银行总资本净额增长 7.99%，最高的是中信银行 9.34%。",
        "中信银行（总资本净额较 2023 年末增长 9.34%，为表中最高）。",
    ),
    "vidore-195": (
        "第 65 页 Credit Card State Concentrations 表列了 5 个州，原答案漏了 Washington。",
        "California, Florida, Texas, New York, Washington",
    ),
    "东吴证券：保险行业2025年投资策略：资负共振，长期可期_16.png-2": (
        "原答案「人寿保险」指图例中的「人保寿险」，不是中国人寿（中国人寿峰值在 2022 年）。",
        "人保寿险：图中只有它的银保新单保费增速在 2021 年处于各年最高点。",
    ),
    "vidore-280": (
        "原答案只回答了内部控制；第 175 页同时披露了 2024 年 12 月 OCC 对 BANA 的同意令等法律事项，"
        "回答提到它不算错。",
        "No material changes to internal control over financial reporting were reported in Q4 2024. "
        "Legal and regulatory matters (e.g., the December 2024 OCC consent order regarding BSA/AML compliance) "
        "are disclosed separately; mentioning them is consistent with the filing.",
        ["Bank of America reported no material changes to its internal control over financial reporting"],
    ),
}


def fix_references(items: list[dict]) -> int:
    changed = 0
    for it in items:
        for key, (note, answer, *points) in REFERENCE_FIXES.items():
            if not (it["id"] == key or it["id"].endswith(key)):
                continue
            if it["answer"] != answer:
                it.setdefault("answer_original", it["answer"])
                it["answer"], it["fix_note"] = answer, note
                it.pop("key_points", None)  # 参考答案变了，验收要点要重新生成
                changed += 1
            if points and it.get("key_points") != points[0]:
                it["key_points"] = points[0]  # 人工固定的验收要点
                changed += 1
    return changed


_PNG_PAGE = re.compile(r"_(\d+)\.png")


def fix_gold_pages(items: list[dict]) -> int:
    """按截图文件名重新计算 FinRAGBench 题的标准页（旧版 prepare 按数字猜偏移，有 2 题错了一页）。"""
    changed = 0
    for it in items:
        m = _PNG_PAGE.search(it["id"])
        if not it["id"].startswith("finrag-") or not m or not it.get("excerpt"):
            continue
        source = int(m.group(1))
        gold = [source - it["excerpt"][0] + 1]
        if it["gold_pages"] != gold:
            it["gold_pages"], it["source_pages"] = gold, [source]
            changed += 1
    return changed


def _stored_rank(row: dict, gold: dict, tolerance: int = 0) -> int | None:
    hits = [
        {
            "filename": h["file"],
            "page_start": (h.get("pages") or [None])[0],
            "page_end": (h.get("pages") or [None])[-1],
        }
        for h in row.get("retrieved") or []
        if isinstance(h, dict)
    ]
    return first_hit_rank(hits, gold, tolerance)


def cmd_regold(args) -> None:
    """修正标准页后，用已保存的检索结果重算命中率（不重新检索、生成和打分）。"""
    path = args.data / "questions.json"
    items = load_questions(args.data)
    changed = fix_gold_pages(items)
    fixed_refs = fix_references(items)
    if changed or fixed_refs:
        path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"questions.json：修正 {changed} 题的标准页，{fixed_refs} 题的参考答案")
    by_id = {it["id"]: it for it in items}
    for f in sorted(RESULTS.glob("*.json")):
        if f.name.startswith(("ingest_", "route_audit")):
            continue
        result = json.loads(f.read_text(encoding="utf-8"))
        moved = 0
        for r in result["rows"]:
            it = by_id.get(r["id"])
            if not it or "retrieved" not in r:
                continue
            r["gold"] = {"file": it["file"], "pages": it["gold_pages"]}
            rank, tol = _stored_rank(r, it), _stored_rank(r, it, tolerance=1)
            moved += (rank, tol) != (r.get("rank"), r.get("rank_tol1")) or r.get("reference") != it["answer"]
            if r.get("reference") != it["answer"]:
                r["reference"] = it["answer"]
                result["judge_version"] = 0  # 参考答案变了，需要 rejudge 重新打分
            r["rank"], r["rank_tol1"] = rank, tol
        if not moved:
            continue
        result["summary"] = summarize(result["rows"])
        result["by_lang"] = {
            lang: summarize([r for r in result["rows"] if r["lang"] == lang]) for lang in ("en", "zh")
        }
        f.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        f.with_suffix(".md").write_text(render_report(result), encoding="utf-8")
        print(
            f"{result['tag']}：{moved} 题的标准页或参考答案有变化，Hit@1 {_fmt(result['summary'].get('hit@1'))}"
        )


def cmd_compare(args) -> None:
    results = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(RESULTS.glob("*.json"))
        if not p.name.startswith(("ingest_", "route_audit"))
    ]
    if not results:
        raise SystemExit("还没有评测结果")
    latest: dict[str, dict] = {}
    for r in results:
        latest[r["tag"]] = r  # 同一配置只保留最近一次
    for r in latest.values():
        if r["summary"].get("accuracy") is not None and r.get("judge_version") != JUDGE_VERSION:
            r["tag"] += "（旧裁判，先运行 rejudge）"
    table = render_summary_table(list(latest.values()))
    lines = ["# 评测对比", "", table, "", *render_group_table(list(latest.values())), ""]
    ingests = sorted(RESULTS.glob("ingest_*.json"))
    if ingests:
        lines += [
            "## 入库开销",
            "",
            "| 知识库 | 页数 | Docling 页 | VLM 调用 | 上下文调用 | 子块 | 复用向量 | 解析s | 图片描述s | 向量化s | 合计s |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for p in ingests:
            t = json.loads(p.read_text(encoding="utf-8"))
            x = t["totals"]
            lines.append(
                f"| {t['kb']} | {x['pages']:.0f} | {x['pages_docling']:.0f} | {x['vlm_calls']:.0f} | "
                f"{x.get('context_calls', 0):.0f} | {x['child_chunks']:.0f} | {x.get('chunks_reused', 0):.0f} | "
                f"{x['parse_sec']} | {x['caption_sec']} | {x['embed_sec']} | {x['total_sec']} |"
            )
    (RESULTS / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写入 {RESULTS / 'compare.md'}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FinRAG-MM 评测")
    ap.add_argument("--data", type=Path, default=DATA, help="评测集目录（含 questions.json 与 docs/）")
    # 子命令里也能写 --data；用 SUPPRESS 避免子命令的默认值覆盖写在前面的 --data
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", parents=[common], help="把评测文档上传到指定知识库并等待入库完成")
    p.add_argument("--kb", required=True)
    p.add_argument("--parser", choices=["auto", "fast", "docling", "mineru"], default="auto")
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument(
        "--reingest", action="store_true", help="已入库的文档也重新入库（增量更新，代码改了解析/切块后用）"
    )
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("run", parents=[common], help="检索 + 问答 + 裁判打分")
    p.add_argument("--kb", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default="hybrid")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--top-n", type=int, default=8)
    p.add_argument(
        "--candidates", type=int, default=None, help="精排前召回条数，默认用服务端 RETRIEVE_CANDIDATES(30)"
    )
    p.add_argument("--rerank-model", default=None, help="精排模型，默认用服务端 RERANK_MODEL")
    p.add_argument("--no-dedupe", action="store_true", help="精排后不按父块去重（消融对比用）")
    p.add_argument("--context-notes", action="store_true", help="生成时附上入库写的上下文说明（消融对比用）")
    agentic = p.add_mutually_exclusive_group()
    agentic.add_argument(
        "--agentic", dest="agentic", action="store_const", const=True, help="打开自适应补检（消融对比用）"
    )
    agentic.add_argument(
        "--no-agentic", dest="agentic", action="store_const", const=False, help="关闭自适应补检"
    )
    p.add_argument("--no-answer", action="store_true", help="只评检索，不生成答案（零生成成本）")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("rejudge", parents=[common], help="用当前裁判重新给已有结果打分（不重新检索和生成）")
    p.add_argument("tags", nargs="*", help="只处理这些配置；不填则处理全部")
    p.add_argument("--force", action="store_true", help="已经是当前裁判版本的也重新打分")
    p.set_defaults(func=cmd_rejudge)

    p = sub.add_parser(
        "regold",
        parents=[common],
        help="修正标准页和参考答案，并重算已有结果的命中率（之后用 rejudge 重新打分）",
    )
    p.set_defaults(func=cmd_regold)

    p = sub.add_parser(
        "keypoints", parents=[common], help="为每道题生成验收要点（人工核对后裁判按要点逐条打勾）"
    )
    p.add_argument("--force", action="store_true", help="已有要点的题也重新生成")
    p.set_defaults(func=cmd_keypoints)

    p = sub.add_parser("compare", parents=[common], help="汇总所有评测结果")
    p.set_defaults(func=cmd_compare)
    return ap


def results_dir(data: Path) -> Path:
    """默认评测集（finrag20，开发集）的结果放在 results/，其他评测集各放一个子目录，互不混淆。"""
    base = Path("/data/eval/results")
    return base if data.resolve() == DATA.resolve() else base / data.name


def main() -> None:
    global RESULTS
    args = build_parser().parse_args()
    RESULTS = results_dir(args.data)
    args.func(args)


if __name__ == "__main__":
    main()
