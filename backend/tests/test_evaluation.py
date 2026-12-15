import json

from evaluation.run import _ingest_totals, first_hit_rank, parse_sse, render_summary_table, summarize

ITEM = {"file": "a.pdf", "gold_pages": [10]}


def hit(filename: str, start: int | None, end: int | None = None) -> dict:
    return {"filename": filename, "page_start": start, "page_end": end if end is not None else start}


def test_first_hit_rank_matches_file_and_page_range():
    hits = [hit("b.pdf", 10), hit("a.pdf", 3), hit("a.pdf", 8, 11), hit("a.pdf", 10)]
    assert first_hit_rank(hits, ITEM) == 3  # 第 3 条的页范围 8–11 覆盖第 10 页
    assert first_hit_rank([hit("a.pdf", None)], ITEM) is None


def test_first_hit_rank_tolerance():
    hits = [hit("a.pdf", 11), hit("a.pdf", 10)]
    assert first_hit_rank(hits, ITEM) == 2
    assert first_hit_rank(hits, ITEM, tolerance=1) == 1


def test_parse_sse():
    text = "".join(
        f"event: {e}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n"
        for e, d in [
            ("citations", {"citations": []}),
            ("delta", {"text": "答：\n1"}),
            ("done", {"stats": {}}),
        ]
    )
    events = parse_sse(text)
    assert [e for e, _ in events] == ["citations", "delta", "done"]
    assert events[1][1]["text"] == "答：\n1"


def row(rank, rank_tol1, score=None, lang="zh"):
    r = {
        "rank": rank,
        "rank_tol1": rank_tol1,
        "lang": lang,
        "search_stats": {"retrieve_ms": 100, "rerank_ms": 50, "rounds": [{}] * (2 if rank is None else 1)},
    }
    if score is not None:
        r.update(judge={"score": score}, citation_hit=score > 0, answer_stats={"total_ms": 2000})
    return r


def test_summarize_metrics():
    s = summarize([row(1, 1, 2), row(4, 2, 1), row(None, 7, 0), row(None, None, 2)])
    assert s["n"] == 4
    assert s["hit@1"] == 0.25
    assert s["hit@3"] == 0.25
    assert s["hit@8"] == 0.5
    assert s["hit@8±1"] == 0.75
    assert s["mrr"] == round((1 + 1 / 4) / 4, 3)
    assert s["accuracy"] == 0.5
    assert s["avg_score"] == 1.25
    assert s["citation_hit"] == 0.75
    assert s["retrieve_ms"] == 100
    assert s["refine_rate"] == 0.5
    assert summarize([]) == {}


def test_summarize_without_answers_and_table():
    s = summarize([row(2, 2)])
    assert "accuracy" not in s
    table = render_summary_table([{"tag": "auto-hybrid", "summary": s}])
    assert "| auto-hybrid | 0% | 100% |" in table


def test_ingest_totals_ignores_missing_values():
    docs = [
        {"pages": 10, "parse_sec": 1.5, "embed_sec": 2.0, "pages_docling": 3},
        {"pages": 5, "parse_sec": None, "caption_sec": 4.0, "error": "x"},
    ]
    t = _ingest_totals(docs)
    assert t["pages"] == 15
    assert t["pages_docling"] == 3
    assert t["total_sec"] == 7.5


def test_judge_takes_median_of_votes(monkeypatch):
    from evaluation import run

    scores = iter([2, 0, 0])
    monkeypatch.setattr(run, "_judge_once", lambda prompt, t: {"score": next(scores), "reason": "r"})
    assert run.judge("q", "ref", "ans") == {"score": 0, "reason": "r", "votes": [2, 0, 0]}


def test_rejudge_rescores_saved_answers(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from evaluation import run

    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "judge", lambda q, ref, ans, key_points=None: {"score": 2, "reason": "ok"})
    rows = [
        {**row(1, 1, 0), "id": "a", "question": "q", "reference": "r", "answer": "x", "category": "Table-x"},
    ]
    result = {"tag": "old", "kb": "k", "kb_config": {}, "options": {}, "time": "t", "rows": rows}
    result.update(summary=summarize(rows), by_lang={})
    (tmp_path / "20261214-0000_old.json").write_text(json.dumps(result), encoding="utf-8")
    run.cmd_rejudge(SimpleNamespace(tags=[], force=False, data=tmp_path / "nodata"))
    saved = json.loads((tmp_path / "20261214-0000_old.json").read_text(encoding="utf-8"))
    assert saved["judge_version"] == run.JUDGE_VERSION
    assert saved["summary"]["accuracy"] == 1.0
    assert (tmp_path / "20261214-0000_old.md").exists()


def test_regold_fixes_finrag_pages_and_recomputes_ranks(tmp_path, monkeypatch):
    from evaluation import run

    data, results = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    results.mkdir()
    item = {
        "id": "finrag-报告_16.png-2",
        "lang": "zh",
        "answer": "r",
        "file": "报告.pdf",
        "gold_pages": [13],
        "source_pages": [15],
        "excerpt": [3, 27],
    }
    (data / "questions.json").write_text(json.dumps([item], ensure_ascii=False), encoding="utf-8")
    row = {
        "id": item["id"],
        "lang": "zh",
        "category": "c",
        "question": "q",
        "reference": "r",
        "gold": {"file": "报告.pdf", "pages": [13]},
        "rank": 2,
        "rank_tol1": 1,
        "retrieved": [
            {"file": "报告.pdf", "pages": [14, 14], "score": 0.8},
            {"file": "报告.pdf", "pages": [13, 13], "score": 0.5},
        ],
        "search_stats": {},
        "answer": "a",
        "answer_stats": {},
        "citation_hit": True,
        "judge": {"score": 2, "reason": "", "votes": [2, 2, 2]},
    }
    result = {
        "tag": "t",
        "kb": "k",
        "kb_config": {},
        "options": {},
        "time": "",
        "judge_version": 2,
        "rows": [row],
    }
    (results / "x.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(run, "RESULTS", results)

    run.cmd_regold(type("A", (), {"data": data})())

    fixed = json.loads((data / "questions.json").read_text(encoding="utf-8"))[0]
    assert fixed["gold_pages"] == [14] and fixed["source_pages"] == [16]
    saved = json.loads((results / "x.json").read_text(encoding="utf-8"))
    assert saved["rows"][0]["rank"] == 1
    assert saved["summary"]["hit@1"] == 1.0


def test_summary_reports_recall_before_rerank():
    from evaluation.run import summarize

    base = {"rank": None, "rank_tol1": None, "search_stats": {}}
    rows = [{**base, "recall_rank": 12}, {**base, "recall_rank": None}]
    assert summarize(rows)["recall@cand"] == 0.5
    assert summarize([base])["recall@cand"] is None


def test_rubric_judge_scores_by_covered_points(monkeypatch):
    from types import SimpleNamespace

    from evaluation import run

    both = [{"covered": True}, {"covered": True}]
    half = [{"covered": True}, {"covered": False}]
    assert run.normalize_grade("correct", both) == "correct"
    assert run.normalize_grade("correct", half) == "partial"  # 标签和要点不一致时按要点
    assert run.normalize_grade("correct", [{"covered": False}]) == "missing"
    assert run.normalize_grade("incorrect", both) == "incorrect"
    assert run.normalize_grade("胡说", both) == "missing"

    # vidore-20 那种"语气谨慎但内容对不上"的回答：要点全未覆盖 → 0 分，理由里列出缺了什么
    reply = (
        '{"points": [{"point": "Money market", "covered": false}, {"point": "Corporate debt", "covered": false}],'
        ' "grade": "correct", "reason": "回答给的是 2025 年目标配置"}'
    )
    fake = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
                )
            )
        )
    )
    monkeypatch.setattr("app.services.llm.sync_client", lambda: fake)
    out = run._judge_once("p", 0)
    assert out["score"] == 0 and out["grade"] == "missing" and "Money market" in out["reason"]


def test_summary_reports_crag_style_rates():
    from evaluation.run import summarize

    base = {"rank": 1, "rank_tol1": 1, "search_stats": {}, "citation_hit": True, "answer_stats": {}}
    grades = ["correct", "partial", "incorrect", "missing"]
    rows = [{**base, "judge": {"score": {"correct": 2, "partial": 1}.get(g, 0), "grade": g}} for g in grades]
    out = summarize(rows)
    assert out["accuracy"] == 0.25 and out["hallucination"] == 0.25 and out["missing"] == 0.25
    assert out["truthfulness"] == round((1 + 0.5 + 0 - 1) / 4, 2)


def test_judge_uses_fixed_key_points_when_reviewed(monkeypatch):
    from evaluation import run

    prompts = []
    monkeypatch.setattr(
        run, "_judge_once", lambda prompt, t: prompts.append(prompt) or {"score": 2, "reason": "r"}
    )
    run.judge("q", "ref", "ans", votes=1, key_points=["中信银行", "9.34%"])
    assert "【验收要点】\n1. 中信银行\n2. 9.34%" in prompts[0] and "不要增删" in prompts[0]
    run.judge("q", "ref", "ans", votes=1)
    assert "【验收要点】" not in prompts[1]


def test_faithfulness_counts_unsupported_statements(monkeypatch):
    from types import SimpleNamespace

    from evaluation import run

    def reply(text):
        msg = SimpleNamespace(content=text)
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=msg)])
                )
            )
        )

    out_json = '{"statements": [{"text": "招商银行增长 8.92%", "supported": false}, {"text": "农业银行 6.58%", "supported": true}]}'
    monkeypatch.setattr("app.services.llm.sync_client", lambda: reply(out_json))
    f = run.faithfulness("答", "资料")
    assert f["score"] == 0.5 and f["unsupported"] == ["招商银行增长 8.92%"]
    monkeypatch.setattr("app.services.llm.sync_client", lambda: reply('{"statements": []}'))
    assert run.faithfulness("资料中没有找到", "资料")["score"] is None

    ctx = run.format_contexts([{"index": 1, "filename": "a.pdf", "page_start": 3, "context": "父块内容"}])
    assert ctx.startswith("[1] a.pdf 第3页\n父块内容")

    base = {"rank": 1, "rank_tol1": 1, "search_stats": {}, "citation_hit": True, "answer_stats": {}}
    rows = [
        {**base, "judge": {"score": 2}, "faithfulness": {"score": 1.0}},
        {**base, "judge": {"score": 0}, "faithfulness": {"score": 0.5}},
        {**base, "judge": {"score": 0}, "faithfulness": {"score": None}},
    ]
    assert run.summarize(rows)["faithfulness"] == 0.75


def test_run_parser_accepts_every_option_cmd_run_reads():
    from evaluation.run import build_parser

    args = build_parser().parse_args(
        [
            "run",
            "--kb",
            "k",
            "--tag",
            "t",
            "--rerank-model",
            "qwen3-reranker-8b",
            "--no-dedupe",
            "--candidates",
            "50",
        ]
    )
    assert args.rerank_model == "qwen3-reranker-8b" and args.no_dedupe and args.candidates == 50
    defaults = build_parser().parse_args(["run", "--kb", "k", "--tag", "t"])
    assert defaults.rerank_model is None and not defaults.no_dedupe


def test_reference_fixes_pin_key_points():
    from evaluation.run import fix_references

    items = [
        {
            "id": "finrag-2021-03-23__苏州科达科技股份有限公司__603660__苏州科达__2020年__年度报告_153.png-1",
            "answer": "旧答案",
            "key_points": ["资产合计 28,767,316.75 元", "净额 8,226,057.78 元"],
        },
        {"id": "vidore-280", "answer": "No, Bank of America did not report material changes."},
    ]
    assert fix_references(items) == 4
    assert len(items[0]["key_points"]) == 1 and "其一即可" in items[0]["key_points"][0]
    assert items[1]["key_points"] and "OCC" in items[1]["answer"]
    assert fix_references(items) == 0  # 幂等


def test_answer_language_hint_and_sources_carry_table_summary():
    from app.services.rag_graph import answer_language_hint, format_sources
    from app.services.retrieval import Hit

    assert (
        answer_language_hint("How does Bank of America focus on human capital?").strip()
        == "Answer in English."
    )
    assert answer_language_hint("工商银行 2023 年 AAA 评级占比") == ""
    hit = Hit(
        1,
        2,
        3,
        "稳定报告.pdf",
        "附录",
        "table",
        13,
        13,
        "子块",
        "|项目|第四季度|",
        0.9,
        summary="附表10 2016年中资大型银行资产负债表",
    )
    assert "说明" not in format_sources([hit])  # 默认不给生成模型
    text = format_sources([hit], notes=True)
    assert "（说明：附表10 2016年中资大型银行资产负债表）\n|项目|第四季度|" in text


def test_data_option_works_before_or_after_subcommand():
    from pathlib import Path

    from evaluation.run import DATA, build_parser, results_dir

    p = build_parser()
    before = p.parse_args(["--data", "/data/eval/finrag50", "rejudge"])
    after = p.parse_args(["rejudge", "--data", "/data/eval/finrag50"])
    default = p.parse_args(["compare"])
    assert before.data == after.data == Path("/data/eval/finrag50")
    assert default.data == DATA
    # 开发集结果沿用 results/，保留集单独一个子目录，两边的 rejudge / compare 互不混淆
    assert results_dir(DATA) == Path("/data/eval/results")
    assert results_dir(Path("/data/eval/finrag50")) == Path("/data/eval/results/finrag50")
