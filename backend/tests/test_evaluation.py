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
    monkeypatch.setattr(run, "judge", lambda q, ref, ans: {"score": 2, "reason": "ok"})
    rows = [
        {**row(1, 1, 0), "id": "a", "question": "q", "reference": "r", "answer": "x", "category": "Table-x"},
    ]
    result = {"tag": "old", "kb": "k", "kb_config": {}, "options": {}, "time": "t", "rows": rows}
    result.update(summary=summarize(rows), by_lang={})
    (tmp_path / "20261214-0000_old.json").write_text(json.dumps(result), encoding="utf-8")
    run.cmd_rejudge(SimpleNamespace(tags=[], force=False))
    saved = json.loads((tmp_path / "20261214-0000_old.json").read_text(encoding="utf-8"))
    assert saved["judge_version"] == run.JUDGE_VERSION
    assert saved["summary"]["accuracy"] == 1.0
    assert (tmp_path / "20261214-0000_old.md").exists()
