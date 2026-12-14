from app.ingest.parsers import Block
from evaluation.route_audit import row_f1, table_rows


def table(md: str) -> list[Block]:
    return [Block("table", md, 1), Block("text", "不是表格 | 的文字", 1)]


REF = table("|项目|2024|2023|\n|---|---|---|\n|营业收入|3,375|3,391|\n|净利润|1,484|1,466|")


def test_table_rows_normalizes_cells_and_skips_separator():
    assert table_rows(REF) == [
        ("项目", "2024", "2023"),
        ("营业收入", "3375", "3391"),
        ("净利润", "1484", "1466"),
    ]


def test_row_f1_detects_misaligned_columns():
    assert row_f1(table_rows(REF), table_rows(REF)) == 1.0
    # 列错位：两列被并成一格
    broken = table("|项目|2024 2023|\n|---|---|\n|营业收入|3,375 3,391|\n|净利润|1,484 1,466|")
    assert row_f1(table_rows(REF), table_rows(broken)) == 0.0
    # 快速解析没识别出表格
    assert row_f1(table_rows(REF), []) == 0.0
    # 参照没有表格时无从比较
    assert row_f1([], table_rows(REF)) is None
