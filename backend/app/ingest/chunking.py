"""结构感知的父子块切分。

1. 按标题把 Block 归入章节，记录标题路径（如 "第1章 > 1.1 收入构成"）；
2. 父块：同一章节内的内容按 ``parent_chars`` 聚合，不跨章节，保证回填给大模型的上下文语义完整；
3. 子块：父块内的正文按句子切成 ``child_chars`` 左右并带重叠；表格、图片描述各自成块，不与正文混切，
   表格过长时按行拆分并重复表头；
4. "问题和结论在一块里"：表格 / 图片块带上自己的标题、单位和资料来源——解析器给出的 caption，
   或紧挨在前面的一行短文字（如"合同资产 单位：元"）和紧跟在后面的"注：/ 资料来源："。拆分的表格每段都带。
"""

import re
from dataclasses import dataclass, field

from app.ingest.parsers import Block


@dataclass
class ChildChunk:
    content: str
    source_type: str  # text | table | image
    page_start: int | None
    page_end: int | None
    image_sha256: str | None = None


@dataclass
class ParentChunk:
    heading: str
    content: str
    page_start: int | None
    page_end: int | None
    children: list[ChildChunk] = field(default_factory=list)


@dataclass
class _Unit:
    kind: str  # text | table | image
    text: str
    page: int | None
    caption: str = ""
    image_sha256: str | None = None


_LEAD_MAX_CHARS = 120  # 表格前面多短的一行文字算"表名 / 单位"
_NOTE = re.compile(r"^\s*(注[:：\s\d]|备注|资料来源|数据来源|来源[:：]|Source|Note)", re.I)


_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])|(?<=\.)\s+")


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s and s.strip()]


def _pages(units: list[_Unit]) -> tuple[int | None, int | None]:
    pages = [u.page for u in units if u.page is not None]
    return (min(pages), max(pages)) if pages else (None, None)


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """按句子聚合到 size 左右；单句超长时硬切。相邻块以整句重叠，重叠总长不超过 overlap。"""
    if len(text) <= size:
        return [text]
    pieces: list[str] = []
    for sent in _split_sentences(text):
        while len(sent) > size:
            pieces.append(sent[:size])
            sent = sent[size - overlap :]
        pieces.append(sent)
    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and sum(map(len, current)) + len(piece) > size:
            chunks.append("".join(current).strip())
            # 重叠以整句为单位：带上末尾若干句（总长不超过 overlap），避免子块从半句话开始
            tail: list[str] = []
            for prev in reversed(current):
                if sum(map(len, tail)) + len(prev) > overlap:
                    break
                tail.insert(0, prev)
            current = tail
        current.append(piece)
    if "".join(current).strip():
        chunks.append("".join(current).strip())
    return chunks


def split_table(table: str, size: int) -> list[str]:
    lines = table.splitlines()
    if len(table) <= size or len(lines) <= 3:
        return [table]
    header, rows = lines[:2], lines[2:]
    chunks, current = [], list(header)
    for row in rows:
        if len(current) > 2 and sum(len(x) + 1 for x in current) + len(row) > size:
            chunks.append("\n".join(current))
            current = list(header)
        current.append(row)
    chunks.append("\n".join(current))
    return chunks


def _sections(blocks: list[Block]) -> list[tuple[str, list[_Unit]]]:
    sections: list[tuple[str, list[_Unit]]] = []
    stack: list[tuple[int, str]] = []
    units: list[_Unit] = []

    def heading_path() -> str:
        return " > ".join(title for _, title in stack)

    for b in blocks:
        if b.kind == "heading":
            if units:
                sections.append((heading_path(), units))
                units = []
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text))
        elif b.text.strip():
            sha = b.image.sha256 if b.kind == "image" and b.image is not None else None
            units.append(_Unit(b.kind, b.text.strip(), b.page, getattr(b, "caption", "") or "", sha))
    if units:
        sections.append((heading_path(), units))
    return sections


def _lead_text(unit: _Unit, buffer: list[_Unit]) -> str:
    """表格 / 图片的标题：解析器识别出的 caption，加上紧挨在前面、同一页的一行短文字（如"单位：元"）。

    那行短文字从正文缓冲里拿走，避免它单独成块、和表格分开被检索。
    """
    caption = unit.caption
    if not (buffer and buffer[-1].page == unit.page and len(buffer[-1].text) <= _LEAD_MAX_CHARS):
        return caption
    prev = buffer.pop().text
    if not caption or prev in caption:
        return caption or prev
    if caption in prev:
        return prev
    return f"{prev} {caption}"


def _note_text(group: list[_Unit], idx: int, skip: set[int]) -> str:
    """紧跟在表格 / 图片后面的"注：/ 资料来源："段落并进同一块。"""
    nxt = idx + 1
    if nxt >= len(group):
        return ""
    text = group[nxt].text
    if (
        group[nxt].kind == "text"
        and _NOTE.match(text)
        and len(text) <= 300
        and text not in group[idx].caption
    ):
        skip.add(nxt)
        return text
    return ""


def build_chunks(
    blocks: list[Block], parent_chars: int = 1800, child_chars: int = 450, overlap: int = 60
) -> list[ParentChunk]:
    parents: list[ParentChunk] = []
    for heading, units in _sections(blocks):
        # 1) 按长度把章节内容分组成父块（不跨章节）
        groups: list[list[_Unit]] = []
        current: list[_Unit] = []
        size = 0
        for u in units:
            if current and size + len(u.text) > parent_chars:
                groups.append(current)
                current, size = [], 0
            current.append(u)
            size += len(u.text)
        if current:
            groups.append(current)

        # 2) 每个父块内切子块；连续的正文段落先合并再切，避免碎片
        for group in groups:
            start, end = _pages(group)
            parent = ParentChunk(heading, "\n\n".join(u.text for u in group), start, end)
            buffer: list[_Unit] = []

            def flush_text(parent: ParentChunk = parent, buffer: list[_Unit] = buffer) -> None:
                if not buffer:
                    return
                s, e = _pages(buffer)
                for piece in split_text(" ".join(u.text for u in buffer), child_chars, overlap):
                    parent.children.append(ChildChunk(piece, "text", s, e))
                buffer.clear()

            skip: set[int] = set()
            for idx, u in enumerate(group):
                if idx in skip:
                    continue
                if u.kind == "text":
                    buffer.append(u)
                    continue
                lead = _lead_text(u, buffer)
                note = _note_text(group, idx, skip)
                flush_text()
                pieces = split_table(u.text, child_chars * 2) if u.kind == "table" else [u.text]
                for piece in pieces:
                    content = "\n".join(x for x in (lead, piece, note) if x)
                    parent.children.append(ChildChunk(content, u.kind, u.page, u.page, u.image_sha256))
            flush_text()
            parents.append(parent)
    return parents


def document_title(filename: str | None) -> str:
    """从文件名得到文档标题，例如 "2021-03-23__苏州科达__2020年__年度报告.pdf" → "2021-03-23 苏州科达 2020年 年度报告"。"""
    if not filename:
        return ""
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", filename)
    return " ".join(re.sub(r"_+", " ", stem).split())


def embedding_text(heading: str, content: str, title: str = "", context: str = "") -> str:
    """向量化 / 精排时把文档标题和章节路径拼在前面。

    金融文档里大量段落没有主语（"营业收入同比增长 3%"是哪家公司、哪一年的？），各家年报里也有大量同名表格，
    带上"文档 > 章节"后，"工商银行 2023 年 AAA 评级"这类问题才能和正确的那份文档对上。
    """
    prefix = " > ".join(x for x in (title, heading) if x)
    head = "\n".join(x for x in (prefix, context) if x)  # context：入库时 LLM 写的"这段在讲什么"
    return f"{head}\n{content}" if head else content
