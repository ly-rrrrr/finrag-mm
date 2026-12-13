"""结构感知的父子块切分。

1. 按标题把 Block 归入章节，记录标题路径（如 "第1章 > 1.1 收入构成"）；
2. 父块：同一章节内的内容按 ``parent_chars`` 聚合，不跨章节，保证回填给大模型的上下文语义完整；
3. 子块：父块内的正文按句子切成 ``child_chars`` 左右并带重叠；表格、图片描述各自成块，不与正文混切，
   表格过长时按行拆分并重复表头。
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
            units.append(_Unit(b.kind, b.text.strip(), b.page))
    if units:
        sections.append((heading_path(), units))
    return sections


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

            for u in group:
                if u.kind == "text":
                    buffer.append(u)
                    continue
                flush_text()
                pieces = split_table(u.text, child_chars * 2) if u.kind == "table" else [u.text]
                for piece in pieces:
                    parent.children.append(ChildChunk(piece, u.kind, u.page, u.page))
            flush_text()
            parents.append(parent)
    return parents


def embedding_text(heading: str, content: str) -> str:
    """向量化时把标题路径拼在前面，让"无主语"的段落也能被章节主题召回。"""
    return f"{heading}\n{content}" if heading else content
