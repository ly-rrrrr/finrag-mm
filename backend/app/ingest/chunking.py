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
    note: str = ""  # 紧跟在表格 / 图片后面的"注：/ 资料来源："

    def render(self) -> str:
        """交给大模型的完整内容：标题 / 单位 + 正文 + 注释。父块用它拼接，表名不会和表格分开。"""
        return "\n".join(x for x in (self.caption, self.text, self.note) if x)


_LEAD_MAX_CHARS = 120  # 表格前面多短的一行文字算"表名 / 单位"
_LEAD_MAX_UNITS = 3  # 最多往前吸收几行（如"附表10 xx资产负债表" + "（季末余额）" + "单位：亿元"）
_LEAD_TOTAL_CHARS = 200
_EXTRA_LEAD_CHARS = 80  # 再往前的行要更短、且不像正文句子（不以句号结尾）才算表名的一部分
_LINE_END = ("。", "！", "？", "；", ".", "!", "?")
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


def _merge_caption(lead: str, caption: str) -> str:
    if not caption or lead in caption:
        return caption or lead
    if caption in lead:
        return lead
    return f"{lead} {caption}"


def _attach_captions(units: list[_Unit]) -> list[_Unit]:
    """在分父块之前，把表格 / 图片的表名、单位、注释并进它自己。

    表名：紧挨在前面、同一页的几行短文字（如"附表10 2016年中资大型银行资产负债表""单位：亿元"）；
    注释：紧跟在后面的"注：/ 资料来源："段落。先绑定再分组，父块的边界就不会把表名和表格切开——
    报告里常有十几张结构完全相同、只有表名不同的表，丢了表名大模型就分不清是哪一张。
    """
    out: list[_Unit] = []
    for u in units:
        if u.kind == "text" and out and out[-1].kind != "text" and not out[-1].note:
            prev = out[-1]
            if _NOTE.match(u.text) and len(u.text) <= 300 and u.text not in prev.caption:
                prev.note = u.text
                continue
        if u.kind in ("table", "image"):
            leads: list[str] = []
            total = 0
            while (
                out
                and len(leads) < _LEAD_MAX_UNITS
                and out[-1].kind == "text"
                and out[-1].page == u.page
                and len(out[-1].text) <= _LEAD_MAX_CHARS
                and total + len(out[-1].text) <= _LEAD_TOTAL_CHARS
                and not _NOTE.match(out[-1].text)
                and (
                    not leads
                    or (len(out[-1].text) <= _EXTRA_LEAD_CHARS and not out[-1].text.endswith(_LINE_END))
                )
            ):
                total += len(out[-1].text)
                leads.insert(0, out.pop().text)
            if leads:
                u.caption = _merge_caption(" ".join(leads), u.caption)
        out.append(u)
    return out


def build_chunks(
    blocks: list[Block], parent_chars: int = 1800, child_chars: int = 450, overlap: int = 60
) -> list[ParentChunk]:
    parents: list[ParentChunk] = []
    for heading, units in _sections(blocks):
        units = _attach_captions(units)
        # 1) 按长度把章节内容分组成父块（不跨章节）
        groups: list[list[_Unit]] = []
        current: list[_Unit] = []
        size = 0
        for u in units:
            n = len(u.render())
            if current and size + n > parent_chars:
                groups.append(current)
                current, size = [], 0
            current.append(u)
            size += n
        if current:
            groups.append(current)

        # 2) 每个父块内切子块；连续的正文段落先合并再切，避免碎片
        for group in groups:
            start, end = _pages(group)
            parent = ParentChunk(heading, "\n\n".join(u.render() for u in group), start, end)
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
                    content = "\n".join(x for x in (u.caption, piece, u.note) if x)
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
