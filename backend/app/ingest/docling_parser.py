"""Docling 解析：只转换被路由过来的页，并把页码映射回原文档。

Docling 是可选依赖（Worker 镜像安装，体积较大），模型从本地目录离线加载（``DOCLING_ARTIFACTS_PATH``）。
"""

import io
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from loguru import logger

from app.core.config import get_settings
from app.ingest.parsers import Block, ImageRef


def unavailable_reason() -> str | None:
    """Docling 不可用的原因；可用时返回 None。"""
    try:
        import docling  # noqa: F401
    except ImportError:
        return "未安装 docling"
    path = get_settings().docling_artifacts_path
    if path and (not Path(path).is_dir() or not any(Path(path).iterdir())):
        return f"模型目录不存在或为空：{path}"
    return None


@lru_cache(maxsize=2)
def _converter(ocr: bool):
    """模型加载要几秒，按是否 OCR 缓存两个转换器，同一 Worker 进程内复用。"""
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, TableStructureOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    s = get_settings()
    # 两个 Worker 进程同时跑 Docling 时各占一半核，避免线程超额订阅把每页拖到几十秒
    threads = s.docling_num_threads or max(1, (os.cpu_count() or 4) // max(1, s.worker_concurrency))
    mode = TableFormerMode.FAST if s.docling_table_mode == "fast" else TableFormerMode.ACCURATE
    options = PdfPipelineOptions(
        artifacts_path=s.docling_artifacts_path,
        do_ocr=ocr,
        do_table_structure=True,
        table_structure_options=TableStructureOptions(mode=mode),
        accelerator_options=AcceleratorOptions(num_threads=threads, device="cpu"),
        generate_picture_images=True,
        images_scale=2.0,
    )
    logger.info(f"加载 Docling 转换器（OCR={'开' if ocr else '关'}，表格 {mode.value}，{threads} 线程）")
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def docling_to_blocks(dl_doc, page_map: dict[int, int]) -> dict[int, list[Block]]:
    """把 DoclingDocument 转成 Block，按原文档页码分组。page_map: Docling 子文档页码 → 原页码。"""
    from docling_core.types.doc import (
        DocItemLabel,
        ListItem,
        PictureItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
        TitleItem,
    )

    skip = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
    out: dict[int, list[Block]] = {p: [] for p in page_map.values()}
    for item, _ in dl_doc.iterate_items():
        if item.label in skip or not item.prov:
            continue
        prov = item.prov[0]
        page = page_map.get(prov.page_no)
        if page is None:
            continue
        blocks = out[page]
        if isinstance(item, TitleItem):
            blocks.append(Block("heading", item.text.strip(), page, level=1))
        elif isinstance(item, SectionHeaderItem):
            blocks.append(Block("heading", item.text.strip(), page, level=int(item.level) + 1))
        elif isinstance(item, TableItem):
            md = item.export_to_markdown(dl_doc).strip()
            if md:
                blocks.append(Block("table", md, page, caption=_caption(item, dl_doc)))
        elif isinstance(item, PictureItem):
            image = item.get_image(dl_doc)
            if image is None:
                continue
            buf = io.BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            size = dl_doc.pages[prov.page_no].size
            box = prov.bbox
            ratio = abs((box.r - box.l) * (box.t - box.b)) / max(size.width * size.height, 1.0)
            # Docling 渲染图按 images_scale=2 放大，尺寸折回原始比例再参与"小图"判断
            w, h = image.size
            blocks.append(
                Block(
                    "image",
                    "",
                    page,
                    image=ImageRef(buf.getvalue(), "image/png", w // 2, h // 2, ratio),
                    caption=_caption(item, dl_doc),
                )
            )
        elif isinstance(item, TextItem) and item.text.strip():
            prefix = "- " if isinstance(item, ListItem) else ""
            blocks.append(Block("text", prefix + item.text.strip(), page))
    return out


def _caption(item, dl_doc) -> str:
    """Docling 识别出的图表 / 表格标题（如"表 3 合同资产"），切块时和内容绑在一起。"""
    texts = []
    for ref in getattr(item, "captions", None) or []:
        try:
            texts.append(getattr(ref.resolve(dl_doc), "text", "") or "")
        except Exception:  # noqa: BLE001 - 引用解析失败就不带标题
            continue
    return " ".join(" ".join(texts).split())


def convert_pages(src_doc, pages: list[int], ocr: bool) -> dict[int, list[Block]]:
    """把原 PDF 中的指定页拼成子文档交给 Docling，结果按原页码返回。"""
    import pymupdf

    sub = pymupdf.open()
    for p in pages:
        sub.insert_pdf(src_doc, from_page=p - 1, to_page=p - 1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pages.pdf"
        sub.save(path)
        sub.close()
        result = _converter(ocr).convert(path)
    return docling_to_blocks(result.document, {i: p for i, p in enumerate(pages, start=1)})
