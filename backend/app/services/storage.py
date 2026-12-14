import hashlib
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import get_settings

CHUNK = 1024 * 1024


class UploadTooLarge(Exception):
    pass


async def save_upload(file: UploadFile, kb_id: int) -> tuple[Path, int, str]:
    """流式写盘并同时计算 sha256，返回 (路径, 字节数, sha256)。超出大小限制时删除半成品并报错。"""
    settings = get_settings()
    limit = settings.max_upload_mb * 1024 * 1024
    suffix = Path(file.filename or "").suffix.lower()
    target_dir = settings.upload_dir / str(kb_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{uuid.uuid4().hex}{suffix}"

    digest = hashlib.sha256()
    size = 0
    try:
        with target.open("wb") as fh:
            while chunk := await file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise UploadTooLarge(f"文件超过 {settings.max_upload_mb} MB 限制")
                digest.update(chunk)
                fh.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return target, size, digest.hexdigest()


def image_path(sha256: str) -> Path:
    """图片切块的原图位置（按内容寻址，跨文档共用）。"""
    return get_settings().upload_dir / "images" / sha256[:2] / f"{sha256}.img"


def save_image(sha256: str, data: bytes) -> None:
    path = image_path(sha256)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def image_mime(data: bytes) -> str:
    return "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
