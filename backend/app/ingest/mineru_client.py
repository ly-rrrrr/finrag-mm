"""MinerU 本地服务（mineru-api，4.x 的 /v1/tasks 协议）的最小客户端，只依赖 httpx 和标准库。

协议：POST /v1/tasks 登记文件（文件名、大小、sha256）→ 按返回的 upload 地址 PUT 文件内容 →
轮询 GET /v1/tasks/{id} 直到 completed → 下载 result_url 得到结果 zip
（markdown.md、middle_json.json、structured_content.json、images/）。

也可以单独运行，用来在本机测试 MinerU 的速度和解析结果：

    python backend/app/ingest/mineru_client.py 某份.pdf --api http://127.0.0.1:8010 --out data/mineru_test
"""

from __future__ import annotations

import contextlib
import hashlib
import time
from pathlib import Path
from urllib.parse import quote, urljoin

import httpx

TERMINAL = {"completed", "partial", "failed", "canceled"}


class MinerUError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(resp: httpx.Response) -> dict:
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code >= 400 or not isinstance(data, dict):
        raise MinerUError(f"MinerU 返回 HTTP {resp.status_code}: {resp.text[:300]}")
    return data


def _cancel(cli: httpx.Client, task_url: str, headers: dict) -> None:
    with contextlib.suppress(Exception):  # 尽力而为
        cli.post(f"{task_url}/cancel", headers=headers, timeout=10)


def _wait(cli, task, task_url, path, size, base, headers, timeout, on_status) -> dict:
    """按需上传文件并轮询到任务结束。"""
    uploaded = False
    deadline = time.monotonic() + timeout
    while True:
        file = task["files"][0]
        if not uploaded and file.get("status") == "waiting-file" and file.get("upload"):
            link = file["upload"]
            url = urljoin(base + "/", link["url"])
            put_headers = {**link.get("headers", {}), "content-length": str(size)}
            if url.startswith(base):
                put_headers.update(headers)
            resp = cli.put(url, content=path.read_bytes(), headers=put_headers)
            if resp.status_code >= 400:
                raise MinerUError(f"上传失败 HTTP {resp.status_code}: {resp.text[:300]}")
            uploaded = True
        if task["status"] in TERMINAL:
            return task
        if time.monotonic() > deadline:
            raise MinerUError(f"MinerU 解析超时（{timeout:.0f}s）")
        time.sleep(1.0)
        task = _check(cli.get(task_url, headers=headers))
        if on_status:
            on_status(task["status"])


def parse_to_zip(
    path: str | Path,
    api_url: str,
    *,
    tier: str | None = "basic",
    api_key: str | None = None,
    timeout: float = 3600,
    page_range: str = "",
    ocr_mode: str = "auto",
    on_status=None,
) -> bytes:
    """把一个文件交给 MinerU 解析，返回结果 zip 的字节。"""
    path = Path(path)
    base = api_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    item: dict = {"file_name": path.name, "bytes": path.stat().st_size, "sha256sum": _sha256(path)}
    if page_range:
        item["page_range"] = page_range
    payload: dict = {"files": [item], "output_formats": ["default"]}
    if tier:
        payload["tier"] = tier
    if ocr_mode != "auto":
        payload["ocr_mode"] = ocr_mode  # auto | txt | ocr

    # trust_env=False：本机服务不走 HTTP(S)_PROXY（容器里配了模型代理）
    with httpx.Client(timeout=httpx.Timeout(120, connect=15), trust_env=False) as cli:
        task = _check(cli.post(f"{base}/v1/tasks", json=payload, headers=headers))
        task_url = f"{base}/v1/tasks/{quote(task['task_id'], safe='')}"
        try:
            task = _wait(cli, task, task_url, path, item["bytes"], base, headers, timeout, on_status)
        except BaseException:
            # 用户取消入库、超时或 Worker 退出时，通知 MinerU 停掉这个任务，否则它会继续占着解析槽位，
            # 后面的文档只能排队等它跑完
            _cancel(cli, task_url, headers)
            raise
        file = task["files"][0]
        if file.get("status") != "completed" or not file.get("result_url"):
            raise MinerUError(
                f"MinerU 解析失败：{task.get('status')} {task.get('error') or file.get('error') or ''}"
            )
        url = urljoin(base + "/", file["result_url"])
        resp = cli.get(url, headers=headers if url.startswith(base) else {}, follow_redirects=True)
        if resp.status_code >= 400:
            raise MinerUError(f"下载结果失败 HTTP {resp.status_code}")
        return resp.content


def _main() -> None:
    import argparse
    import io
    import json
    import zipfile

    p = argparse.ArgumentParser(description="用本机 mineru-api 解析文件并计时")
    p.add_argument("files", nargs="+")
    p.add_argument("--api", default="http://127.0.0.1:8010")
    p.add_argument("--tier", default="basic")
    p.add_argument("--out", default="data/mineru_test")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in args.files:
        t0 = time.perf_counter()
        data = parse_to_zip(f, args.api, tier=args.tier)
        sec = time.perf_counter() - t0
        target = out / (Path(f).stem + ".zip")
        target.write_bytes(data)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            content = json.loads(z.read("structured_content.json"))
        pages = len(content.get("pages", []))
        print(f"{Path(f).name}: {pages} 页，{sec:.1f}s，每页 {sec / max(pages, 1):.2f}s → {target}")


if __name__ == "__main__":
    _main()
