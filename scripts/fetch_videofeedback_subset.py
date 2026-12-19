#!/usr/bin/env python3
"""获取开源数据集 TIGER-Lab/VideoFeedback 的小子集，用于跑通 VideoQC P1 流程。

为什么用「远程 ZIP 按需读取」：
  完整 test/videos_annotated.zip 约 168MB（含 680 条视频），而 P1 只需要少量样本。
  脚本只读取 ZIP 的中央目录 + 选中成员的字节范围，不下载整包；默认走 hf-mirror.com 镜像。

数据：VideoFeedback（Apache-2.0），680 条 test 生成视频 + 5 维人工评分
  字段：visual quality / temporal consistency / dynamic degree / text-to-video alignment / factual consistency
  出处：https://huggingface.co/datasets/TIGER-Lab/VideoFeedback (arXiv:2406.15252)

用法：
  python scripts/fetch_videofeedback_subset.py --n 12
  python scripts/fetch_videofeedback_subset.py --n 20 --seed 7 --mirror https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCORE_KEYS = [
    "visual quality",
    "temporal consistency",
    "dynamic degree",
    "text-to-video alignment",
    "factual consistency",
]

UA = {"User-Agent": "Mozilla/5.0 (videoqc-fetch)"}


class HttpRangeFile(io.RawIOBase):
    """把远程 HTTP 文件包装成可 seek 的只读文件，供 zipfile 按需读取。"""

    def __init__(self, url: str, size: int, block: int = 1024 * 1024, retries: int = 3):
        self.url = url
        self.size = size
        self.block = block
        self.retries = retries
        self.pos = 0
        self.blocks: dict[int, bytes] = {}

    # --- io.RawIOBase ---
    def readable(self) -> bool:  # noqa: D102
        return True

    def seekable(self) -> bool:  # noqa: D102
        return True

    def tell(self) -> int:  # noqa: D102
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:  # noqa: D102
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(f"bad whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _get_block(self, bi: int) -> bytes:
        if bi not in self.blocks:
            start = bi * self.block
            end = min(self.size - 1, start + self.block - 1)
            last_err: Exception | None = None
            for attempt in range(self.retries):
                try:
                    req = urllib.request.Request(
                        self.url,
                        headers={**UA, "Range": f"bytes={start}-{end}"},
                    )
                    with urllib.request.urlopen(req, timeout=90) as r:
                        self.blocks[bi] = r.read()
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    if attempt == self.retries - 1:
                        raise
                    time.sleep(1.5 * (attempt + 1))
        return self.blocks[bi]

    def read(self, n: int = -1) -> bytes:  # noqa: D102
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size)
        out = bytearray()
        while self.pos < end:
            bi = self.pos // self.block
            blk = self._get_block(bi)
            off = self.pos - bi * self.block
            take = min(end - self.pos, len(blk) - off)
            out += blk[off : off + take]
            self.pos += take
        return bytes(out)


def download_file(url: str, dest: Path, *, timeout: int = 120) -> Path:
    """下载小文件（metadata / README），已存在则跳过。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return dest


def probe_remote_file(url: str, *, timeout: int = 60) -> tuple[str, int]:
    """返回 (最终 URL, 文件总字节数)；用 Range: bytes=0-0 探测。"""
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        final_url = r.geturl()
        cr = r.headers.get("Content-Range", "")  # e.g. bytes 0-0/168405889
        total = None
        if "/" in cr:
            try:
                total = int(cr.rsplit("/", 1)[1])
            except ValueError:
                total = None
        if total is None:
            cl = r.headers.get("Content-Length")
            if cl:
                total = int(cl)
    if total is None:
        raise RuntimeError(f"无法获取远程文件大小: {url}")
    return final_url, total


def parse_model_hint(video_link: str) -> str:
    """从 video link 推断来源模型（仅作参考字段，如 vidprom_pika → pika）。"""
    m = re.search(r"/http_file/([^/]+)/", video_link or "")
    if not m:
        return "unknown"
    name = m.group(1)
    return name[len("vidprom_") :] if name.startswith("vidprom_") else name


def pick_stratified(records: list[dict], n: int, seed: int) -> list[dict]:
    """按 5 维人工分总分分层抽样，保证高/中/低质量都有。"""
    rng = random.Random(seed)
    records = sorted(records, key=lambda r: (r["_total"], str(r["id"])))
    if n >= len(records):
        return records
    picked: list[dict] = []
    for i in range(n):
        lo = i * len(records) // n
        hi = (i + 1) * len(records) // n
        stratum = records[lo:hi] or [records[min(lo, len(records) - 1)]]
        picked.append(rng.choice(stratum))
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch a small VideoFeedback subset for VideoQC P1")
    ap.add_argument("--n", type=int, default=12, help="抽取视频数量（默认 12）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mirror", default="https://hf-mirror.com")
    ap.add_argument("--repo", default="TIGER-Lab/VideoFeedback")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--config", default="annotated", choices=["annotated", "real"])
    ap.add_argument("--out-dir", default="data/raw/videofeedback")
    ap.add_argument("--manifest", default="data/processed/clips.jsonl")
    args = ap.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    # 1) metadata + README（小文件）
    meta_url = f"{args.mirror}/datasets/{args.repo}/resolve/main/{args.split}/data_{args.config}.json"
    readme_url = f"{args.mirror}/datasets/{args.repo}/resolve/main/README.md"
    print(f"[fetch] metadata: {meta_url}")
    meta_path = download_file(meta_url, out_dir / f"data_{args.config}_{args.split}.json")
    download_file(readme_url, out_dir / "README.md")
    records = json.loads(meta_path.read_text(encoding="utf-8"))
    for r in records:
        r["_total"] = sum(int(r[k]) for k in SCORE_KEYS)
    print(f"[fetch] metadata records: {len(records)}")

    # 2) 远程 zip 探测 + 中央目录
    zip_url = f"{args.mirror}/datasets/{args.repo}/resolve/main/{args.split}/videos_{args.config}.zip"
    print(f"[fetch] probing zip: {zip_url}")
    t0 = time.time()
    final_url, zip_size = probe_remote_file(zip_url)
    print(f"[fetch] zip size: {zip_size / 1e6:.1f} MB (resolved in {time.time() - t0:.1f}s)")
    rf = HttpRangeFile(final_url, zip_size)
    zf = zipfile.ZipFile(rf)
    names = set(zf.namelist())
    available = [r for r in records if f"{r['id']}.mp4" in names]
    print(f"[fetch] zip entries: {len(names)}, metadata matched: {len(available)}")

    # 3) 分层抽样 + 按需解包
    picked = pick_stratified(available, args.n, args.seed)
    manifest_rows: list[dict] = []
    for i, r in enumerate(picked, 1):
        vid = str(r["id"])
        member = f"{vid}.mp4"
        dest = videos_dir / member
        if not dest.exists() or dest.stat().st_size == 0:
            t1 = time.time()
            data = zf.read(member)
            dest.write_bytes(data)
            print(f"[fetch] ({i}/{len(picked)}) {member}: {len(data) / 1e6:.2f} MB in {time.time() - t1:.1f}s")
        else:
            print(f"[fetch] ({i}/{len(picked)}) {member}: exists, skip")
        manifest_rows.append(
            {
                "clip_id": f"vf_{args.split}_{vid}",
                "video": str(dest.relative_to(ROOT)),
                "source": args.repo,
                "source_url": f"https://huggingface.co/datasets/{args.repo}",
                "license": "apache-2.0",
                "split": args.split,
                "config": args.config,
                "prompt": str(r.get("text prompt", "")).strip(),
                "source_model": parse_model_hint(str(r.get("video link", ""))),
                "video_link": r.get("video link"),
                "human_scores": {k.replace(" ", "_"): int(r[k]) for k in SCORE_KEYS},
                "human_score_sum": int(r["_total"]),
                "frame_files": r.get("images", []),
                "stage": "p1",
            }
        )

    # 4) 写 manifest 与来源记录
    manifest_path = ROOT / args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    header_comment = {
        "_note": "VideoQC P1 manifest；路径相对仓库根；数据许可 apache-2.0，仅本地评测用，视频不入库",
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(header_comment, ensure_ascii=False) + "\n")
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    prov = {
        "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": args.repo,
        "dataset_url": f"https://huggingface.co/datasets/{args.repo}",
        "license": "apache-2.0",
        "split": args.split,
        "config": args.config,
        "mirror": args.mirror,
        "zip": f"{args.split}/videos_{args.config}.zip",
        "zip_bytes": zip_size,
        "selected_n": len(manifest_rows),
        "selected_ids": [str(r["id"]) for r in picked],
        "manifest": args.manifest,
    }
    (out_dir / "_fetch_meta.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[fetch] done: {len(manifest_rows)} clips -> {manifest_path.relative_to(ROOT)}")
    print(f"[fetch] videos dir: {videos_dir.relative_to(ROOT)}")
    print(f"[fetch] score_sum range: {min(r['human_score_sum'] for r in manifest_rows)}"
          f"..{max(r['human_score_sum'] for r in manifest_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
