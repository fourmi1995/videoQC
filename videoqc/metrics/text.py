"""T5 文字渲染指标（OCR CER/WER）。

定义见 docs/metric_definitions.md §3.5。实现口径：
- 从 prompt 里抽取「期望渲染的文字」（引号内文本、`letters: xxx`、`words "xxx"` 等模式）；
- 对抽帧跑 OCR（默认系统 tesseract CLI，可用 `ocr_backend` 注入自定义识别器便于测试）；
- 逐帧算归一化编辑距离 CER，取所有帧的最小值（定义要求「取最小 CER」）；
- 全部帧都没检出文字时 CER=1.0 并记 `text_missing`。
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Callable

import numpy as np

# 引号文案必须由「要渲染文字」的线索词**紧邻引导**（如 `the words “In this temple”`），
# 否则会把描述性文案里的普通引用（如 Sora 演示稿自述 "Working with Sora..."）误判成渲染目标。
_QUOTED_CUED = re.compile(
    r"(?:words?|text|letters?|caption|slogan|saying|written|reads?|写着|文字|字幕|标题|标语)"
    r"\s*[:：,，]?\s*[“\"「『']([^”\"」』']{2,300})[”\"」』']",
    re.I,
)
# `letters: xxx` / `text: xxx` / `words: xxx` / `写着 xxx`
_LABELED = re.compile(
    r"(?:letters?|text|words?|caption|title|slogan|写着|文字|字幕|标题)\s*[:：]\s*([^\n,，。;；]{2,120})",
    re.I,
)

# tesseract 用 psm 6（统一文本块）；无文字画面它仍会吐低置信度噪声，靠 conf 过滤
MIN_CONF = 55.0


def extract_expected_text(prompt: str | None) -> str | None:
    """从 prompt 抽取期望渲染的文字；抽不到返回 None（T5.1 不适用）。

    两条口径：
    1. `letters: xxx` 这类标签式写法（语义最明确）；
    2. 由 `the words “...”` / `text "..."` / `写着“...”` 等线索词**紧邻引导**的引号文案。
    单纯的引号引用（如 Sora 演示稿自述 "Working with Sora is the first time..."）不算，
    否则会把整段叙述误当成要渲染的文字。
    """
    if not prompt or not str(prompt).strip():
        return None
    text = str(prompt)
    m = _QUOTED_CUED.search(text)
    if m:
        return m.group(1).strip()
    m = _LABELED.search(text)
    if m:
        return m.group(1).strip()
    return None


def normalize_text(s: str) -> str:
    """OCR 与参考文本的归一化：小写、去标点、压缩空白（避免标点差异污染 CER）。"""
    s = str(s or "").lower()
    s = re.sub(r"[^\w\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(a: str, b: str) -> int:
    """Levenshtein 距离（字符级）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(pred: str, ref: str) -> float:
    """CER = edit_distance / max(1, len(ref))，ref 为空时返回 1.0。"""
    ref_n = normalize_text(ref)
    pred_n = normalize_text(pred)
    if not ref_n:
        return 1.0
    return edit_distance(pred_n, ref_n) / max(1, len(ref_n))


def word_error_rate(pred: str, ref: str) -> float:
    """WER（空格分词，英文场景参考）；ref 为空返回 1.0。"""
    ref_w = normalize_text(ref).split()
    pred_w = normalize_text(pred).split()
    if not ref_w:
        return 1.0
    return edit_distance(pred_w, ref_w) / len(ref_w)


def _tesseract_ocr(image: np.ndarray, lang: str = "eng", psm: int = 6) -> tuple[str, float]:
    """用系统 tesseract 识别单张图，返回 (文本, 平均置信度 0–100)。

    用 tsv 输出取每个词的 conf：无文字画面 tesseract 仍会吐出噪声字符，
    但置信度很低，调用方据此判「未检出文字」（避免把噪声当检出）。
    """
    from PIL import Image

    binary = shutil.which("tesseract")
    if not binary:
        raise RuntimeError("需要系统 tesseract（macOS: brew install tesseract）")
    import io

    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buf, format="PNG")
    proc = subprocess.run(
        [binary, "stdin", "stdout", "-l", lang, "--psm", str(psm), "tsv"],
        input=buf.getvalue(),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract 失败: {proc.stderr.decode('utf-8', 'ignore')[:200]}")
    lines = proc.stdout.decode("utf-8", "ignore").splitlines()
    words: list[str] = []
    confs: list[float] = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        txt = parts[11].strip()
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        if not txt or conf < 0:
            continue
        words.append(txt)
        confs.append(conf)
    text = " ".join(words)
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return text, mean_conf


def ocr_cer(
    frames,
    expected_text: str,
    *,
    ocr_backend: Callable[[np.ndarray], str | tuple[str, float]] | None = None,
    lang: str = "eng",
    psm: int = 6,
    upscale: int = 2,
    min_conf: float = MIN_CONF,
) -> dict:
    """T5.1 抽帧 OCR 与期望文字的字符错误率（越小越好，0 为完全正确）。

    参数：
      frames: RGB uint8 帧序列；
      expected_text: 期望渲染的文字（通常来自 `extract_expected_text(prompt)`）；
      ocr_backend: 自定义识别器（测试注入用），签名 `(image) -> str` 或 `(image) -> (str, conf)`；
      upscale: 识别前放大倍数（小字号文字放大后 tesseract 更稳）；
      min_conf: 平均置信度阈值（0–100），低于此值视为该帧未检出文字
        （tesseract 在无文字画面会吐出低置信度噪声，靠置信度过滤）。

    返回 dict：`cer`（最小 CER）、`wer`、`per_frame`（各帧 CER）、`detected_frames`、
    `best_frame`、`text_missing`、`backend`。
    """
    from PIL import Image

    if not expected_text or not str(expected_text).strip():
        raise ValueError("ocr_cer 需要非空 expected_text")
    backend = ocr_backend or (lambda img: _tesseract_ocr(img, lang=lang, psm=psm))
    arr = list(frames)
    if not arr:
        raise ValueError("frames 为空")

    per_frame: list[float | None] = []
    preds: list[str] = []
    confs: list[float] = []
    for f in arr:
        img = np.asarray(f, dtype=np.uint8)
        if upscale and upscale > 1:
            pil = Image.fromarray(img)
            pil = pil.resize((pil.width * upscale, pil.height * upscale), Image.LANCZOS)
            img = np.asarray(pil, dtype=np.uint8)
        conf = 100.0
        try:
            out = backend(img)
            if isinstance(out, tuple):
                txt, conf = out[0], float(out[1])
            else:
                txt = out
        except Exception:  # noqa: BLE001 - 单帧 OCR 失败不中断整段
            txt = ""
        txt = txt or ""
        preds.append(txt)
        confs.append(conf)
        # 置信度不足视为未检出（tesseract 在空白画面会返回低置信度噪声串）
        ok = bool(normalize_text(txt)) and conf >= min_conf
        per_frame.append(char_error_rate(txt, expected_text) if ok else None)

    detected = [i for i, c in enumerate(per_frame) if c is not None]
    if not detected:
        return {
            "cer": 1.0,
            "wer": 1.0,
            "per_frame": per_frame,
            "detected_frames": [],
            "best_frame": None,
            "text_missing": True,
            "backend": "custom" if ocr_backend else "tesseract",
            "expected_text": expected_text,
            "pred_text": "",
            "mean_conf": round(sum(confs) / len(confs), 1) if confs else 0.0,
        }
    best = min(detected, key=lambda i: per_frame[i])
    return {
        "cer": round(float(per_frame[best]), 5),
        "wer": round(float(word_error_rate(preds[best], expected_text)), 5),
        "per_frame": per_frame,
        "detected_frames": detected,
        "best_frame": best,
        "text_missing": False,
        "backend": "custom" if ocr_backend else "tesseract",
        "expected_text": expected_text,
        "pred_text": preds[best],
        "mean_conf": round(confs[best], 1),
    }
