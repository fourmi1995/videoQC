"""FastAPI 服务（P5-1）：/health、/v1/score、/v1/score/batch。

12GB 约束：服务态不同时驻留 VLM 与生成模型；推理后及时释放显存。
"""

from __future__ import annotations

from typing import Any


def create_app() -> Any:
    """构建 FastAPI app；TODO(P5-1) 实现。"""
    raise NotImplementedError("TODO(P5-1): FastAPI app（/health, /v1/score, /v1/score/batch）")
