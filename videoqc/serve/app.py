"""VideoQC 服务（P5-1）：/health、/v1/score、/v1/score/batch。

依赖策略（12GB 约束：服务态不同时驻留 VLM 与生成模型；推理后及时释放显存）：
  - 优先 FastAPI（`pip install 'videoqc[serve]'`）：`create_app()` 返回 FastAPI app；
  - 未安装 FastAPI 时，提供标准库 `http.server` 兼容服务 `serve_stdio()`，路由与响应 schema 完全一致，
    便于在无第三方依赖的环境做冒烟测试。

请求（JSON）：
  POST /v1/score        {"video_path": "...", "prompt": "...", "vlm": false, "videoscore": false}
  POST /v1/score/batch  {"items": [{"video_path": "...", "prompt": "..."}, ...]}
  也支持 `{"video_b64": "...", "prompt": "..."}`（base64 编码的 mp4，服务端写临时文件后打分）。

响应（统一 schema，与 CLI `--json` 一致）：
  {"ok": true, "report": {...ClipReport...}, "elapsed_s": 1.2}
  /health → {"status": "ok", "version": "0.1.0", "service": "videoqc", "metrics": [...]}
"""

import base64
import json
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .. import __version__

METRIC_IDS = [
    "T1.1_frame_ssim", "T1.2_flow_warp_error", "T1.3_temporal_jitter", "T1.4_flicker",
    "T2.1_frame_frame_similarity", "T2.2_reference_similarity",
    "T3.1_clip_i", "T3.2_vlm_rubric",
    "T4.1_sharpness", "T4.2_frozen_ratio", "T4.3_exposure",
    "T5.1_ocr_cer", "T6.1_flow_magnitude",
]


def health_payload() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "videoqc",
        "version": __version__,
        "metrics": METRIC_IDS,
        "endpoints": ["GET /health", "POST /v1/score", "POST /v1/score/batch"],
    }


def _resolve_video(payload: dict[str, Any]) -> tuple[str, str | None]:
    """把请求里的 video_path / video_b64 解析成本地路径（b64 会落临时文件）。"""
    if payload.get("video_path"):
        return str(payload["video_path"]), None
    if payload.get("video_b64"):
        raw = base64.b64decode(str(payload["video_b64"]))
        fd = tempfile.NamedTemporaryFile(prefix="videoqc_", suffix=".mp4", delete=False)
        fd.write(raw)
        fd.close()
        return fd.name, fd.name
    raise ValueError("请求缺少 video_path 或 video_b64")


def score_payload(payload: dict[str, Any], *, config_path: str | None = None) -> dict[str, Any]:
    """核心打分逻辑（FastAPI 与标准库服务共用）：返回统一 JSON 响应。"""
    from ..pipeline import score_video

    t0 = time.time()
    video_path, tmp = _resolve_video(payload)
    try:
        report = score_video(
            video_path,
            prompt=payload.get("prompt"),
            config_path=config_path,
            vlm=bool(payload.get("vlm")) if payload.get("vlm") is not None else None,
            videoscore=bool(payload.get("videoscore")) if payload.get("videoscore") is not None else None,
            videoscore_mean=payload.get("videoscore_mean"),
        )
        data = report.to_dict()
    finally:
        if tmp:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass
    return {"ok": True, "report": data, "elapsed_s": round(time.time() - t0, 3)}


def score_batch_payload(payload: dict[str, Any], *, config_path: str | None = None) -> dict[str, Any]:
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("缺少 items 列表")
    t0 = time.time()
    results: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        try:
            res = score_payload(item, config_path=config_path)
            results.append({"index": i, **res})
        except Exception as exc:  # noqa: BLE001 - 批量模式单条失败不影响其他条
            results.append({"index": i, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"ok": True, "results": results, "n": len(results), "elapsed_s": round(time.time() - t0, 3)}


def _make_score_request(base: Any) -> Any:
    """构造 ScoreRequest（在调用处动态建类，字段注解直接给真实类型而非字符串）。"""

    class ScoreRequest(base):
        video_path: str | None = None
        video_b64: str | None = None
        prompt: str | None = None
        vlm: bool | None = None
        videoscore: bool | None = None
        videoscore_mean: float | None = None

    return ScoreRequest


def _make_batch_request(base: Any, item_cls: Any) -> Any:
    """构造 BatchRequest。items 用真实 list[item_cls] 而非字符串注解。"""

    class BatchRequest(base):
        items: list[item_cls]  # type: ignore[valid-type]

    return BatchRequest


def create_app() -> Any:
    """构建 FastAPI app（需要 `pip install fastapi`）。无 FastAPI 时抛 ImportError 并提示 fallback。"""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse
        from pydantic import BaseModel
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        raise ImportError(
            "需要 fastapi 才能使用 create_app()：pip install 'videoqc[serve]'；"
            "无 FastAPI 环境可改用 `python -m videoqc.serve.app --http 8080`（标准库兼容服务）"
        ) from exc

    # 注意：本文件顶部不能有 `from __future__ import annotations`——否则局部类的注解会变成
    # 字符串，FastAPI 无法解析成请求体（会把 req 当 query 参数 → 所有请求 422）。
    ScoreRequest = _make_score_request(BaseModel)
    BatchRequest = _make_batch_request(BaseModel, ScoreRequest)

    app = FastAPI(title="VideoQC", version=__version__, description="视频生成质量评分与偏好奖励服务")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return health_payload()

    @app.post("/v1/score")
    def score(req: ScoreRequest) -> JSONResponse:
        try:
            return JSONResponse(score_payload(req.model_dump()))
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.post("/v1/score/batch")
    def score_batch(req: BatchRequest) -> JSONResponse:
        try:
            return JSONResponse(score_batch_payload({"items": [i.model_dump() for i in req.items]}))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/reward/info")
    def reward_info() -> dict[str, Any]:
        """返回 P3 reward 模型与校准器信息（若已产出）。"""
        root = Path(__file__).resolve().parents[2]
        out: dict[str, Any] = {"available": False}
        meta = root / "results" / "models" / "reward_gbdt_p3_vlm.json"
        if not meta.exists():
            meta = root / "results" / "models" / "reward_gbdt_p3.json"
        cal = root / "results" / "models" / "calibrator_p3_vlm.json"
        if not cal.exists():
            cal = root / "results" / "models" / "calibrator_p3.json"
        if meta.exists():
            out["available"] = True
            out["model"] = json.loads(meta.read_text(encoding="utf-8"))
        if cal.exists():
            out["calibrator"] = json.loads(cal.read_text(encoding="utf-8"))
        return out

    return app


# ---------------------------------------------------------------- stdlib fallback server
def _make_handler():
    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        server_version = f"VideoQC/{__version__}"

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003 - 静默默认日志
            return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/health", "/healthz"):
                self._send(200, health_payload())
            else:
                self._send(404, {"ok": False, "error": f"not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"ok": False, "error": f"bad json: {exc}"})
                return
            try:
                if path == "/v1/score":
                    self._send(200, score_payload(payload))
                elif path == "/v1/score/batch":
                    self._send(200, score_batch_payload(payload))
                else:
                    self._send(404, {"ok": False, "error": f"not found: {path}"})
            except (ValueError, FileNotFoundError) as exc:
                self._send(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return Handler


def serve_http(host: str = "127.0.0.1", port: int = 8080) -> None:
    """用标准库 http.server 启动服务（无 FastAPI 时的兼容模式）。"""
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer((host, port), _make_handler())
    print(f"[videoqc] serving on http://{host}:{port}  (stdlib fallback; GET /health, POST /v1/score, POST /v1/score/batch)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="VideoQC FastAPI/stdlib 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--http", action="store_true", help="强制用标准库 http.server（即使已安装 fastapi）")
    ap.add_argument("--offline", action="store_true", default=True,
                    help="强制 HF 离线（默认开）：避免服务在无网环境下卡在 CLIP 权重下载重试")
    ap.add_argument("--allow-download", dest="offline", action="store_false",
                    help="允许服务联网下载 CLIP/模型权重")
    args = ap.parse_args()
    if args.offline:
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not args.http:
        try:
            import uvicorn

            app = create_app()
            uvicorn.run(app, host=args.host, port=args.port)
            return 0
        except ImportError:
            pass
    serve_http(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
