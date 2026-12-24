"""Best-of-N 多策略、P5 服务与 Gradio 格式化测试。"""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from videoqc.bon.select import select_by_strategy
from videoqc.serve.app import health_payload, score_payload
from videoqc.serve.gradio_app import format_report


class TestSelectByStrategy(unittest.TestCase):
    def setUp(self) -> None:
        self.cands = {
            "a": {"reward": 0.9, "clip_i": 0.2, "oracle": 3},
            "b": {"reward": 0.4, "clip_i": 0.8, "oracle": 5},
            "c": {"reward": 0.4, "clip_i": 0.5, "oracle": 1},
        }

    def test_strategies(self) -> None:
        self.assertEqual(select_by_strategy(self.cands, "reward"), "a")
        self.assertEqual(select_by_strategy(self.cands, "clip_i"), "b")
        self.assertEqual(select_by_strategy(self.cands, "oracle"), "b")
        # reward 平局 b/c → 按 id 升序选 b
        c2 = {"b": {"reward": 0.5}, "a": {"reward": 0.5}}
        self.assertEqual(select_by_strategy(c2, "reward"), "a")

    def test_random_deterministic_and_in_set(self) -> None:
        picks = {select_by_strategy(self.cands, "random", seed=7) for _ in range(20)}
        self.assertEqual(picks, {select_by_strategy(self.cands, "random", seed=7)})
        self.assertTrue(picks <= set(self.cands))
        picks2 = {select_by_strategy(self.cands, "random", seed=s) for s in range(30)}
        self.assertGreater(len(picks2), 1)

    def test_errors(self) -> None:
        with self.assertRaises(ValueError):
            select_by_strategy({}, "reward")
        with self.assertRaises(ValueError):
            select_by_strategy(self.cands, "nope")
        with self.assertRaises(KeyError):
            select_by_strategy({"a": {"clip_i": 0.5}}, "reward")


class TestServeApp(unittest.TestCase):
    def test_health_and_score_payload(self) -> None:
        h = health_payload()
        self.assertEqual(h["status"], "ok")
        self.assertIn("T1.1_frame_ssim", h["metrics"])
        self.assertIn("POST /v1/score/batch", h["endpoints"])
        with self.assertRaises(ValueError):
            score_payload({})

    def test_stdlib_http_roundtrip(self) -> None:
        """启动标准库兼容服务并真实 HTTP 调 /health（无需 fastapi）。"""
        from http.server import ThreadingHTTPServer

        from videoqc.serve.app import _make_handler

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler())
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["service"], "videoqc")
            # 404 路径
            req = urllib.request.Request(f"http://127.0.0.1:{port}/nope")
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_create_app_optional_fastapi(self) -> None:
        try:
            import fastapi  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError):
                from videoqc.serve.app import create_app

                create_app()
        else:
            from videoqc.serve.app import create_app

            app = create_app()
            self.assertIsNotNone(app)

    def test_fastapi_request_body_is_parsed(self) -> None:
        """回归：`/v1/score` 的请求体必须被识别为 body（曾因局部类注解变成字符串 → 恒 422）。"""
        try:
            import fastapi  # noqa: F401
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("未安装 fastapi/httpx")
        from videoqc.serve.app import create_app

        client = TestClient(create_app())
        # 空 body 应报 422（字段校验），但错误里必须指向 body 而非 query
        r = client.post("/v1/score", json={})
        self.assertEqual(r.status_code, 400)  # 缺 video_path → ValueError → 400
        # 真实不存在的路径 → 400（而不是 422）
        r2 = client.post("/v1/score", json={"video_path": "/nope/x.mp4", "prompt": "x"})
        self.assertEqual(r2.status_code, 400)
        # batch 同样必须解析 body
        r3 = client.post("/v1/score/batch", json={"items": [{"video_path": "/nope/x.mp4"}]})
        self.assertEqual(r3.status_code, 200)
        self.assertFalse(r3.json()["results"][0]["ok"])


class TestGradioFormat(unittest.TestCase):
    def test_format_report(self) -> None:
        rep = {
            "decision": "retry",
            "score": 0.55,
            "dimensions": {
                "T1.1_frame_ssim": {"raw": 0.91, "normalized": 0.8, "flag": None},
                "T4.2_frozen_ratio": {"raw": 0.5, "normalized": 0.0, "flag": "frozen"},
            },
            "suggested_actions": ["换模型 / 换 seed"],
            "meta": {"videoscore_mean": 2.1},
        }
        md = format_report(rep)
        self.assertIn("T1.1_frame_ssim", md)
        self.assertIn("frozen", md)
        self.assertIn("换模型 / 换 seed", md)
        self.assertIn("2.1", md)
        # 无 gradio 时 build_demo 应给出清晰 ImportError
        try:
            import gradio  # noqa: F401
        except ImportError:
            from videoqc.serve.gradio_app import build_demo

            with self.assertRaises(ImportError):
                build_demo()


if __name__ == "__main__":
    unittest.main()
