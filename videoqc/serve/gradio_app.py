"""Gradio demo（P5-2）：上传视频 + prompt → 分数明细 / 失败原因 / 建议动作。

Gradio 为可选依赖（`pip install 'videoqc[serve]' gradio`）；未安装时本模块仍可导入，
调用 `build_demo()` 会给出清晰的安装提示。无 Gradio 环境可用 `videoqc.serve.app` 的 HTTP 服务
或 CLI `videoqc score` 替代演示。

用法：
  python -m videoqc.serve.gradio_app --port 7860
"""

from __future__ import annotations

from typing import Any


def format_report(report: dict[str, Any]) -> str:
    """把 ClipReport dict 转成 Markdown 摘要（Gradio 输出用；纯函数，便于测试）。"""
    dims = report.get("dimensions") or {}
    lines = [
        f"**decision**: `{report.get('decision', 'unknown')}`　|　**heuristic score**: `{report.get('score')}`",
        "",
        "| 维度 | raw | normalized | flag |",
        "|---|---:|---:|---|",
    ]
    for name, d in dims.items():
        raw = d.get("raw")
        nv = d.get("normalized")
        lines.append(
            f"| {name} | {'-' if raw is None else f'{raw:.4g}'} | {'-' if nv is None else f'{nv:.3f}'} | {d.get('flag') or ''} |"
        )
    actions = report.get("suggested_actions") or []
    if actions:
        lines += ["", "**建议动作**："] + [f"- {a}" for a in actions]
    vs = (report.get("meta") or {}).get("videoscore_mean")
    if vs is not None:
        lines += ["", f"**VideoScore mean**: `{vs}`"]
    return "\n".join(lines)


def score_uploaded(video_path: str | None, prompt: str, vlm: bool = False) -> tuple[str, dict[str, Any] | None]:
    """Gradio 回调：对上传视频打分，返回 (markdown 摘要, 原始 JSON)。"""
    if not video_path:
        return "请先上传视频文件。", None
    from ..pipeline import score_video

    report = score_video(video_path, prompt=prompt or None, vlm=vlm or None).to_dict()
    return format_report(report), report


def build_demo() -> Any:
    """构建 Gradio Blocks demo；未安装 gradio 时抛 ImportError 并给出安装命令。"""
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "需要 gradio 才能启动 demo：pip install gradio；"
            "无 gradio 环境可用 `python -m videoqc.serve.app --http 8080` 或 CLI `videoqc score`"
        ) from exc

    with gr.Blocks(title="VideoQC · 视频质量闸门") as demo:
        gr.Markdown("# VideoQC · 视频生成质量评分\n上传视频并填写 prompt，得到多维分数、flag 与建议动作。")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="上传视频")
                prompt = gr.Textbox(label="Prompt", lines=2, placeholder="a cat running on grass")
                vlm = gr.Checkbox(label="启用 VLM rubric（需 GPU，较慢）", value=False)
                btn = gr.Button("打分", variant="primary")
            with gr.Column():
                md = gr.Markdown(label="报告")
                js = gr.JSON(label="原始 JSON")
        btn.click(score_uploaded, inputs=[video, prompt, vlm], outputs=[md, js])
    return demo


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
