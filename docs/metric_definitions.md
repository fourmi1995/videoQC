# VideoQC 指标定义表（Metric Definitions）

> **版本**：v0.14 · **状态**：P1 完成（全量 **246 条**已用 `--vlm-semantic` 跑通，见 `results/reports/p1_report_all246.md`：T3.2 覆盖 246/246、VideoScore 246/246、VideoScore vs 人工总分 ρ=0.785；T5.1 OCR CER 已实现并在 2 条含文字样本上验证；**dev10 的 F1=1.0/AUC=1.0 属小样本过拟合，临时阈值不作硬门禁**）· **日期**：2026-12-25
> **适用范围**：VideoQC 的 P1–P4 全部指标、标注、reward 与报告口径以本文为准；修改需升版本号并在 §10 留痕。
> **配套文件**：`configs/metrics.yaml`（默认区间/阈值/权重）、`docs/annotation_guide.md`（标注规范）、`docs/metric_glossary.md`（IS/FID/FVD/CLIPSIM 术语与边界）、`VideoQC_项目执行方案.md`（阶段计划）。

---

## 1. 口径约定

1. **输入**：一段视频被解码为 RGB 帧序列 `f_0 … f_{T-1}`（`uint8`，形状 `(H, W, 3)`），附可选 `prompt`、`ref_image`、生成参数（`model / steps / seed / cfg`）。
2. **默认抽帧**：均匀抽取 `K = 16` 帧（`configs/metrics.yaml::frame_sampling.num_frames`）；`T < K` 时全取。帧索引 `i_j = floor(j * (T-1) / (K-1))`，`j = 0..K-1`。
3. **像素域缩放**：SSIM、光流、闪烁、清晰度、冻结帧等像素域指标统一先把帧等比缩放到**最长边 ≤ 480** 再计算（保证跨分辨率可比）；其中光流（T1.2/T6.1）默认再缩到 **`flow_max_side = 240`**（本地 CPU 档；GPU 可调 480），且最多取 `flow_max_pairs = 8` 对相邻帧（控时延）；CLIP / DINO 使用各自 processor；OCR 保持原始分辨率。
4. **评分记录**：每个维度输出 `{raw, normalized, flag, details}`：
   - `raw`：原始测量值（可能为 `None`）；
   - `normalized`：映射到 `0–1` 且**统一「越大越好」**（`lower_is_better` 做反转）；`None` 表示不适用/不可用；
   - `flag`：失败标签（见 §4.3），无失败为 `None`；
   - `details`：子统计量（如均值/最小/方差、模型版本）。
5. **缺失值**：模型缺失、输入不适用（如无文字、无参考图、无音轨）时 `raw = None`、`normalized = None`，`flag = "not_applicable"` 或 `"unavailable"`，**不参与聚合**；`require_all` 场景下出现即视为缺失。
6. **防自欺规则**：任何结论必须基于同一 evaluator、同一抽帧/缩放配置、同一数据划分；test 集只用于最终报告一次；加速/筛选带来的收益必须同时报告质量（沿用 EdgeDiff 口径）。
7. **模型版本固定**：CLIP / DINO / RAFT / OCR / VLM 的模型名与权重版本写入 `report.meta.models`，换模型即视为换口径，需要重跑并升版本号。

---

## 2. 维度总览

| ID | 维度 | 指标名 | 实现位置 | 方向 | 归一化区间（初值） | 默认 flag | 状态 |
|---|---|---|---|---|---|---|---|
| T1.1 | 时序一致性 | `frame_ssim` | `metrics/temporal.py` | 越高越好 | [0.60, 0.99] | 低于阈值→`flicker`（TBD） | ✅ P1 已实现（CPU） |
| T1.2 | 时序一致性 | `flow_warp_error` | `metrics/temporal.py` | 越低越好 | [0.00, 0.08] | >0.08→`flicker` | ✅ P1 已实现（CPU，光流 240） |
| T1.3 | 时序一致性 | `temporal_jitter` | `metrics/temporal.py` | 越低越好 | [0.00, 12.0] | 仅特征/监控（TBD） | ✅ P1 已实现（CPU） |
| T1.4 | 时序一致性 | `flicker` | `metrics/temporal.py` | 越低越好 | [0.00, 6.0] | >6.0→`flicker` | ✅ P1 已实现（CPU） |
| T2.1 | 主体一致性 | `frame_frame_similarity` | `metrics/identity.py` | 越高越好 | [0.80, 1.00] | <0.97→`subject_drift`（dev10 临时） | ✅ P1 已实现（CPU，CLIP ViT-B/32；dev10 初校准） |
| T2.2 | 主体一致性 | `reference_similarity` | `metrics/identity.py` | 越高越好 | [0.55, 0.90] | 低于阈值→`subject_drift`（TBD） | ✅ P1 已实现（CPU，需 `ref_image`；未校准） |
| T3.1 | 语义对齐 | `clip_i` | `metrics/semantic.py` | 越高越好 | [0.20, 0.38] | 不设 flag（CLIP-I 未检出 semantic_mismatch） | ✅ P1 已实现（CPU，CLIP ViT-B/32；dev10 初校准） |
| T3.2 | 语义对齐 | `vlm_rubric` | `judge/vlm_judge.py` | 越高越好 | 1–5 线性到 0–1 | `flag_below=2.5`（临时；full 60 阳性率 47.5%，不作硬门禁） | 🟡 P1 全量 246 条已跑（Qwen3-VL-4B + **8 帧 + 1 采样** + evidence-first；246/246；dev10 F1=1.0 未泛化：全量与人工对齐 ρ=0.266，需扩标校准） |
| T4.1 | 画质/伪影 | `sharpness` | `metrics/quality.py` | 越高越好 | [20, 300] | 过低→`low_quality`（TBD） | ✅ P1 已实现（CPU） |
| T4.2 | 画质/伪影 | `frozen_ratio` | `metrics/quality.py` | 越低越好 | [0.0, 0.50] | >0.50→`frozen`（P0 校准） | ✅ P1 已实现（CPU） |
| T4.3 | 画质/伪影 | `exposure` | `metrics/quality.py` | 复合 | 不归一化（flag 判定） | 过曝/欠曝→`low_quality`（P0 校准阈值） | ✅ P1 已实现（CPU） |
| T5.1 | 文字渲染 | `ocr_cer` | `metrics/text.py` | 越低越好 | [0.0, 0.20] | >0.05→`text_error` | ✅ P1 已实现（tesseract 5.5 CLI + 置信度过滤） |
| T6.1 | 运动统计（辅助） | `flow_magnitude` | `metrics/motion.py` | 仅特征 | 不归一化 | 不作为门禁 | ✅ P1 已实现（CPU） |
| T7.x | 音画同步 | —— | —— | —— | —— | MVP 不适用（静音 Wan） | 不做 |

> 标（TBD）的阈值/区间是**初始建议值**，必须用 P1 的样本分布与 P2/P3 的人工标注校准后写入 `configs/metrics.yaml`，并在 §10 记变更。

---

## 3. 各维度详细定义

### 3.1 T1 时序一致性（temporal）

**T1.1 `frame_ssim`**
- 含义：相邻帧结构相似度均值，反映画面稳定/结构不跳变。
- 公式：对缩放后的抽帧 `f_0..f_{K-1}`，`M = mean_{i=0..K-2} SSIM(f_i, f_{i+1})`（RGB，`channel_axis=-1`，`data_range=255`）。
- 方向：越高越好；`normalized = norm(M, 0.60, 0.99, higher_is_better)`。
- 备注：静态视频会接近 1，需要结合 T6 运动统计/ T3 prompt 判断是否「该动没动」。

**T1.2 `flow_warp_error`**
- 含义：用光流把上一帧 warp 到下一帧后的像素误差，检测局部撕裂/闪烁/结构漂移。
- 步骤：
  1. 先缩放到最长边 ≤ `flow_max_side`（默认 **240**，本地 CPU 档；GPU 档可调 480）；
  2. 光流后端：本地 CPU 档用 `skimage.registration.optical_flow_tvl1`（无需 torch）；GPU 档可换 **RAFT-small**。调用 `flow = OF(f_{i+1}, f_i)` 得到 backward flow `(v, u)`，满足 `f_i(y+v, x+u) ≈ f_{i+1}(y, x)`；
  3. `warped = warp(f_i, flow)`（双线性采样 `map_coordinates`）；
  4. `e_i = mean(|warped - f_{i+1}|) / 255`；
  5. 均匀取最多 `flow_max_pairs`（默认 **8**）对相邻帧求 `flow_warp_error = mean_i(e_i)`，范围 `[0, 1]`；`details.pairs` 记录实际帧对数与缩放分辨率。
- 方向：越低越好；`normalized = norm(e, 0.00, 0.08, lower_is_better)`；`flag = "flicker"` 当 `e > 0.08`（初值 TBD）。
- 局限：快速运动/遮挡/镜头切换时光流估计本身不准，可能虚高——需在报告中与运动统计一起解读；镜头切换场景单独处理（如跳切检测后分开统计）。

**T1.3 `temporal_jitter`**
- 含义：相邻帧平均绝对像素差，最朴素的稳定性度量。
- 公式：`J = mean_i mean(|f_{i+1} - f_i|)`（0–255 尺度）；不足 2 帧时为 `0.0`。
- 方向：越低越好；`normalized = norm(J, 0.00, 12.0, lower_is_better)`（初值 TBD）。
- 迁移：与 EdgeDiff `eval/metrics.py::temporal_jitter` 完全一致（已迁移到 `metrics/temporal.py`）。

**T1.4 `flicker`**
- 含义：整帧亮度闪烁。
- 公式：`L_i = mean(0.299R + 0.587G + 0.114B)`；`flicker = mean_i |L_{i+1} - L_i|`（0–255 尺度）。
- 方向：越低越好；`normalized = norm(f, 0.00, 6.0, lower_is_better)`；`flag = "flicker"` 当 `f > 6.0`（初值 TBD）。
- 备注：镜头摇移/场景切换会造成亮度自然变化，需结合光流模长判断。

### 3.2 T2 主体 / 身份一致性（identity）

**T2.1 `frame_frame_similarity`**
- 含义：帧间主体/外观是否稳定（不漂移、不换脸、不变形）。
- 步骤：
  1. 用 CLIP（默认 `openai/clip-vit-base-patch32`，可用环境变量 `VIDEOQC_CLIP_MODEL` / `LOCAL_CLIP_DIR` 覆盖）或 DINOv2-small（`VIDEOQC_DINO_MODEL`）提取抽帧图像 embedding（`feature="clip"|"dino"`，embedding L2 归一化）；
  2. 相邻帧余弦 `adj_i = cos(e_i, e_{i+1})`；
  3. 另做全对抽样（最多 32 对）计算全对均值/最小/标准差；
  4. 输出 `details = {adj_mean, adj_min, adj_std, all_mean, all_min, all_std, pairs, all_pairs_total, frames, feature, model}`，主指标取 `adj_mean`（与 EdgeDiff `frame_consistency` 对齐）；帧数 < 2 时各统计量为 `None`。
- 方向：越高越好；`normalized = norm(adj_mean, 0.80, 1.00, higher_is_better)`；`flag="subject_drift"` 当 `adj_mean < 0.97`（dev10 临时阈值）。
- 迁移：`edgediff/eval/metrics.py::frame_consistency` → 本函数（`feature="clip"`）。注意 EdgeDiff 原用 `clip-vit-large-patch14`，本实现默认 ViT-B/32，数值不可直接跨权重比较。
- **dev10 验证（n=10，2026-12-19；`results/reports/p1_t2t3_dev10.md`）**：4 条人工 `subject_drift` 的 `adj_mean` 均值 0.9634（0.9374/0.9559/0.9721/0.9884），4 条 `usable` 均值 0.9888（0.9793/0.9858/0.9948/0.9954）；AUC（越低越判 drift）= **0.875**，3/4 drift 低于所有 usable，仅 `2000623`（0.9884）与 usable 重叠。`adj_std` 也呈同方向（drift 0.009–0.040 vs usable 0.003–0.011）。`flicker` 视频 `6004924` 最低（0.8427）——帧间差异大时 T2.1 也会低，需与 T1/T6 联合解读。原区间 `[0.65, 0.95]` 会把 6/10 条截到 1.0，故改为 `[0.80, 1.00]`；阈值 0.97 不误报 usable，但漏掉 `4000159`（fixable）与 `2000623`，待 25–30 条扩标后重定。
- 局限：低运动/纯风景视频相似度天然高；需与 T6 结合；主体细粒度身份（人脸）不在 MVP 范围，可后续加 ArcFace；抽帧较少时短时变形可能落在帧间被平滑。

**T2.2 `reference_similarity`**
- 含义：画面与参考图（提供的商品/角色/主体参考）的相似度。
- 公式：`ref_emb = embed(ref_image)`；`r = mean_i cos(emb_i, ref_emb)`；无参考图返回 `None`（`flag="not_applicable"`）。
- 实现：`score_video(..., ref_image=...)` 透传；未提供 `ref_image` 时 `T2.2` 标 `not_applicable`，不参与聚合；与 T2.1 共用同一帧 embedding。
- 方向：越高越好；`normalized = norm(r, 0.55, 0.90, higher_is_better)`。**尚未校准**：VideoFeedback 60 条无参考图，待有参考图的样本（如自造参考图/角色一致性任务）验证后更新区间。

### 3.3 T3 语义对齐（semantic / judge）

**T3.1 `clip_i`**
- 含义：视频画面与 prompt 的语义相关度。
- 公式：对每个抽帧 `i` 计算 `CLIP-I(f_i, prompt)`（`clip_text_image`，图像/文本 embedding 均为 L2 归一化后的余弦），取均值；`details = {mean, min, max, std, first, frames, feature, model}`。
- 方向：越高越好；`normalized = norm(mean, 0.20, 0.38, higher_is_better)`（**依赖 CLIP 权重**，换模型必须重新校准区间）；`flag_below` 暂为 `null`。
- 迁移：`edgediff/eval/metrics.py::clip_text_image`。
- **dev10 验证（n=10，2026-12-19；`results/reports/p1_t2t3_dev10.md`）**：`semantic_mismatch` 样本 `5000831`（prompt 要求“丛林里的坑+受惊狒狒”的动作，实际“没出现要求的动作”）CLIP-I = 0.2799，升序排 **6/10**（usable 均值 0.2874、范围 0.2535–0.3673）→ **CLIP-I 未能检出该动作级语义缺失**。原因：画面主体/场景词（jungle/pit）可能已匹配，CLIP 对词袋/主体名敏感、对动作与否定关系粗粒度。故不给 T3.1 设 `flag_below`，语义对齐的细粒度判定留给 T3.2 VLM rubric。区间按观测范围（0.2535–0.3673）改为 `[0.20, 0.38]`（原 `[0.15, 0.35]` 偏窄）。

**T3.2 `vlm_rubric`**
- 含义：本地 VLM（Qwen2.5-VL-3B-Instruct 4-bit nf4，GPU）按 rubric 对视频打分，补足 CLIP 的粗粒度与词袋偏差。
- rubric 维度（见 `judge/rubric.py`）：`prompt_alignment`、`subject_consistency`、`temporal_quality`、`text_rendering`（无文字 N/A）、`artifact_level`（反向，1 无伪影～5 严重）。
- 实现：`judge/vlm_judge.py::score_frames(frames, prompt, n_samples=3, max_frames=12, evidence_first=True)`——**注意这是库层函数签名默认值**；主评估脚本的实际口径由 `configs/metrics.yaml` 的 `vlm_judge` 覆盖，**当前为 `n_samples=1` / `max_frames=8`**（核对 `p1_scores_all246.json`：246/246 条 `frames_used=8`、`n_samples=1`）。模型路径优先级 参数 > `VIDEOQC_VLM_MODEL` > 默认 `Qwen/Qwen3-VL-8B-Instruct`（兼容 Qwen2.5-VL-3B 等，显式传 model/配置即可）；均匀抽帧（max_side 480）；`n_samples>1` 时温度 0.7、分数取中位数、失败标签取严格过半；`max_new_tokens=None` 自动（evidence-first 420）；加载后进程内缓存（8B 4-bit 约占 7.1GB 显存）。
- 打分协议：T3.2 `raw = prompt_alignment`（1–5），`normalized = (raw - 1) / 4`；`details` 含全部维度分、`mean_score`、`rationale`、`model`、`model_failure_labels`。失败标签**由分数推导**（`prompt_alignment≤2→semantic_mismatch`、`subject_consistency≤2→subject_drift`、`temporal_quality≤2→flicker`、`artifact_level≥4→low_quality`、`text_rendering≤2→text_error`），以消除模型自报标签与分数的矛盾；模型原始自报保存在 `model_failure_labels`。
- 接入：`configs/metrics.yaml` v0.5 `vlm_judge`（`enabled=false` 默认关闭；`model=null→Qwen3-VL-8B`、**`n_samples=1`、`max_frames=8`**（实际生效值，非函数签名的 3/12）、`evidence_first=true`、`max_new_tokens=null`）；主评估脚本 `scripts/run_p1_report.py --vlm-semantic`、CLI `videoqc score --vlm`、`score_video(vlm=True)` 或 `VIDEOQC_ENABLE_VLM=1` 开启；`T3.2_vlm_rubric.flag_below=2.5`（raw `prompt_alignment≤2` → `semantic_mismatch`，等价 `derive_failure_labels` 的 `≤2`）；关闭时 `T3.2_vlm_rubric` 标 `unavailable`。同步 `T2.1 flag_below: 0.97→0.976`（v2 多标签 dev10 TP4/FP0）。
- **Qwen3-VL-4B dev10 复测（n=10，2026-12-20，RTX 3080 Ti；`results/reports/p1_vlm_dev10_qwen3vl4b.md`）**：同 10 条，改 `Qwen3-VL-4B-Instruct` 4-bit + 12 帧 + `n_samples=3`（温度 0.7，取中位数）+ `evidence_first=True`（先写 evidence 再打分）；10 条 407.8s（约 34–72s/条，显存约 3.6GB）。结果：① `prompt_alignment` 与数据集原始人工 `text_to_video_alignment`（1–4）**完美分层**：人工≤2 的 5 条 pa=1–1.5，人工≥3 的 5 条 pa=3–5，AUC(lower)=**1.0**；`5000831` 被正确判 pa=1 并检出 `semantic_mismatch`（evidence：“无大象、无坑、无挣扎动作”）；4 条 usable 的 pa=3–5（修复了 Qwen2.5 把 usable `0000037` 判全 1 的误杀）。② `subject_consistency` 仍弱：drift vs usable AUC=**0.625**（仅 `8000234` 判 1，其余 3 条 5）；flicker `6004924` tq=3.5 未检出。③ `artifact_level` 10/10 全给 5 分 → 推导出的 `low_quality` 全误报；1/30 个样本生成退化（重复“爱德华”）JSON 解析失败。④ 人工 `failure_labels` 是单标签主导问题；VLM 在 4 条人工标 subject_drift/flicker 的 clips 上也报了 `semantic_mismatch`，但它们原始对齐分本就 ≤2（是真实次要问题）→ 语义/主体子任务需按多标签口径评估。结论：证据式 prompt + 多采样 + 4B 对**语义对齐**已可作为特征/候选筛选；**主体一致性**仍不足待更大模型/微调/帧间差分；`flag_below` 仍暂设 null。
- **Qwen3-VL-8B dev10 复测（n=10，2026-12-20，RTX 3080 Ti；`results/reports/p1_vlm_dev10_qwen3vl8b.md`）**：同配置（12 帧 + `n_samples=3` + `evidence_first=True`），仅把模型换成 `Qwen3-VL-8B-Instruct` 4-bit（显存约 7.1GB；10 条 416.6s，约 31–85s/条；0/30 解析失败）。**主体一致性未提升反而下降**：`subject_consistency` 对 4 条 subject_drift 全给 5（AUC 0.500，低于 4B 的 0.625），但其 evidence 明确写“人物/服装/物体一致”（如 `1002899`“戴眼镜男性衬衫领带一致”、`8000234`“同一只脚穿黑鞋无变化”），说明 8B 把“主体一致”理解为身份/类别/服装不变，对低分辨率 12 帧里的面部局部变形不敏感。其他维度：`artifact_level` 恢复合理区分（8 条=1，仅 `6004924`=5 → low_quality 仅 1 条，不再是 4B 的 10/10 全误报）；flicker `6004924` 命中（tq=2，4B 漏检）；`5000831` 仍命中（pa=1，evidence 更准：“12 帧小象主体一致，但无挣扎爬出动作，表情呆萌非惊恐”）；但 `0000037` 被给 pa=1（“仅两人剪影，非 Bush/White”），对齐分层 AUC 0.84（4B 为 1.0），是更严格/世界知识更强带来的用户口径分歧。结论：**主体一致性不是单纯换更大 VLM 能解决**（T2.1 CLIP 帧间在同一标签上 AUC=0.875）；后续应把主体漂移交给 T2.1/专用帧间对比观测（并排帧、人脸裁剪、显式“类别不变但局部变形也要扣分”），8B 更适合做语义/闪烁/伪影判断或作为 T3.2 教师模型。
- **dev10 验证（n=10，2026-12-20，RTX 3080 Ti 11.6GB；`results/reports/p1_vlm_dev10.md`）**：模型加载 ~25s，10 条推理 95.4s（约 7–22s/条）。结果**未能区分**：`subject_consistency` 的 subject_drift 均值 4.0 vs usable 4.0（AUC=0.500），4 条 drift 中 3 条给 5 分；`semantic_mismatch` `5000831` 的 `prompt_alignment=5`，未检出；usable `0000037` 被给全 1（semantic_mismatch FP）；仅 flicker `6004924` 的 `temporal_quality=2` 命中。分数高度两极化（几乎只有 1 或 5），且一次 prompt 修改前后 4 条 drift 分数从 4→5 漂移。结论：工程链路已通（GPU 4-bit、抽帧、JSON 解析、标签推导、单测），但 **Qwen2.5-VL-3B 4-bit 零样本 + 8 帧不足以做门禁**；`flag_below` 暂设 `null`（dev10 上 `prompt_alignment≤2` 对 semantic_mismatch 为 0 TP/3 FP）。后续需：多次采样/自洽、改进 rubric prompt（先逐项证据再打分）、更多帧、尝试 Qwen3-VL-4B/8B（4-bit）或在 P2 做 LoRA 微调。
- 失败标签：`flicker / subject_drift / text_error / semantic_mismatch / low_quality / frozen / other`。

### 3.4 T4 画质 / 伪影（quality）

**T4.1 `sharpness`**
- 公式：缩放后灰度帧的 Laplacian 响应方差，帧均值 `S = mean_i Var(Laplacian(gray_i))`。
- 方向：越高越好；`normalized = norm(S, 20, 300, higher_is_better)`（初值 TBD，P1 用样本分布校准）；过低→`low_quality`；异常过高（噪声）记 `details` 但不直接判失败。
- 注意：sharpness 与分辨率强相关，已在 §1.3 统一缩放约定。
- **P1 观察（n=60，VideoFeedback）**：sharpness 与人工 `visual_quality` 仍呈负相关（Spearman ≈ −0.47，p<0.001）——噪声/压缩伪影会抬高 Laplacian 方差，**不可单独当质量分**，只能作特征或参考。

**T4.2 `frozen_ratio`**
- 公式：相邻帧平均绝对差 `< pixel_diff_threshold`（默认 `1.0`，0–255 尺度）的帧对占比。
- 方向：越低越好；`normalized = norm(r, 0.0, 0.50, lower_is_better)`；`flag="frozen"` 当 `r > 0.50`。
- **P0 校准（n=10 人工初判）**：原阈值 `0.10` 触发 5 条（2/3/6/7/10 号），人工无一标 `frozen`（0/5 命中），其中 1 条 0.333 仍判 `usable`；暂提至 `0.50`（仅抓严重冻结），并记下「需结合 T6 `flow_magnitude` 判断是否该动而未动」。

**T4.3 `exposure`**
- 统计：`mean_luma`（0–255）、`dark_ratio`（亮度 <16 像素占比）、`bright_ratio`（亮度 >240 像素占比）。
- 判定：`flag="low_quality"` 当 `mean_luma < 5` 或 `mean_luma > 235` 或 `bright_ratio > 0.25` 或 `dark_ratio > 0.95`（P0 校准，初值原为 20 / 0.50）。
- **P0 校准（n=10）**：`vf_test_4003452`（宇宙题材，mean_luma 9.88 / dark_ratio 0.87）人工判 `usable`、数据集 visual_quality=3 → 深色风格化画面不算低质量，故放宽「很暗」判定；过曝阈值无新证据暂不变。
- 该维度输出 `details` 字典，不直接归一化（在聚合层可选派生 `exposure_ok` 0/1 特征）。

### 3.5 T5 文字渲染（text，可选）

**T5.1 `ocr_cer`**
- 适用：仅当 prompt / 期望文案包含文字时启用；否则 `not_applicable`。
- **期望文字抽取**（`extract_expected_text`）：
  1. 线索词**紧邻引导**的引号文案，如 `the words “In this temple...”` / `text "OPEN 24H"` / `写着“开业大吉”`；
  2. 标签式写法，如 `letters: covers shrift` / `text: xxx`。
  单纯的引号引用（如 Sora 演示稿自述 `"Working with Sora is the first time..."`）**不算**，避免把叙述误判成渲染目标。
- 步骤：
  1. 在原始分辨率抽帧（默认 8 帧，最长边 720）上跑 OCR（tesseract CLI，`psm=6`，识别前放大 2×）；
  2. 取检出文字帧与期望文案做归一化编辑距离 `CER = edit_distance(pred, ref) / max(1, len(ref))`（中文按字符；英文另报 `WER`）；
  3. 视频多帧：取所有检出帧中的**最小 CER**（`details` 记录各帧 CER 与检出帧索引）；若多帧均未检出文字，`CER = 1.0`、`flag="text_error"`（记 `text_missing` 子原因）。
- **置信度过滤**：tesseract 在无文字画面会吐出低置信度噪声串（实测 `- Ws CS -` 之类），因此用 `tsv` 输出取每词 conf，平均 conf < 55 视为该帧未检出文字。没有这一层，`text_missing` 几乎永不触发。
- 方向：越低越好；`normalized = norm(cer, 0.0, 0.20, lower_is_better)`；`flag="text_error"` 当 `cer > 0.05`。
- 备注：MVP 的 OCR 沿用系统 tesseract（`brew install tesseract`）；中文场景需另装 `chi_sim` 语言包并改 `configs/metrics.yaml` 的 `ocr.lang`。

### 3.6 T6 运动统计（辅助特征，不单独门禁）

**T6.1 `flow_magnitude`**
- 从 T1.2 的同一光流计算：`mean|flow|`、`std|flow|`、`static_ratio = 占比(mean|flow| < 0.5px)`。
- 用途：解释 T1/T2 分数（静止视频相似度天然高）；作为 reward 模型特征，不参与 accept/reject 硬阈值。

### 3.7 T7 音画同步（MVP 不做）

- 当前 Wan2.1-1.3B 输出为静音视频，T7 不适用；后续接入带音轨模型时另立 `T7.1 audio_visual_sync`（口型/节奏对齐）并升 `v0.3`。

---

## 4. 聚合、校准与三档决策（P3）

### 4.1 总分 / reward 分
- **P1 阶段不产出总分**（`score = None`），只出 `raw / normalized / flag / details`；
- **P3 阶段**：以各维度 `normalized`（及少量 `details` 数值）为特征，用 LightGBM / 逻辑回归在标注数据上学习「可用概率 / 偏好分」；
- `configs/metrics.yaml::heuristic_weights` **仅用于 P1 调试**，不可写进最终结论。

### 4.2 三档决策
| 决策 | 条件（阈值由 P3 校准，写入 `configs/metrics.yaml::decision`） |
|---|---|
| `accept` | `p_usable >= accept_threshold` 且无硬否决 flag |
| `reject` | `p_usable <= retry_threshold` 或命中硬否决 flag（如 `frozen` 且 `frozen_ratio > 0.5`） |
| `retry` | 其余情况：按 §4.3 给出建议动作后重试（受重试预算约束） |

校准目标（P3 用标注数据确定）：误放率（accept 但人工判废）≤ 目标值、误拒率可控；`accept_threshold/retry_threshold` 初始为 `null`。

### 4.3 失败标签 → 建议动作
| 失败标签 | 常见原因 | 建议动作 |
|---|---|---|
| `flicker` | 采样不稳定 / 帧间漂移 / 模型能力 | 换 sampler / 提高步数 / 换模型重生成 |
| `subject_drift` | 主体不一致 / 变形 / 换脸 | 锁定参考图、换 seed、prompt 补充主体描述 |
| `semantic_mismatch` | prompt 未遵循 / 遗漏主体或动作 | 重写 prompt、换模型 |
| `text_error` | 文字错字 / 乱码 / 缺失 | 换文字能力更强的模型、重写 prompt |
| `low_quality` | 模糊 / 过曝 / 欠曝 / 伪影 | 换模型 / 重试 / 调采样参数 |
| `frozen` | 帧冻结 / 几乎不动 | 换模型 / 换 seed |
| `other` | 未归类 | 人工复核并回流标注 |

---

## 5. 抽帧与实现规范

| 项 | 约定 |
|---|---|
| 解码 | `imageio.v3`（ffmpeg 后端）；解码失败 → 报错并记录 |
| 抽帧 | 均匀 `K=16`（`frame_sampling.num_frames`）；`T<K` 全取 |
| 像素域缩放 | 最长边 ≤ 480（`frame_sampling.max_side_for_flow`；SSIM/flow/flicker/sharpness/frozen 统一用缩放后帧） |
| CLIP / DINO | 使用各自 `AutoImageProcessor`；embedding L2 归一化 |
| OCR | 原始分辨率 |
| 输出 | 每个维度 `DimensionScore`，整片 `ClipReport`（`videoqc/schema.py`） |
| JSON schema 版本 | `SCHEMA_VERSION`（`videoqc/schema.py`，当前 `0.1`） |

---

## 6. 与 EdgeDiff 指标的迁移映射

| EdgeDiff（`edgediff/eval/metrics.py`） | VideoQC 去向 | 说明 |
|---|---|---|
| `temporal_jitter(frames)` | `metrics/temporal.py::temporal_jitter`（T1.3） | 直接迁移，口径一致（0–255 相邻帧像素差均值） |
| `frame_consistency(frames)` | `metrics/identity.py::frame_frame_similarity(feature="clip")`（T2.1） | 相邻帧 CLIP 余弦均值；扩展 min/std、支持 DINO |
| `clip_text_image(image, text)` | `metrics/semantic.py::clip_i_frames(frames, text)`（T3.1） | 从单图扩展到抽帧均值/min/std；同时算首帧值 |
| `clip_image_features(images)` | `metrics/identity.py` 内部复用 | 批量 CLIP 图像特征 |
| `pair_quality / pair_video_quality` | 归为**离线对比工具**（E1/E2 等） | 与基线成对比较（LPIPS/SSIM/PSNR），不属于绝对质量门禁 |
| `video_quality` | 拆分为 T1/T2/T3 维度 | 单视频绝对质量，不再依赖基线 |
| 新增（EdgeDiff 无） | `flow_warp_error`、`flicker`、`sharpness`、`frozen_ratio`、`exposure`、`ocr_cer`、`flow_magnitude`、VLM rubric、`reference_similarity` | 门禁所需的新维度 |

**注意**：EdgeDiff 的 `frame_consistency` 使用 `/model/HuggingFace/openai/clip-vit-large-patch14`；本仓库默认 `openai/clip-vit-base-patch32`（CPU 友好，权重约 605MB），可用环境变量 `VIDEOQC_CLIP_MODEL` 或 `LOCAL_CLIP_DIR` 指定模型名/本地目录，并写入 `report.meta.models.clip`；不同 CLIP 权重不可直接比值，换权重需重新校准 T2.1/T3.1 区间。

---

## 7. 指标验证协议

1. **人工抽检**：对 benchmark 的 10%（且 ≥ 20 条）人工标注每维度 pass/fail 与总体三档；记录自动与人工一致率（目标一致率 ≥ 0.8 后才采信该阈值，TBD）。
2. **与总体判断对齐**：自动 reward 分 vs 人工「可用」的 **AUC**、**pairwise 一致率**；与人工连续偏好的 **Spearman / Kendall**；概率校准度 **ECE**（P3）。
3. **稳定性**：同一视频重复计算（不同抽帧起点 / 不同 judge 采样）的方差写入报告；VLM judge 至少多次采样取中位数。
4. **slice 分析**：按 prompt 类别（人物/动作/文字/多主体）报告指标；避免单一均值掩盖短板。
5. **报告必须注明**：数据集版本、样本量、模型版本、抽帧/缩放配置、是否 smoke。

---

## 8. 边界情况与已知局限

- **光流**：快速运动、遮挡、镜头切换会导致 warp error 虚高；需结合运动统计与镜头切换检测解读。
- **CLIP-I**：数值依赖 CLIP 权重与文本长度，跨模型权重不可直接比；只能在同一 evaluator 内比较。
- **静态视频**：T2/T1 高分不代表好——必须结合 T6 运动统计与 prompt（是否要求运动）。
- **清晰度**：受分辨率、压缩、噪声影响；已在 §1.3 统一缩放，但仍建议以分布/阈值判定。
- **OCR**：仅适用于含文字 prompt；艺术字体/小字/遮挡识别会漏检，CER 需配合 `text_missing` 子原因。
- **VLM judge**：存在位置偏差、长度偏差、评分漂移；用 rubric、随机顺序、多次采样、人工抽检缓解。
- **不纳入在线门禁**：FID / VBench 全套 / 美学模型（CLIP aesthetic）/ 人脸身份（ArcFace）——可作离线评测或后续扩展。IS / FID / FVD / CLIPSIM 等常用语料级指标的定义、公式与口径边界见 [`metric_glossary.md`](metric_glossary.md)。
- **音画同步**：MVP 不做（静音视频）。

---

## 9. 待定项（TBD）与 P1 校准清单

- [ ] T1.1 / T1.2 / T1.3 / T1.4 的归一化区间与 flag 阈值：用 ≥100 条样本（已有视频 + 公开数据）的 P5/P95 分布校准；
- [ ] T2.1 / T2.2 区间与阈值：T2.1 dev10 临时 `[0.80, 1.00]` / `flag_below=0.97`，待扩标 25–30 条并按静态/运动视频分组确认；T2.2 待参考图样本校准；
- [ ] T3.1 CLIP-I 区间：已按 dev10（CLIP ViT-B/32）改为 `[0.20, 0.38]`，仍待扩标确认；`semantic_mismatch` 细粒度判定待 T3.2 VLM rubric；
- [ ] T4.1 / T4.2 / T4.3 阈值：用样本分布 + 人工抽检校准；
- [ ] T5.1 CER 阈值：含文字样本校准；
- [ ] VLM rubric 的多次采样次数与温度；
- [ ] P3：`decision.accept_threshold / retry_threshold` 与 `heuristic_weights` 替换为学习权重。

---

## 10. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v0.14 | 2026-12-25 | **T5.1 OCR CER 实现**（`metrics/text.py`）：系统 tesseract 5.5 CLI（`psm=6`、识别前 2× 放大）+ tsv 置信度过滤（mean conf<55 视为该帧未检出，否则无文字画面会吐出 `- Ws CS -` 这类噪声串）；期望文字抽取改为「线索词紧邻引导的引号文案 + `letters: xxx` 标签式」，避免把 Sora 演示稿里的普通引用误判成渲染目标；`pipeline.py` 接入并在无文字线索时标 `not_applicable`；`configs/metrics.yaml` 新增 `ocr.lang/psm/upscale`；新增 `scripts/patch_p1_ocr.py` 补全量、`tests/test_text_ocr.py`（17）+ `tests/test_ocr_pipeline.py`（4）。全量 246 条仅 2 条适用：`vf_test_0006570` CER=1.0（logo 无任何文字）、`vf_test_2000380` CER=0.9597（碑文未渲染，人工看图确认画面无字），均判 `text_error` |
| v0.1 | 2026-12-19 | 初版：定义 T1–T7 维度、归一化、迁移映射、验证协议；阈值标 TBD，待 P1 校准 |
| v0.2 | 2026-12-19 | P1 实现状态更新：T1/T4/T6 的 CPU 像素域指标已实现并跑通 12 条 VideoFeedback；光流分辨率/帧对数配置化（flow_max_side=240，flow_max_pairs=8）；补充 sharpness 负相关观察；T2/T3/T5 待 GPU/模型 |
| v0.3 | 2026-12-19 | 扩到 60 条重跑：时序指标与人工 `temporal_consistency` 方向全部符合且显著（flow_err −0.56、jitter −0.53、flicker −0.45、ssim +0.44，p<0.001）；`temporal_jitter` 与 `dynamic_degree` 正相关（+0.44）；sharpness 仍负相关（−0.47）；`frozen_ratio>0.10` 触发 21/60，阈值偏敏感待校准 |
| v0.4 | 2026-12-19 | P0 人工初判 10 条完成（`results/reports/p0_human_init_summary.md`）：verdict usable 4 / fixable 2 / bad 4；人工失败标签 subject_drift 4、flicker 1（1 条 note 同时提到闪烁）、semantic_mismatch 1。自动规则对照：`frozen` 5/5 误报 → `frozen_ratio` 阈值 0.10→0.50（区间 [0, 0.50]）；`exposure` 1/1 误报（4003452 暗场宇宙视频判 usable）→ 放宽为 `mean_luma<5` 或 `dark_ratio>0.95`；`flicker` 阈值 6.0 保留；subject_drift/semantic_mismatch 无自动规则覆盖（FN 4/1）→ T2/T3 列为 GPU 补齐最高优先；当前 T1/T4 flag 仅作参考，不作门禁。重跑 60 条新 flag 分布：flicker 9（不变）、frozen 21→1、low_quality 2→0 |
| v0.5 | 2026-12-19 | 实现 T2.1 / T2.2 / T3.1（`metrics/encoders.py` 懒加载 CLIP，`metrics/identity.py`、`metrics/semantic.py`；默认 `openai/clip-vit-base-patch32`，可环境变量覆盖）并接入 `pipeline.py`（T2.1/T3.1 共用一次图像前向；缺 torch/权重自动降级 `unavailable`）；新增 `tests/test_identity_semantic.py`（29 tests 全通过）与 `scripts/run_t2t3_dev.py`。dev10 验证（`results/reports/p1_t2t3_dev10.{md,json}`）：T2.1 区分 subject_drift vs usable AUC=0.875（均值 0.9634 vs 0.9888，3/4 全分离，`2000623` 重叠）→ 区间 `[0.80,1.00]`、`flag_below=0.97`（临时）；T3.1 semantic_mismatch `5000831` 0.2799 排 6/10，**CLIP-I 未检出动作级语义缺失** → 不设 flag，区间按观测改 `[0.20,0.38]`，语义细粒度留待 T3.2 VLM rubric；T2.2 已实现但无参考图样本，区间仍未校准 |
| v0.13 | 2026-12-20 | **全量 60 条 `--vlm-semantic` 主评估完成**（3080Ti，2449.3s≈40.8min；`results/reports/p1_report.md/.json`）：覆盖 59/60（`vf_test_7003885` 无 prompt；T2.2 全量无参考图）；`prompt_alignment` 分布 1:18、2:10、3:7、4:2、5:22；T3.2 semantic_mismatch **28/59（47.5%）**，VLM 标签 semantic 28 / low_quality 6 / text_error 5 / flicker 3 / subject_drift 2；与人工 `text_to_video_alignment` Spearman **ρ=0.266**（p=0.042）；误判：semantic flag 且人工 align≥3 **12 条**，未 flag 且 align≤2 **8 条** → **dev10 P/R/F1=1.0 属 n=10 过拟合，阈值 2.5 不作硬门禁**；T2.1 subject_drift flag **24/60（40%）**（与人工 temporal_consistency ρ=0.605、visual_quality 0.479、alignment 0.135；阈值 0.976 全量偏激进，作连续特征/待校准）；T1.4 flicker 7 + T1.2 flicker 2 =9、frozen 1（6004924）、low_quality 0；39/60 至少 1 flag；`run_p1_report.py` 增 `--reanalyze-only` 与全量分析章节/6 项扩展相关性 |
| v0.12 | 2026-12-20 | **Qwen3-VL-8B 语义检测合并进主评估 + 阈值配置 v0.5**：`vlm_judge.py` 默认模型改 `Qwen/Qwen3-VL-8B-Instruct`，`score_frames` 默认 12 帧/n_samples=3/evidence_first=True/max_new_tokens 自动，返回 `semantic_mismatch`；`pipeline.py` 按 `vlm_judge` 配置传参并透传 T3.2；`scripts/run_p1_report.py` 新 `--vlm-semantic`（主评估报告新增 vlm_pa/vlm_labels 列与 `vlm_semantic` 汇总）、CLI 新 `--vlm`；`configs/metrics.yaml` v0.5：`T3.2_vlm_rubric.flag_below=2.5`（raw prompt_alignment≤2→semantic_mismatch）、`T2.1.flag_below 0.97→0.976`（v2 多标签 dev10 TP4/FP0）、`vlm_judge` 默认 `n_samples=3,max_frames=12,evidence_first=true,max_new_tokens=null`；`vlm_judge.enabled` 仍默认 false；tests 40 通过 |
| v0.11 | 2026-12-20 | **按 v2 多标签口径重算 dev10 指标**（`scripts/eval_multilabel_v2.py` → `results/reports/p1_multilabel_v2_eval.{md,json}`；用户已确认 `2000623=usable`、`6004924/4000159=bad`、`0000037=usable`）：T2.1 对 union subject_drift（4 正/6 负）**AUC=1.0**（raw 正 0.8427–0.9721 vs 负 0.9793–0.9965；阈值 0.97 为 TP3/FN1，候选 0.976 为 TP4/FP0）；T3.1 union AUC=0.542（仍无效）；VLM 语义标签：Qwen3-8B **P/R/F1=1.0/1.0/1.0**（6/6）、Qwen3-4B 1.0/0.833/0.909、Qwen2.5-3B 1.0/0.5/0.667；subject_drift 标签仍弱（F1 最高 2.5B 0.572；分数 AUC 4B 0.75、8B 0.625）；flicker 分数 AUC 4B/8B=1.0；artifact_level 口径仍差（4B 全标 low_quality F1 0.462）；text_error 4B/8B 在 `6004924` 水印误报。旧 v1 报告保留但以本口径为准 |
| v0.10 | 2026-12-20 | **P0 10 条按 v2 结合真实 mp4 抽帧复评完成**（`assistant_frame_review`，待人工确认/二标）：verdict usable 4→5、fixable 2→0、bad 4→5（`6004924`/`4000159` fixable→bad，`2000623` bad→usable 暂定）；primary：subject_drift 3、flicker 1、semantic_mismatch 2；secondary：semantic_mismatch 4、low_quality 3、flicker 1、subject_drift 1；`rubric_scores/evidence/time_ranges` 已填，`failure_labels`=primary；明细见 `results/reports/p0_human_init_v2_sheet.md` 与 `p0_human_init_summary.md §7`。历史 `p1_vlm_dev10*` 标签级对照仍按 v1，需按 v2 重算 |
| v0.9 | 2026-12-20 | **标注 schema v2.0（多标签+证据）**：`docs/annotation_guide.md` v2.0 重写（primary/secondary/candidate、证据字段、1–5 rubric 与 VLM 同尺、双标/IAA/仲裁流程）；`data/processed/p0_human_init.jsonl` 迁移（primary=原 failure_labels；secondary 由 v1 备注 + 原始 `text_to_video_alignment≤2` 规则推导并标 provenance；`rubric_scores=null` 待复评；新增 `review_questions`）；评估口径补充：VLM `semantic_mismatch` 等需同时报 primary-only 与 union(`primary∪secondary`)，并与原始 `text_to_video_alignment` 对照，避免单标签把真实次要问题误算 FP（v0.7–v0.8 的 Qwen3 对齐 AUC 仍有效，但单标签 FP 数需按多标签口径重解） |
| v0.8 | 2026-12-20 | T3.2 用 Qwen3-VL-8B-Instruct 4-bit（12 帧 + n_samples=3 + evidence-first）在 dev10 复测（`results/reports/p1_vlm_dev10_qwen3vl8b.{md,json}`，416.6s，显存 7.1GB，0/30 解析失败）：subject_consistency 4/4 drift 全给 5、AUC 0.500（低于 4B 0.625）；artifact_level 恢复区分（仅 `6004924`=5）、flicker 命中、`5000831` 命中且 evidence 更准确、`0000037` 被严格判 pa=1（对齐 AUC 0.84）。结论：主体一致性不能靠单纯换更大 VLM，应交回 T2.1/专用帧间对比；8B 适合语义/闪烁/伪影与教师模型 |
| v0.7 | 2026-12-20 | T3.2 增 `evidence_first` 证据式 prompt、Qwen3-VL-4B 支持与 `scripts/run_vlm_dev.py` 的 `--model/--n-samples/--frames/--evidence-first` 参数；用 Qwen3-VL-4B 4-bit + 12 帧 + n_samples=3 + evidence-first 在 dev10 复测（`results/reports/p1_vlm_dev10_qwen3vl4b.{md,json}`，407.8s）：`prompt_alignment` 与数据集原始 `text_to_video_alignment` 分层 AUC=1.0（人工≤2：pa 1–1.5；≥3：pa 3–5），`5000831` 检出 semantic_mismatch，usable 无误杀；`subject_consistency` AUC 0.5→0.625 仍弱；flicker 未检出；`artifact_level` 全 5 饱和致 low_quality 全误报；1/30 样本退化解析失败。`flag_below` 保持 null；结论修正：语义对齐子任务可用作特征，主体一致性仍不足 |
| v0.6 | 2026-12-20 | T3.2 实现并接入：`judge/vlm_judge.py::score_frames`（Qwen2.5-VL-3B-Instruct 4-bit nf4，4-bit 占 ~2.25GB 显存；8 帧；JSON 解析+标签由分数推导）、`pipeline.py` 可选接入（`vlm_judge.enabled=false` 默认关闭，`vlm=True`/`VIDEOQC_ENABLE_VLM=1` 开启）、`scripts/run_vlm_dev.py`、`tests/test_vlm_judge.py`；配置 v0.4 增 T3.2（`norm=[1,5]`、`flag_below=null`）。在 3080Ti 上跑 dev10（`results/reports/p1_vlm_dev10.{md,json}`，10 条 95.4s）：subject_consistency drift vs usable AUC=0.500；semantic_mismatch `5000831` 未检出（pa=5）；usable `0000037` 被误判全 1；仅 flicker `6004924` tq=2 命中。结论：工程链路可用，但 3B 4-bit 零样本 8 帧区分度不足，不作门禁；待多次采样/prompt 改进/更多帧/Qwen3-VL-4B·8B 或 LoRA（P2） |
| v0.7 | 2026-12-20 | 新增 `docs/metric_glossary.md`：IS / FID / FVD / CLIPSIM 的定义、公式、常见坑与「语料级 vs 实例级」口径边界；§8 增加指向该文；未改动任何指标口径、阈值或配置 |
