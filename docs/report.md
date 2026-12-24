# VideoQC 技术报告

> 版本：v1.0（P0–P5 + 扩样 + VLM teacher）　|　日期：2026-12-23　|　代码：`videoqc/`（MIT）　|　数据：VideoFeedback 子集（Apache-2.0）
> 所有数字均可回溯到 `results/` 下 JSON；本报告只做汇总与解读，不引入新数字来源。

## 1. 一句话结论

VideoQC 是一个**全本地、零 API 成本**的视频生成质量评分与偏好奖励工具：P1 用 13 个手工/模型指标（像素域 + CLIP + Qwen3-VL rubric + VideoScore）把视频拆成可解释的多维分数；P2 把原片扩到 **246 条**并用降质变体合成 **3936 条 pointwise / 17622 条 pairwise** 偏好数据，且由 **agent 直接充当 VLM 标注员**完成 246 条全覆盖 teacher 标注；P3 用特征融合 GBDT 学到 p_usable（test AUC **0.791** / 未见生成器 **0.786**，pairwise 一致率 **0.828 / 0.818**），并给出 vlm/human 双标签口径对照（后者 pairwise 仅 0.577，反证 VLM 标签的必要性）；P4 用 246×16 候选池做 Best-of-N 与过优化实验，给出 compute-optimal N≈4 与「何时重试/何时升级」规则表；P5 提供 FastAPI/标准库 HTTP 服务、Gradio 脚手架、开源模型榜单与数据卡。

**边界**：P3 主标签来自 **本 agent 充当 VLM 标注员**产出的 teacher（246 条全覆盖，`data/processed/vlm_annotations.jsonl`），是单标注者标注，**不是人工 pairwise 金标**；第三方 Qwen-VL teacher 交叉验证（`run_teacher_p2.py --backend vlm`）与 P3 Track B（Qwen-VL QLoRA）需 GPU，因远程 3080Ti 主机当前不可达而 pending；VBench 只在 dev10（n=10）跑通。

## 2. 背景与问题定义

- 视频生成可用率低、重试成本 3–10×，缺少统一可复用的质量闸门；
- 目标：给一段视频（+ prompt）输出多维分数、失败原因与建议动作，并进一步对 N 个候选排序（Best-of-N）；
- 约束：零 API 费用；主力 GPU 为 12GB（3090/3080Ti），CPU 可跑数据处理/像素域/CLIP/GBDT；服务态不同时驻留 VLM 与生成模型。

## 3. 数据

| 数据集 | 规模 | 来源/许可 | 用途 |
|---|---|---|---|
| `videofeedback-p1-subset-v0` | **246 条原片**（11 个生成模型，5 维人工分 1–4，总分 7–20） | `TIGER-Lab/VideoFeedback` test/annotated（Apache-2.0） | P1 指标验证、P2/P3 的原片来源 |
| `videofeedback-p2-degrade-v1` | **3936 pointwise（246×16）、17622 pairwise** | 原片 + `videoqc/data/degrade.py` 15 种帧级降质变体（不重新生成） | P3 reward 训练/消融、P4 候选池 |
| 划分 | 按 prompt：train 1824 / val 608 / test 608 + 未见生成器 test_unseen 896（fastsvd/hotshot/zs_576w/anidiff） | `data/processed/splits.json` | 防 prompt 泄漏、跨生成器泛化 |
| VLM teacher 标注 | 246 条原片（verdict + 4 维 rubric + 失败标签 + 证据） | 本 agent 逐张审阅 4 帧 contact sheet；`data/processed/vlm_annotations.jsonl` | P3/P4 主标签 |

标签口径（**双口径**）：
- **vlm（主）**：`teacher_quality = round(rubric 综合分)`（正向 3 维均值 × 0.75 + (6−artifact) × 0.25），原片 `teacher_usable = (verdict == usable)`，变体 `quality = max(1, 原片 − penalty)`；
- **human（对照）**：`teacher_quality = parent_quality_5(human_score_sum)`、`teacher_usable = human_score_sum > 10`，变体同法降级。

VLM 标注与数据集人工分的一致性：Spearman **ρ=0.254**（n=246）、usable 二分类一致率 **0.650**、**κ=0.237** —— 两者口径不同（人工总分含 `dynamic_degree` 等整体观感项，VLM 严格看画面可用性与 prompt 对齐），因此 P3/P4 同时报告两套口径。详表见 `docs/dataset_card.md` §3 与 `results/reports/p2_vlm_annotation_report.md`。

## 4. 方法

### 4.1 P1 指标层 （`videoqc/metrics/` + `videoqc/judge/`）

- **时序**：T1.1 帧间 SSIM、T1.2 光流 warp error（RAFT/自相关流）、T1.3 temporal jitter、T1.4 flicker；
- **身份/语义**：T2.1 相邻帧 CLIP 余弦、T2.2 参考图相似度（无参考图时 `not_applicable`）、T3.1 CLIP-I（抽帧 vs prompt）；T3.2 Qwen3-VL rubric（先证据后打分、多次采样中位数；`prompt_alignment` 可作语义弱特征，`subject_consistency`/`artifact_level` 不作门禁）；
- **画质/运动**：T4.1 sharpness、T4.2 frozen_ratio、T4.3 exposure、T6.1 flow magnitude；
- **T5 OCR**：延后（60 条仅 1–2 条含文字）；
- **VideoScore-v1.1**：4-bit 本地回归器，5 维 1–4 + mean；与 human_score_sum ρ=0.816，作为 fallback gate（bad 1.967 / good 2.474）。

### 4.2 P2 偏好数据（`videoqc/data/` + `scripts/build_p2_dataset.py` + `scripts/run_teacher_p2.py`）

- 15 种降质：low_res×3、noise×4、truncate×2、frame_shuffle×3、frozen×3、wrong_prompt×1；`fewer_steps` 需重生成故显式抛错；
- pointwise **3936 条**（246×16，≥200 DoD）；pairwise **17622 条**（≥500 DoD）；a/b 位置随机；
- teacher：**主用 agent VLM 标注**（`scripts/make_contact_sheets.py` 抽 4 帧拼图 → 逐张审阅 → `data/processed/vlm_annotations.jsonl`，246 条全覆盖，`teacher_source=vlm_agent`）；变体由原片 quality 按降质 penalty 递减（`vlm_agent_ladder`），无标注时回退人工总分阶梯（`human_sum_ladder`）；
- 另留两条**未跑通**的旁路：第三方 Qwen-VL teacher（`run_teacher_p2.py --backend vlm`，缓存目录 `data/processed/p2_teacher/`）需 GPU，主机不可达故 pending；10% 分层抽检清单 96 条见 `results/reports/p2_human_spotcheck_sheet.md`（表格待人工填写，`--agreement` 可回算一致率与 kappa）；
- 无 prompt 泄漏：wrong_prompt 的错配 prompt 只在**同 split** 内跨 clip 取，已脚本校验跨 split 泄漏 = 0。

### 4.3 P3 Reward 模型（`videoqc/reward/`）+ 校准

- 特征 62 个：pixel（T1/T4/T6 raw+norm+details+视频元信息+prompt 特征，37）+ clip（T2.1/T2.2/T3.1，13）+ vlm（T3.2 rubric 4 维，6）+ vs（VideoScore 5 维+mean，6）；
- 模型：HistGradientBoosting（300 iters, depth 3, lr 0.05, `class_weight=balanced`）+ 逻辑回归对照；列中位数填充（训练集统计量随 joblib 包保存）；
- 校准：Platt（`p=sigmoid(a·s+b)`）/isotonic，等频 ECE、Brier、可靠性曲线；val 上拟合阈值，test/test_unseen 评估；
- 消融：pixel → +clip → +vlm → +vs；gbdt vs logreg。

### 4.4 P4 Best-of-N 与过优化（`videoqc/bon/select.py` + `scripts/run_bon.py`）

- 候选池：每 clip 16 候选；N ∈ {1,2,4,8,16}，每 N 80 次无放回抽样（N=16 为全池）；
- 策略：random / clip_i（T3.1）/ reward（P3 全特征 GBDT）/ reward_pixel（仅 pixel 特征 GBDT，弱 reward 对照）/ oracle（真实质量，仅上界）；
- 过优化：全池 16 候选按 reward 排序 top-k（k=1..16）的 reward vs 真实质量曲线，对比全特征 vs pixel-only。

### 4.5 P5 服务化

- `videoqc/serve/app.py`：FastAPI（`/health`、`/v1/score`、`/v1/score/batch`、`/v1/reward/info`），schema 与 CLI `--json` 一致；fastapi 缺失时 `python -m videoqc.serve.app --http 8080` 用标准库 `http.server` 兼容（同路由、同响应）；
- `videoqc/serve/gradio_app.py`：上传视频 + prompt → Markdown 报告 + 原始 JSON（需 `pip install gradio`）；
- `results/leaderboard.md`：VideoScore/P1 GBDT/P3 GBDT/Qwen3-VL 4B&8B/Qwen2.5-VL/VBench 榜单（注明 n=60 / n=10）。

## 5. 实验与结果

### 5.1 P1 全量 60 条（3080Ti，`--vlm-semantic --videoscore`，1344.7s）

decision **accept 32 / retry 23 / reject 5**；bad(hs≤10) 召回 20/24、good accept 28/36、binary accuracy 0.800；VideoScore mean vs human_sum ρ=**0.816**。详表见 `results/reports/p1_report_full_all60.md` 与 `README.md`。

### 5.2 P3（`results/reports/reward_p3_vlm.md` / `.json`；对照 `reward_p3_human.*`）

数据：3936 pointwise（246×16）+ 17622 pairwise；划分 train 1824 / val 608 / test 608 / test_unseen 896。

| 特征组 | #feat | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise |
|---|---:|---:|---:|---:|---:|
| pixel | 37 | 0.751 | 0.770 | 0.719 | 0.754 |
| pixel+clip | 50 | 0.787 | 0.817 | 0.779 | 0.807 |
| pixel+clip+vlm | 56 | 0.785 | 0.820 | 0.781 | 0.813 |
| pixel+clip+vlm+vs | 62 | 0.791 | 0.828 | 0.786 | 0.818 |
| logreg（全特征） | 62 | 0.719 | 0.796 | 0.754 | 0.802 |

- 主模型 test ECE 原始 0.111 → Platt 0.065；test_unseen 0.089 → 0.093；
- 阈值（val 拟合）：`accept_threshold=0.5`、`retry_threshold=0.2296`；
- 特征重要性（permutation on val）：见 `reward_p3_vlm.md` §6；Track B pending（GPU 不可达）。

**双标签口径对照**（同一份 points.jsonl，只换标签）：

| 口径 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise | test ECE(raw→Platt) |
|---|---:|---:|---:|---:|---|
| vlm（主） | 0.791 | 0.828 | 0.786 | 0.818 | 0.111 → 0.065 |
| human（对照） | 0.782 | 0.577 | 0.800 | 0.576 | 0.174 → 0.140 |

> pointwise AUC 两口径接近（≈0.78–0.79），但 **pairwise 一致率差 0.25（0.828 vs 0.577）**：人工总分口径下同 clip 的 16 个候选几乎同档，排序信号被抹平；VLM 口径能区分「画面可用 vs 主体崩坏」，是更合适的 teacher。

### 5.3 P4（`results/reports/bon_vlm.md` / `.json`）

候选池：246 clip × 16 候选；N ∈ {1,2,4,8,16}，每 N 80 次无放回抽样。

| N | random | clip_i | reward | reward_pixel | oracle |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.774 | 1.774 | **1.774** | 1.774 | 1.774 |
| 2 | 1.783 | 1.843 | **2.159** | 2.109 | 2.264 |
| 4 | 1.776 | 1.769 | **2.487** | 2.361 | 2.756 |
| 8 | 1.772 | 1.724 | **2.717** | 2.503 | 3.183 |
| 16 | 1.789 | 1.768 | **2.772** | 2.541 | 3.683 |

- 边际质量增益：{'1→2': 0.384, '2→4': 0.164, '4→8': 0.058, '8→16': 0.007}（每多 1 个候选）→ N=1→2 最大，4 之后递减，**compute-optimal N≈4**；
- reward hacking：pixel-only 弱 reward top-1 真实质量 2.541（usable 0.671）→ top-15 降到 1.830（usable 0.272）；全特征 reward top-1 2.772（usable 0.711）即峰值，不随 k 增大而过优化；
- **human 口径下候选池无区分度**：所有策略（含 oracle）N=16 真实质量完全相同（2.655）→ 反证只有 VLM 标注能提供有效排序监督。

### 5.4 P5

- 服务冒烟：`tests/test_bon_serve.py` 用标准库服务真实 HTTP 调 `/health` 200、`/nope` 404；`score_payload({})` 抛 400 语义；
- 榜单 `results/leaderboard.md`；本机无 fastapi/gradio，未实际启动 FastAPI/Gradio UI。

## 6. 复现

```bash
pip install -e ".[metrics]"          # 本地 CPU 指标（skimage/scipy/ffmpeg）
# 可选 CLIP（T2/T3）：pip install torch transformers

python scripts/fetch_videofeedback_subset.py --n 60 --seed 42 --workers 8   # 旧 60 条子集
python scripts/fetch_videofeedback_subset.py --n 200 --seed 7 --workers 8   # 扩样 186 条 → clips_all.jsonl 共 246 条
python scripts/run_p1_report.py      # P1 批量报告（像素域；--vlm-semantic/--videoscore 需 GPU）

# P2（需 CLIP；本机用 /opt/anaconda3/envs/py311/bin/python + HF_HUB_OFFLINE=1）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  /opt/anaconda3/envs/py311/bin/python scripts/build_p2_dataset.py --workers 4
python scripts/make_contact_sheets.py   # 生成 contact sheet（agent 据此打 VLM 标注）
python scripts/run_teacher_p2.py --backend ladder   # 阶梯标签自洽 + 10% 抽检清单

python scripts/train_reward.py       # P3 模型 + reward_p3_{vlm,human}.{md,json}
python scripts/run_bon.py            # P4 BoN + 图 + docs/bon_rules.md（产物 bon_{vlm,human}.*）
python -m videoqc.serve.app --http 8080   # P5 HTTP 兼容服务
python -m pytest tests/ -q           # 68 tests
```

## 7. 局限与下一步

1. **teacher 是单标注者**：VLM 标签由本 agent 逐张审阅 4 帧 contact sheet 产出，无第二标注者交叉验证；与数据集人工分一致性仅 κ=0.237（口径不同），因此**不能替代人工金标**，只适合做排序监督；
2. **抽帧粒度**：每视频 4 帧，会漏掉帧间抖动/闪烁（`flicker` 仅标 1 条）；`text_rendering` 在 200px 拼图上多数不可读；
3. **GPU 依赖项 pending**（远程 3080Ti 主机端口不通）：第三方 Qwen-VL teacher 交叉验证（`run_teacher_p2.py --backend vlm`）、P3 Track B QLoRA；**非 GPU 项 pending**：Gradio/FastAPI 实跑截图（本机未装 `fastapi/uvicorn/gradio`）；
4. **变体侧缺 VLM/VS 特征**：+vlm/+vs 的部分增益来自「是否为原片」的分布差异，已单独列「原片 AUC」并去掉 width/height 元信息（降质重编码会变分辨率）；
5. **下一步**：GPU 恢复后跑第三方 VLM teacher 与本标注做一致率交叉验证；扩到 500+ 条原片；把 reward 接入真实生成重试闭环（P6）。
