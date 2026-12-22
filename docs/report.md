# VideoQC 技术报告

> 版本：v0.9（P0–P5 收尾）　|　日期：2026-12-22　|　代码：`videoqc/`（MIT）　|　数据：VideoFeedback 子集（Apache-2.0）
> 所有数字均可回溯到 `results/` 下 JSON；本报告只做汇总与解读，不引入新数字来源。

## 1. 一句话结论

VideoQC 是一个**全本地、零 API 成本**的视频生成质量评分与偏好奖励工具：P1 用 13 个手工/模型指标（像素域 + CLIP + Qwen3-VL rubric + VideoScore）把视频拆成可解释的多维分数；P2 用降质变体合成 960 条 pointwise / 2852 条 pairwise 偏好数据；P3 用特征融合 GBDT 学到 p_usable（test AUC **0.866** / 未见生成器 **0.827**，pairwise 一致率 **0.796 / 0.754**）；P4 用 16 候选池做 Best-of-N 与过优化实验，给出 compute-optimal N=4 与「何时重试/何时升级」规则表；P5 提供 FastAPI/标准库 HTTP 服务、Gradio 脚手架、开源模型榜单与数据卡。

**边界**：P3 标签是「人工总分阶梯 + 降质严重度」的弱监督，不是人工 pairwise 金标；P2 的 VLM teacher（Qwen-VL pointwise/pairwise）与 P3 Track B（Qwen-VL QLoRA）需 GPU，因远程 3080Ti 主机当前不可达标 pending；VBench 只在 dev10（n=10）跑通。

## 2. 背景与问题定义

- 视频生成可用率低、重试成本 3–10×，缺少统一可复用的质量闸门；
- 目标：给一段视频（+ prompt）输出多维分数、失败原因与建议动作，并进一步对 N 个候选排序（Best-of-N）；
- 约束：零 API 费用；主力 GPU 为 12GB（3090/3080Ti），CPU 可跑数据处理/像素域/CLIP/GBDT；服务态不同时驻留 VLM 与生成模型。

## 3. 数据

| 数据集 | 规模 | 来源/许可 | 用途 |
|---|---|---|---|
| `videofeedback-p1-subset-v0` | 60 条原片（10 个生成模型，5 维人工分 1–4，总分 7–20） | `TIGER-Lab/VideoFeedback` test/annotated（Apache-2.0） | P1 指标验证、P2/P3 的原片与弱标签来源 |
| `videofeedback-p2-degrade-v1` | 960 pointwise（60×16）、2852 pairwise | 原片 + `videoqc/data/degrade.py` 15 种帧级降质变体（不重新生成） | P3 reward 训练/消融、P4 候选池 |
| 划分 | 按 prompt：train 28 / val 9 / test 10 clip + 未见生成器 test_unseen 13 clip（fastsvd/hotshot/zs_576w/anidiff） | `data/processed/splits.json` | 防 prompt 泄漏、跨生成器泛化 |

标签口径：`teacher_quality = max(1, parent_quality_5(human_score_sum) - penalty)`；`teacher_usable = quality ≥ 3`；原片 penalty=0 时 `teacher_usable` 与 `human_score_sum > 10` 完全一致。详表见 `docs/dataset_card.md`。

## 4. 方法

### 4.1 P1 指标层 （`videoqc/metrics/` + `videoqc/judge/`）

- **时序**：T1.1 帧间 SSIM、T1.2 光流 warp error（RAFT/自相关流）、T1.3 temporal jitter、T1.4 flicker；
- **身份/语义**：T2.1 相邻帧 CLIP 余弦、T2.2 参考图相似度（无参考图时 `not_applicable`）、T3.1 CLIP-I（抽帧 vs prompt）；T3.2 Qwen3-VL rubric（先证据后打分、多次采样中位数；`prompt_alignment` 可作语义弱特征，`subject_consistency`/`artifact_level` 不作门禁）；
- **画质/运动**：T4.1 sharpness、T4.2 frozen_ratio、T4.3 exposure、T6.1 flow magnitude；
- **T5 OCR**：延后（60 条仅 1–2 条含文字）；
- **VideoScore-v1.1**：4-bit 本地回归器，5 维 1–4 + mean；与 human_score_sum ρ=0.816，作为 fallback gate（bad 1.967 / good 2.474）。

### 4.2 P2 偏好数据（`videoqc/data/` + `scripts/build_p2_dataset.py` + `scripts/run_teacher_p2.py`）

- 15 种降质：low_res×3、noise×4、truncate×2、frame_shuffle×3、frozen×3、wrong_prompt×1；`fewer_steps` 需重生成故显式抛错；
- pointwise 960 条（≥200 DoD）；pairwise 2852 条（原片-变体 900 + 变体间 1952，≥500 DoD）；a/b 位置随机；
- teacher：本地 CPU 后端 = 台阶弱标签（`teacher_source=human_sum_ladder`）；VLM 后端（Qwen-VL pointwise + pairwise A/B 双序中位数）已实现、缓存目录 `data/processed/p2_teacher/`，**需 GPU 未跑**；10% 分层抽检清单 96 条见 `results/reports/p2_human_spotcheck_sheet.md`（待人工填写，`--agreement` 可回算一致率与 kappa）；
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

### 5.2 P3（`results/reports/reward_p3.md` / `.json`）

| 特征组 | test AUC | test pairwise | test_unseen AUC | test_unseen pairwise | test_unseen Spearman(原片) |
|---|---:|---:|---:|---:|---:|
| pixel | 0.793 | 0.739 | 0.739 | 0.677 | 0.083 |
| pixel+clip | 0.863 | 0.764 | 0.770 | 0.757 | 0.141 |
| pixel+clip+vlm | 0.934 | 0.818 | 0.788 | 0.723 | -0.091 |
| **pixel+clip+vlm+vs** | **0.866** | **0.796** | **0.827** | **0.754** | **0.707** |
| logreg（全特征） | 0.693 | 0.737 | 0.705 | 0.773 | — |

- 主模型 test ECE 原始 0.041 → Platt 0.078（val→test 迁移下 Platt 略过拟合）；test_unseen ECE 0.048；
- 阈值（val 拟合）：`retry_threshold=0.0755`、`accept_threshold=0.5`（高置信保守）；test @ val best_threshold 0.196：precision 0.556、recall 0.667、误放率 0.055、误拒率 0.333、balanced acc 0.806；@0.5：误放率 0.021、误拒率 0.467；
- 特征重要性（permutation on val）：`T1.2_mag_std`、`T4.3_bright_ratio`、`T4.1_raw`、`T4.2_raw`、`vid_duration_s` 居前；VideoScore（`VS_FC/VS_TVA/VS_VQ/VS_mean`）与 `T2.1_adj_min`、`T3.1_min` 次之；
- Track B：pending（GPU 不可达）。

### 5.3 P4（`results/reports/bon.md` / `.json`）

| N | random quality | clip_i | reward | reward_pixel | oracle |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.368 | 1.368 | 1.368 | 1.368 | 1.368 |
| 2 | 1.380 | 1.417 | 1.589 | 1.565 | 1.653 |
| 4 | 1.387 | 1.396 | **1.780** | 1.657 | 1.947 |
| 8 | 1.376 | 1.376 | 2.068 | 1.740 | 2.265 |
| 16 | 1.267 | 1.483 | **2.500** | 1.833 | 2.683 |

- 边际质量增益：1→2 **0.221**/候选，2→4 0.096，4→8 0.072，8→16 0.054 → 建议 N≤4 默认，仅在闸门 reject 时追加；
- 弱 reward（仅 pixel）top-1 真实质量 1.833（usable 0.333）→ top-15 降到 1.403（usable 0.109）：**reward hacking**（偏爱 frozen/low_res 的「静态、低运动、高 SSIM」）；全特征 reward top-1 峰值 2.500（usable 0.567）不随 k 增大而过优化；
- 全特征 reward top-1 选出的变体分布：original 49/60，其余为 4 条 low_res_050、4 条 low_res_015、2 条 low_res_025、1 条 frozen_050；说明语义/时序特征缺失时仍会把「降质但 CLIP 不敏感」的变体误判。

### 5.4 P5

- 服务冒烟：`tests/test_bon_serve.py` 用标准库服务真实 HTTP 调 `/health` 200、`/nope` 404；`score_payload({})` 抛 400 语义；
- 榜单 `results/leaderboard.md`；本机无 fastapi/gradio，未实际启动 FastAPI/Gradio UI。

## 6. 复现

```bash
pip install -e ".[metrics]"          # 本地 CPU 指标（skimage/scipy/ffmpeg）
# 可选 CLIP（T2/T3）：pip install torch transformers

python scripts/fetch_videofeedback_subset.py --n 60 --seed 42 --workers 8
python scripts/run_p1_report.py      # P1 批量报告（像素域；--vlm-semantic/--videoscore 需 GPU）

# P2（需 CLIP；本机用 /opt/anaconda3/envs/py311/bin/python + HF_HUB_OFFLINE=1）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  /opt/anaconda3/envs/py311/bin/python scripts/build_p2_dataset.py --workers 5
python scripts/run_teacher_p2.py --backend ladder   # 弱标签自洽 + 10% 抽检清单

python scripts/train_reward.py       # P3 模型 + reward_p3.{md,json}
python scripts/run_bon.py            # P4 BoN + 图 + docs/bon_rules.md
python -m videoqc.serve.app --http 8080   # P5 HTTP 兼容服务
python -m pytest tests/ -q           # 66 tests
```

## 7. 局限与下一步

1. **标签是弱监督**：P3/P4 的 teacher 来自人工总分阶梯 + 降质严重度，非人工 pairwise 金标；10% 分层抽检清单（96 条）待人工填写；
2. **GPU 依赖项 pending**：Qwen-VL teacher（给变体补 VLM/VS 标签）、Track B QLoRA、VLM reward 策略、Gradio/FastAPI 实跑截图；
3. **样本小**：原片 60 条（test 10 / unseen 13），原片 Spearman 与 test AUC（原片）波动大；VideoScore/P1 基线也只在 n=60/n=10；
4. **特征泄漏风险**：VLM/VS 只在原片存在，+vlm/+vs 的提升部分来自分布差异；已去 width/height 元信息（降质重编码会变分辨率），并在报告中单独列「原片 AUC」；
5. **下一步**：GPU 恢复后跑 `run_teacher_p2.py --backend vlm` 与 Track B；扩标 100–200 条原片 + 人工 pairwise；把 reward 接入真实生成重试闭环（P6）。
