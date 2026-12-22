# P1 Decision v0.6 → v0.7 → v0.8 演进报告

> 数据：`p1_scores_v06.json`(60 clips) + `videoscore_all60.json` + `clips.jsonl`(human_scores)。纯本地 CPU 模拟，零 GPU。
> 目标：从「T1.2 主导权重 + 静态误 accept」演进到「T3.1 短路 + VideoScore fallback gate」。

## 1. 问题背景（v0.6 基线）

### v0.6 配置
- 权重：T1.2=10, T2.1=0.5, T1.3=0.3, T1.1=0.2, T1.4=0.1, T3.2=0.1, T3.1=0.05
- 阈值：accept ≥ 0.70, retry 0.40–0.70, reject < 0.40
- Spearman vs VideoScore mean: **+0.585**
- decision 分布：accept=37, retry=19, reject=4

### 漏判现象（低质量分析发现）
- 24 条 human bad（hs ≤ 10）中 **7 条被 accept**
- 典型：`3003801`（Earth revolving, hs=7, VS=1.96）P1 score=0.873 accept
  - T1.2=0.875（静态稳定 → warp error 极低）
  - T3.1_clip_i=0.000（CLIP 完全不对齐，但权重 0.05 被忽略）
- 4 条 reject 中 3 条不是 human bad（误杀率 75%）：`4000066` hs=13, `4000393` hs=14, `6001115` hs=12

### 根因
**T1.2 主导权重下，静态稳定画面 + 语义崩（T3.1 极低）的 clip 被误 accept**。T1.2 只测时序，不测内容。

---

## 2. v0.7：T3.1 语义短路规则

### 改动
- configs/metrics.yaml v0.6 → v0.7
- 新增：`semantic_floor_dim: T3.1_clip_i`, `semantic_floor_threshold: 0.10`, `semantic_floor_decision: reject`
- pipeline.py：weighted_total 后检查 T3.1 norm < 0.10 → 强制 reject

### 效果（60 clips 本地模拟）

| 指标 | v0.6 | v0.7 | 变化 |
|---|---:|---:|---:|
| decision 分布 | accept37/retry19/reject4 | accept35/retry19/reject6 | -2 accept / +2 reject |
| bad_h 非 accept 召回 | 17/24 | **18/24** | +1（抓到 3003801） |
| good 误杀 reject | 3 | 4 | +1（误杀 7002235 hs=11 T3.1=0.000） |
| Spearman vs VS mean | 0.585 | 0.592 | +0.007 |

### 触发的 clip
| clip | T3.1 | hs | 变化 | 说明 |
|---|---:|---:|---|---|
| `3003801` | 0.000 | 7 | accept→reject | ✅ 正确（hs=7） |
| `7002235` | 0.000 | 11 | accept→reject | ❌ 误杀（hs=11） |

### 结论
**单维度语义短路 ROI 有限**——T3.1_clip_i 信号本身不够可靠（`7002235` hs=11 T3.1=0.000 被误杀）。阈值 0.30 会误伤静态 good，收紧到 0.10 只抓极端 case。

---

## 3. v0.8：VideoScore fallback gate

### 思路
VideoScore mean ρ=+0.815 远高于 P1 任何单一指标（T1.2 最强也才 +0.605）。用 VideoScore 做 fallback gate 纠正 P1 decision。

### 改动
- configs/metrics.yaml v0.7 → v0.8
- 新增：`videoscore_bad_threshold: 1.967`, `videoscore_good_threshold: 2.474`
- pipeline.py：v0.7 短路后，再用 VideoScore mean 做二次纠正
- recompute_decision.py：同步 v0.8 逻辑

### 规则
```python
# VideoScore fallback gate (阈值来自 calibration_pack_v1 30/70 分位)
if decision == "accept" and vs_mean <= 1.967:   # VS 判 bad 但 P1 放过
    decision = "retry"
elif decision == "reject" and vs_mean >= 2.474:  # VS 判 good 但 P1 误杀
    decision = "retry"
```

### 效果（60 clips 本地模拟）

| 指标 | v0.7 | v0.8 | 变化 |
|---|---:|---:|---:|
| decision 分布 | accept35/retry19/reject6 | **accept32/retry23/reject5** | -3 accept / +4 retry / -1 reject |
| bad_h 非 accept 召回 | 18/24 | **20/24** | +2 |
| good 误杀 reject | 4 | **3** | -1 |
| binary accuracy | 0.783 | **0.800** | +0.017 |

### 触发的 clip
| clip | P1 score | VS mean | hs | 变化 | 说明 |
|---|---:|---:|---:|---|---|
| `8000454` | 0.741 | 1.614 | 8 | accept→retry | ✅ 正确（hs=8 bad） |
| `3000397` | 0.878 | 1.958 | 8 | accept→retry | ✅ 正确（hs=8 bad） |
| `3002539` | 0.720 | 1.884 | 12 | accept→retry | ⚠️ 边界（VS bad 但 human 不差） |
| `4000393` | 0.355 | 2.584 | 14 | reject→retry | ✅ 正确（hs=14 good） |

---

## 4. 演进总结

| 版本 | 核心改动 | bad 召回 | good 误杀 | accuracy |
|---|---|---:|---:|---:|
| v0.6 | T1.2 主导权重 | 17/24 | 3 | 0.767 |
| v0.7 | + T3.1 语义短路 (≤0.10) | 18/24 | 4 | 0.783 |
| v0.8 | + VideoScore fallback gate | **20/24** | **3** | **0.800** |

### 关键结论
1. **T1.2 主导权重必须配 fallback**：纯时序特征无法区分「静态但内容崩」和「静态且内容好」
2. **T3.1 语义短路只抓极端 case**：单维度不可靠，阈值 0.10 是安全选择
3. **VideoScore fallback 是最大增益**：accuracy +0.017，bad 召回 +2，误杀 -1
4. **VS 阈值边界 clip**：`3002539`（VS=1.884, hs=12）落在 bad 区间但 human 不差，属于 gold 分歧样本

### 后续
- 远程 `run_p1_report.py` 跑新视频时，pipeline 会自动读 `meta.videoscore_mean`
- 若 VideoScore 结果不可用（远程未跑），v0.8 fallback 自动跳过（vs_mean is None）
