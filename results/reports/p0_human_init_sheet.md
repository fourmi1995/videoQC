# P0 人工初判表（10 条）

> 对应文件 `data/processed/p0_human_init.jsonl`。请在每条记录中只填写 **verdict / failure_labels / note** 三个字段。

**verdict 三选一**：`usable` 可用 / `fixable` 需修 / `bad` 废片

**failure_labels 可多选**：`flicker` 闪烁 · `frozen` 冻结卡顿 · `low_quality` 画质差（糊/暗/过曝）· `subject_drift` 主体漂移变形 · `text_error` 文字错误 · `semantic_mismatch` 内容不符 prompt · `other` 其他；没问题就留空 `[]`

> 提醒：先看视频自己判断，再看 `auto_flags` 对照；`human_scores` 是数据集自带的分，仅作参考，不是你的答案。

| # | clip_id | 视频 | prompt | 人工总分 | 自动 flags | 复核重点 | verdict | failure_labels | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | `6004924.mp4` | a man fleeing a circus film Lovecraft 1900s | 7 | flicker | 低分对照：flicker（ssim 0.24 / jitter 83.7 / flicker 44.5） | | | |
| 2 | `vf_test_1002899` | `1002899.mp4` | image for concentration when studying,futuristic image | 8 | flicker, frozen | 低分 + flicker/frozen 双 flag 复核 | | | |
| 3 | `vf_test_8000234` | `8000234.mp4` | Slow, melancholic piano tune emphasizing the struggle and discomfort of wearing old shoes. | 8 | frozen | frozen 复核（human dynamic_degree=3，frozen_ratio=0.267） | | | |
| 4 | `vf_test_5000831` | `5000831.mp4` | Picture a pit in the jungle, with a frightened baby elephant inside, struggling to climb out, its eyes pleading for help. | 10 | - | 中分无 flag 对照（jitter 2.0 / sharpness 127 偏低） | | | |
| 5 | `vf_test_4000159` | `4000159.mp4` | a couple doing coition on a beach | 11 | - | 中分无 flag 对照（mean_luma 200.6 偏亮） | | | |
| 6 | `vf_test_0000037` | `0000037.mp4` | George W. Bush speaking to Walter White, Christmas, snowing, Breaking Bad, 2012 | 12 | frozen | frozen 复核（frozen_ratio=0.333，sharpness 仅 56） | | | |
| 7 | `vf_test_2000623` | `2000623.mp4` | Sniper in 1944, adjusting his scope and preparing to take a shot, 24K, AR 16:9, cinematography,  camera zoom in | 11 | frozen | frozen 复核（frozen_ratio=0.2，human dynamic_degree=3） | | | |
| 8 | `vf_test_4003452` | `4003452.mp4` | about the mystique of the cosmos, highlighting its profound significance and comparing celestial bodies to beings like ourselves | 15 | low_quality | low_quality 复核（mean_luma 9.88 很暗；human 5 维全 3） | | | |
| 9 | `vf_test_4000524` | `4000524.mp4` | a beautiful woman wearing a futuristic purple outfit catwalking at new york fashion week | 15 | - | 高分无 flag 对照 | | | |
| 10 | `vf_test_9000025` | `9000025.mp4` | a bowl and a remote | 20 | frozen | frozen 复核（human 5 维全 4；frozen_ratio=0.133） | | | |
