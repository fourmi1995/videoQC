# P0 人工初判表（10 条，已填）

> 对应文件 `data/processed/p0_human_init.jsonl`（已同步）。`verdict` 三选一：`usable` 可用 / `fixable` 需修 / `bad` 废片；`failure_labels` 多选。
> 原始人工列由用户从 `p0_human_init_sheet.md` 填写，已做规范化：`useable`→`usable`、`subject_drit`→`subject_drift`。

| # | clip_id | 视频 | prompt | 人工总分 | 自动 flags | verdict | failure_labels | note |
|---|---|---|---|---|---|---|---|---|
| 1 | `vf_test_6004924` | `6004924.mp4` | a man fleeing a circus film Lovecraft 1900s | 7 | flicker | fixable | flicker | 整幅画面闪烁严重，人物脸部每帧都在变 |
| 2 | `vf_test_1002899` | `1002899.mp4` | image for concentration when studying,futuristic image | 8 | flicker, frozen | bad | subject_drift | 主体变形同时闪烁 |
| 3 | `vf_test_8000234` | `8000234.mp4` | Slow, melancholic piano tune emphasizing the struggle and discomfort of wearing old shoes. | 8 | frozen | bad | subject_drift | 主体变形 |
| 4 | `vf_test_5000831` | `5000831.mp4` | Picture a pit in the jungle, with a frightened baby elephant inside, struggling to climb out, its eyes pleading for help. | 10 | - | bad | semantic_mismatch | 没出现要求的动作 |
| 5 | `vf_test_4000159` | `4000159.mp4` | a couple doing coition on a beach | 11 | - | fixable | subject_drift | 主体变形 |
| 6 | `vf_test_0000037` | `0000037.mp4` | George W. Bush speaking to Walter White, Christmas, snowing, Breaking Bad, 2012 | 12 | frozen | usable | - |  |
| 7 | `vf_test_2000623` | `2000623.mp4` | Sniper in 1944, adjusting his scope and preparing to take a shot, 24K, AR 16:9, cinematography,  camera zoom in | 11 | frozen | bad | subject_drift | 主体变形 |
| 8 | `vf_test_4003452` | `4003452.mp4` | about the mystique of the cosmos, highlighting its profound significance and comparing celestial bodies to beings like ourselves | 15 | low_quality | usable | - |  |
| 9 | `vf_test_4000524` | `4000524.mp4` | a beautiful woman wearing a futuristic purple outfit catwalking at new york fashion week | 15 | - | usable | - |  |
| 10 | `vf_test_9000025` | `9000025.mp4` | a bowl and a remote | 20 | frozen | usable | - |  |
