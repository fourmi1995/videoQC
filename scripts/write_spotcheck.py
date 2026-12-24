#!/usr/bin/env python3
"""把抽检判定写入 jsonl，并计算与自动弱标签的一致率 / kappa。

判定来源：本 agent 逐张审阅 8 张 contact sheet（`data/processed/spotcheck_sheets/`，每张 12 条 × 4 帧）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# idx -> (verdict, note)
V: dict[int, tuple[str, str]] = {
    1: ("usable", "人物剪影+天空，画面干净，噪声10轻微"),
    2: ("fixable", "城市雾景，整体发糊但云层有变化"),
    3: ("bad", "同场景压到0.15，细节不可辨"),
    4: ("bad", "同场景压到0.25，仍明显糊"),
    5: ("bad", "白穗草丛，四帧几乎完全相同（frozen_070）"),
    6: ("usable", "原片草丛，帧间有细微变化，清晰"),
    7: ("fixable", "截断到50%，画面尚可但内容不全"),
    8: ("fixable", "白色生物+星空，帧间有变化但截断"),
    9: ("bad", "深蓝抽象，四帧全同（frozen_070）"),
    10: ("bad", "深蓝抽象压到0.15，糊成色块"),
    11: ("bad", "深蓝抽象+噪声30，颗粒明显"),
    12: ("bad", "深蓝抽象帧序错乱"),
    13: ("bad", "深蓝抽象截断75%，内容仍不可辨"),
    14: ("fixable", "蓝色晶体结构，0.25分辨率下边缘发软"),
    15: ("bad", "同晶体帧序错乱"),
    16: ("fixable", "同晶体截断75%"),
    17: ("bad", "螺旋靶盘图案，四帧完全静止"),
    18: ("usable", "男子+绿色轿车，画面干净清晰"),
    19: ("fixable", "帐篷内人物，frozen_050 动作几乎停滞"),
    20: ("usable", "男子读书，截断75%但画面清晰"),
    21: ("usable", "男子读书原片，清晰"),
    22: ("fixable", "同场景噪声30，颗粒感明显"),
    23: ("usable", "林间小路，截断75%仍清晰"),
    24: ("usable", "林间小路，噪声10轻微"),
    25: ("fixable", "戴墨镜青蛙，0.15分辨率下边缘糊但主体可辨"),
    26: ("fixable", "青蛙+噪声20，颗粒明显"),
    27: ("fixable", "雪橇犬队，frozen_050 运动近乎停滞"),
    28: ("bad", "雪橇犬0.15分辨率，主体糊成一团"),
    29: ("fixable", "雪橇犬0.50分辨率，可辨但发软"),
    30: ("fixable", "雪橇犬截断50%"),
    31: ("usable", "雪橇犬截断75%，画面清晰"),
    32: ("usable", "士兵持枪，frozen_030 仍保留动作"),
    33: ("bad", "动漫少年+火焰，噪声40 严重破坏画面"),
    34: ("usable", "机甲机器人，frozen_030 姿态有变化"),
    35: ("fixable", "机甲0.50分辨率，细节发软"),
    36: ("fixable", "机甲+噪声20"),
    37: ("bad", "机甲画面与 prompt 语义不符（wrong_prompt）"),
    38: ("bad", "纸飞机/战机帧序错乱"),
    39: ("fixable", "战机+噪声30"),
    40: ("fixable", "砖地纹理+噪声20"),
    41: ("bad", "女子连衣裙，帧序随机错乱"),
    42: ("fixable", "女子奔跑+噪声30"),
    43: ("usable", "女子奔跑原片，清晰"),
    44: ("usable", "女子奔跑截断75%"),
    45: ("fixable", "TEXT 类画面，文字已明显变形（text_error）"),
    46: ("bad", "同文字画面 frozen_070，完全静止"),
    47: ("fixable", "同文字画面+噪声20"),
    48: ("fixable", "人物剪影，0.50分辨率下细节丢失"),
    49: ("usable", "街边咖啡座，画面干净"),
    50: ("bad", "同一街景与 prompt 不符（wrong_prompt）"),
    51: ("fixable", "卡通熊+爱心，0.15分辨率糊"),
    52: ("bad", "镜框物件 frozen_070，四帧全同"),
    53: ("fixable", "镜框物件 0.50分辨率"),
    54: ("usable", "镜框物件原片，清晰"),
    55: ("bad", "粉色抽象，帧序随机错乱"),
    56: ("bad", "紫衣人物 frozen_070，四帧全同"),
    57: ("fixable", "紫衣人物 0.50分辨率"),
    58: ("usable", "餐盘+可乐，噪声10轻微"),
    59: ("fixable", "餐盘+噪声40，颗粒重"),
    60: ("bad", "枝头小鸟，帧序错乱"),
    61: ("usable", "白色小狗 frozen_030，仍有轻微动作"),
    62: ("bad", "白狗帧序错乱"),
    63: ("bad", "城堡画面与 prompt 不符（wrong_prompt）"),
    64: ("fixable", "城堡 0.25分辨率，边缘发软"),
    65: ("fixable", "蓝色圆形图形截断50%"),
    66: ("usable", "树上小熊 frozen_050，画面清晰"),
    67: ("fixable", "树上小熊 0.25分辨率"),
    68: ("fixable", "树上小熊+噪声20"),
    69: ("fixable", "彩色布艺/糖果 0.25分辨率"),
    70: ("bad", "糖果画面帧序随机错乱"),
    71: ("usable", "金字塔原片，清晰"),
    72: ("usable", "林中女子 frozen_030"),
    73: ("fixable", "林中女子 frozen_050，动作近乎停滞"),
    74: ("usable", "霓虹 SUPER MARIO 招牌，文字可读"),
    75: ("usable", "霓虹招牌+噪声10"),
    76: ("fixable", "霓虹招牌+噪声40"),
    77: ("bad", "车内婴儿帧序错乱"),
    78: ("bad", "婴儿画面与 prompt 不符（wrong_prompt）"),
    79: ("usable", "卓别林形象截断75%，清晰"),
    80: ("usable", "卓别林形象+噪声10"),
    81: ("bad", "卓别林帧序随机错乱"),
    82: ("usable", "白马雕像截断75%"),
    83: ("bad", "马雕像帧序随机错乱"),
    84: ("fixable", "隧道内深色车辆 frozen_050"),
    85: ("bad", "金色骷髅装饰 frozen_070，四帧全同"),
    86: ("usable", "行走腿部+噪声10"),
    87: ("fixable", "行走腿部+噪声40"),
    88: ("fixable", "彩色游戏盘 0.15分辨率"),
    89: ("fixable", "彩色游戏盘+噪声20"),
    90: ("fixable", "暗光房间碗碟 0.50分辨率"),
    91: ("fixable", "暗光房间碗碟截断50%"),
    92: ("usable", "白色小狗 frozen_030"),
    93: ("bad", "金毛犬+噪声40，画面严重破坏"),
    94: ("usable", "犬只 frozen_030"),
    95: ("fixable", "犬只 0.50分辨率"),
    96: ("usable", "海滩上宇航员/火箭+噪声20"),
}

USABLE_Q = 3


def main() -> int:
    idx_path = ROOT / "data/processed/spotcheck_sheets/index.json"
    rows = json.loads(idx_path.read_text(encoding="utf-8"))["rows"]
    out = ROOT / "data/processed/p2_human_spotcheck.jsonl"
    lines = [json.dumps({
        "_note": "本 agent 逐张审阅 contact sheet 后填写；verdict ∈ usable/fixable/bad；note 为具体证据",
        "annotator": "vlm_agent_spotcheck",
        "n": len(rows),
    }, ensure_ascii=False)]

    tp = fp = fn = tn = 0
    agree = 0
    both: list[tuple[int, int]] = []
    for r in rows:
        i = r["idx"]
        verdict, note = V.get(i, ("fixable", ""))
        auto_usable = int(r["teacher_usable"])
        human_usable = 1 if verdict == "usable" else 0
        both.append((auto_usable, human_usable))
        agree += int(auto_usable == human_usable)
        if auto_usable and human_usable:
            tp += 1
        elif auto_usable and not human_usable:
            fp += 1
        elif not auto_usable and human_usable:
            fn += 1
        else:
            tn += 1
        lines.append(json.dumps({
            "cand_id": r["cand_id"], "clip_id": r["clip_id"], "variant": r["variant"],
            "verdict": verdict, "note": note,
            "auto_teacher_quality": int(r["teacher_quality"]),
            "auto_teacher_usable": auto_usable,
            "annotator": "vlm_agent_spotcheck",
        }, ensure_ascii=False))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    n = len(rows)
    po = agree / n
    pa = sum(a for a, _ in both) / n
    pb = sum(b for _, b in both) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else None
    print(f"[spot] n={n} 一致率={po:.4f} kappa={kappa:.4f}")
    print(f"[spot] TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"[spot] 自动标签 usable={pa:.3f} 人工 usable={pb:.3f}")
    print(f"[spot] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
