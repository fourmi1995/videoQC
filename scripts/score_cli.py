#!/usr/bin/env python3
"""兼容入口：直接运行 `python scripts/score_cli.py ...` 等价于 `python -m videoqc ...`。

P1 实现 score 后，可在此处补充批量评分（目录遍历 + 输出 JSONL）逻辑。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from videoqc.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
