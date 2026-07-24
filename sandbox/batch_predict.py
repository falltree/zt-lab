#!/usr/bin/env python3
"""批量重新预测所有历史日期的Top20"""
import sys
import subprocess
from pathlib import Path

# 日期列表（从旧到新）
dates = [
    "2026-05-06",
    "2026-05-07",
    "2026-05-08",
    "2026-05-11",
    "2026-05-12",
    "2026-05-13",
    "2026-05-14",
    "2026-05-15",
    "2026-05-18",
    "2026-05-19",
]

def run_prediction(date):
    print(f"\n{'='*60}")
    print(f"开始预测: {date}")
    print(f"{'='*60}")

    cmd = [sys.executable, "trainhub.py", "predict", "--date", date]
    result = subprocess.run(cmd, capture_output=False)

    return result.returncode == 0

def main():
    success_count = 0
    fail_count = 0

    for date in dates:
        if run_prediction(date):
            success_count += 1
            print(f"✓ {date} 预测成功")
        else:
            fail_count += 1
            print(f"✗ {date} 预测失败")

    print(f"\n{'='*60}")
    print(f"批量预测完成: 成功 {success_count}, 失败 {fail_count}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
