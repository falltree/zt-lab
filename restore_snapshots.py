#!/usr/bin/env python3
"""快速恢复快照数据"""
import sys
from pathlib import Path
import shutil

sys.path.insert(0, str(Path(__file__).parent))

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("restore_snapshots", "datahub")

snapshots_path = PathGuard.get_snapshots_path()

# 需要恢复的快照列表
snapshots_to_restore = [
    "raw_20260522_045137",
    "factor_daily_20260520_025453",
    "factor_min60_20260522_045143",
    "cs_daily_20260520_025803",
    "cs_min60_20260522_045212",
]

SUPPORTED_TYPES = ["raw", "factor_daily", "factor_min60", "cs_daily", "cs_min60", "model"]


def get_target_path(data_type: str):
    if data_type == "raw":
        return PathGuard.get_raw_path()
    elif data_type == "factor_daily":
        return PathGuard.get_factor_path("daily")
    elif data_type == "factor_min60":
        return PathGuard.get_factor_path("min60")
    elif data_type == "cs_daily":
        return PathGuard.get_cs_path("daily")
    elif data_type == "cs_min60":
        return PathGuard.get_cs_path("min60")
    elif data_type == "model":
        return PathGuard.get_model_path()
    return None


for snapshot_name in snapshots_to_restore:
    snapshot_path = snapshots_path / snapshot_name
    if not snapshot_path.exists() or not snapshot_path.is_dir():
        logger.error(f"Snapshot not found: {snapshot_name}")
        continue

    data_type = ""
    meta_file = snapshot_path / "_meta.txt"
    if meta_file.exists():
        for line in meta_file.read_text(encoding='utf-8').splitlines():
            if line.startswith("type="):
                data_type = line.split("=", 1)[1].strip()
                break

    if not data_type:
        for st in SUPPORTED_TYPES:
            if snapshot_name.startswith(st + "_"):
                data_type = st
                break

    if not data_type:
        logger.error(f"Cannot determine snapshot type: {snapshot_name}")
        continue

    target_path = get_target_path(data_type)
    if not target_path:
        logger.error(f"Unknown snapshot type: {data_type}")
        continue

    logger.info(f"Restoring {snapshot_name} -> {data_type}...")

    if target_path.exists():
        logger.info(f"  Removing existing {target_path}...")
        shutil.rmtree(target_path, ignore_errors=True)

    logger.info(f"  Copying from {snapshot_path}...")
    shutil.copytree(snapshot_path, target_path, ignore=shutil.ignore_patterns('_*.txt'))

    logger.info(f"✅ Restored {snapshot_name}")

print("\n✅ All snapshots restored!")
