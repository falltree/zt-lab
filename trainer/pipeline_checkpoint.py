"""Pipeline Checkpoint - 中断后可恢复。

存储位置: storage/meta/checkpoint_{pipeline_name}.parquet

每个phase完成后保存checkpoint，中断后可跳过已完成phase。
"""
import json
from datetime import datetime
from typing import Dict, List, Optional

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("pipeline_checkpoint", "trainhub")


class PipelineCheckpoint:
    """Pipeline执行检查点，支持中断恢复。"""

    _CHECKPOINT_DIR = "storage/meta"

    @classmethod
    def get_checkpoint_path(cls, pipeline_name: str):
        from pathlib import Path
        return PathGuard.get_project_root() / cls._CHECKPOINT_DIR / f"checkpoint_{pipeline_name}.parquet"

    @classmethod
    def save(cls, pipeline_name: str, phase: str, data: Dict = None) -> None:
        """保存检查点。"""
        checkpoint_path = cls.get_checkpoint_path(pipeline_name)
        PathGuard.ensure_dir(checkpoint_path.parent)

        row = {
            "pipeline": pipeline_name,
            "phase": phase,
            "timestamp": datetime.now().isoformat(),
            "data": json.dumps(data or {}, default=str),
        }

        df = pl.DataFrame([row])
        PathGuard.write_parquet(df, checkpoint_path)
        logger.debug(f"Checkpoint saved: {pipeline_name}/{phase}")

    @classmethod
    def load(cls, pipeline_name: str) -> Optional[Dict]:
        """加载最新检查点。"""
        checkpoint_path = cls.get_checkpoint_path(pipeline_name)
        if not PathGuard.exists(checkpoint_path):
            return None
        try:
            df = PathGuard.read_parquet(checkpoint_path)
            if df.is_empty():
                return None
            row = df.row(0, named=True)
            data = row.get("data", "{}")
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except (json.JSONDecodeError, TypeError):
                    data = {}
            return {
                "pipeline": row.get("pipeline", pipeline_name),
                "phase": row.get("phase", ""),
                "timestamp": row.get("timestamp", ""),
                "data": data,
            }
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
            return None

    @classmethod
    def is_phase_completed(cls, pipeline_name: str, phase: str) -> bool:
        """检查指定phase是否已完成。"""
        checkpoint = cls.load(pipeline_name)
        if checkpoint is None:
            return False
        return checkpoint.get("phase", "") == phase

    @classmethod
    def get_completed_phase(cls, pipeline_name: str) -> Optional[str]:
        """获取最后完成的phase。"""
        checkpoint = cls.load(pipeline_name)
        if checkpoint is None:
            return None
        return checkpoint.get("phase")

    @classmethod
    def clear(cls, pipeline_name: str) -> None:
        """清除检查点（pipeline成功完成后调用）。"""
        checkpoint_path = cls.get_checkpoint_path(pipeline_name)
        if PathGuard.exists(checkpoint_path):
            import os
            os.remove(str(checkpoint_path))
            logger.debug(f"Checkpoint cleared: {pipeline_name}")

    @classmethod
    def should_skip_phase(cls, pipeline_name: str, phase: str, phase_order: List[str]) -> bool:
        """判断是否应该跳过当前phase。

        如果checkpoint记录的phase在当前phase之前（按phase_order顺序），
        则当前phase已完成，可以跳过。
        """
        completed = cls.get_completed_phase(pipeline_name)
        if completed is None:
            return False

        if completed not in phase_order or phase not in phase_order:
            return False

        completed_idx = phase_order.index(completed)
        current_idx = phase_order.index(phase)

        # 如果已完成的phase在当前phase之后或相同，则跳过
        return current_idx <= completed_idx
