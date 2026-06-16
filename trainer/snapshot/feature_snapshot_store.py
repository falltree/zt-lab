"""
Feature Snapshot Store — V2核心模块
每日生成immutable feature snapshot，确保训练和生产使用完全相同的feature。

核心原则:
  - snapshot一旦生成，不可修改（immutable）
  - 训练和生产必须使用同一套snapshot
  - 每个snapshot包含: trade_date, symbol, feature_vector, metadata
"""
import json
from datetime import date, datetime
from typing import Optional, List, Dict
from pathlib import Path

import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("feature_snapshot_store", "trainhub")

SNAPSHOT_ROOT = PathGuard.get_project_root() / "storage" / "feature_snapshots"


class FeatureSnapshotStore:
    """
    特征快照存储：每日生成不可变的特征快照。
    训练和生产都从这里加载特征，保证一致性。
    """

    def __init__(self, root_dir: Path = None):
        self.root = Path(root_dir) if root_dir else SNAPSHOT_ROOT

    def save_snapshot(self, date_str: str, feature_df: pl.DataFrame,
                      metadata: Dict = None) -> bool:
        """
        保存每日特征快照（immutable）。
        如果已存在则跳过，不覆盖。
        """
        snapshot_dir = self.root / date_str
        data_path = snapshot_dir / "features.parquet"
        meta_path = snapshot_dir / "meta.json"

        if data_path.exists():
            logger.info(f"  Snapshot {date_str} already exists, skipping (immutable)")
            return True

        PathGuard.ensure_dir(snapshot_dir)

        # 保存特征数据
        PathGuard.write_parquet(feature_df, data_path)

        # 保存元数据
        meta = metadata or {}
        meta.update({
            "snapshot_date": date_str,
            "created_at": datetime.now().isoformat(),
            "n_rows": len(feature_df),
            "n_cols": len(feature_df.columns),
            "columns": feature_df.columns,
            "immutable": True,
        })
        PathGuard.write_bytes(meta_path, json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))

        logger.info(f"  Snapshot saved: {date_str} ({len(feature_df)} rows, {len(feature_df.columns)} cols)")
        return True

    def load_snapshot(self, date_str: str) -> Optional[pl.DataFrame]:
        """加载指定日期的特征快照。"""
        data_path = self.root / date_str / "features.parquet"
        if not data_path.exists():
            return None
        return PathGuard.read_parquet(data_path)

    def load_snapshot_range(self, start_date: str, end_date: str) -> Optional[pl.DataFrame]:
        """加载日期范围内的特征快照。"""
        dfs = []
        for d in sorted(self.list_snapshot_dates()):
            if start_date <= d <= end_date:
                df = self.load_snapshot(d)
                if df is not None:
                    dfs.append(df)

        if not dfs:
            return None

        result = pl.concat(dfs)
        logger.info(f"  Loaded snapshots {start_date}~{end_date}: {len(result):,} rows")
        return result

    def load_latest_snapshot(self) -> Optional[pl.DataFrame]:
        """加载最新日期的特征快照。"""
        dates = self.list_snapshot_dates()
        if not dates:
            return None
        return self.load_snapshot(dates[-1])

    def list_snapshot_dates(self) -> List[str]:
        """列出所有可用的快照日期。"""
        if not self.root.exists():
            return []
        dates = []
        for d in self.root.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                if (d / "features.parquet").exists():
                    dates.append(d.name)
        return sorted(dates)

    def get_snapshot_metadata(self, date_str: str) -> Optional[Dict]:
        """获取指定日期快照的元数据。"""
        meta_path = self.root / date_str / "meta.json"
        if not meta_path.exists():
            return None
        try:
            return json.loads(PathGuard.read_bytes(meta_path).decode("utf-8"))
        except Exception:
            return None

    def get_feature_schema(self, date_str: str = None) -> Optional[List[str]]:
        """获取特征schema（列名列表）。"""
        if date_str is None:
            dates = self.list_snapshot_dates()
            if not dates:
                return None
            date_str = dates[-1]

        meta = self.get_snapshot_metadata(date_str)
        if meta and "columns" in meta:
            return meta["columns"]

        df = self.load_snapshot(date_str)
        if df is not None:
            return df.columns
        return None

    def validate_consistency(self, date_str: str, expected_columns: List[str]) -> bool:
        """验证指定日期快照的特征schema是否与预期一致。"""
        schema = self.get_feature_schema(date_str)
        if schema is None:
            return False

        expected_set = set(expected_columns)
        actual_set = set(schema)

        missing = expected_set - actual_set
        extra = actual_set - expected_set

        if missing:
            logger.warning(f"  Snapshot {date_str} missing columns: {missing}")
        if extra:
            logger.info(f"  Snapshot {date_str} extra columns: {extra}")

        return len(missing) == 0

    def cleanup_old_snapshots(self, keep_days: int = 90):
        """清理超过keep_days天的旧快照。"""
        dates = self.list_snapshot_dates()
        cutoff = date.today().isoformat()  # 简化处理
        # 实际按日期比较
        removed = 0
        for d in dates:
            try:
                snapshot_date = date.fromisoformat(d)
                days_old = (date.today() - snapshot_date).days
                if days_old > keep_days:
                    snapshot_dir = self.root / d
                    # 删除parquet和meta文件
                    for f in snapshot_dir.glob("*"):
                        f.unlink()
                    snapshot_dir.rmdir()
                    removed += 1
            except ValueError:
                continue

        if removed > 0:
            logger.info(f"  Cleaned up {removed} snapshots older than {keep_days} days")
