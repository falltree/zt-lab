"""
Label Store - 独立的标签存储层
按蓝图设计，Label Store应该：
1. 独立存储标签数据
2. 支持每日增量追加
3. 只包含标签列，不包含行情列
4. 按年/月分块存储
"""

import polars as pl
from pathlib import Path
from typing import List, Optional
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("label_store", "trainhub")


class LabelStore:
    """独立的标签存储层"""
    
    LABEL_ROOT = PathGuard.get_project_root() / "storage" / "labels"
    
    # 标签列前缀
    LABEL_PREFIXES = ["excess_return", "rank_", "rank_bin", "persist_", "future_return"]
    
    def __init__(self, root: Optional[Path] = None):
        self.root = root or self.LABEL_ROOT
        self.manifest_path = self.root / "manifest.parquet"
        self._manifest: Optional[pl.DataFrame] = None
    
    def ensure_dir(self):
        """确保存储目录存在"""
        for subdir in ["daily", "min60"]:
            dir_path = self.root / subdir
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def get_manifest(self) -> Optional[pl.DataFrame]:
        """获取标签清单"""
        if self._manifest is None:
            if self.manifest_path.exists():
                self._manifest = pl.read_parquet(self.manifest_path)
        return self._manifest
    
    def update_manifest(self, freq: str, year: int, month: int, row_count: int, label_count: int):
        """更新标签清单"""
        from datetime import datetime
        new_row = pl.DataFrame({
            "freq": [freq],
            "year": [year],
            "month": [month],
            "row_count": [row_count],
            "label_count": [label_count],
            "updated_at": [datetime.now()]
        })
        
        if self._manifest is None:
            self._manifest = new_row
        else:
            # 更新或追加
            mask = (self._manifest["freq"] == freq) & (self._manifest["year"] == year) & (self._manifest["month"] == month)
            if mask.any():
                self._manifest = self._manifest.filter(~mask)
            self._manifest = pl.concat([self._manifest, new_row])
        
        # 保存manifest
        self._manifest.write_parquet(self.manifest_path)
    
    def save_labels(self, df: pl.DataFrame, freq: str = "daily"):
        """
        保存标签数据到存储
        
        Args:
            df: 包含标签数据的DataFrame，必须包含symbol和date列
            freq: 数据频率 (daily/min60)
        """
        if df.is_empty():
            logger.warning(f"Empty DataFrame, skipping save")
            return
        
        self.ensure_dir()
        
        # 提取标签列（去重）
        label_cols = ["symbol", "date"]
        seen = set()
        for prefix in self.LABEL_PREFIXES:
            for c in df.columns:
                if c.startswith(prefix) and c not in seen:
                    label_cols.append(c)
                    seen.add(c)
        
        # 只保留标签列
        available_cols = [c for c in label_cols if c in df.columns]
        label_df = df.select(available_cols).unique()  # 去重
        
        logger.info(f"Saving {len(label_df)} label records for {freq}")
        
        # 按年/月分块存储
        years = label_df["date"].dt.year().unique().to_list()
        for year in years:
            year_df = label_df.filter(pl.col("date").dt.year() == year)
            months = year_df["date"].dt.month().unique().to_list()
            
            for month in months:
                month_df = year_df.filter(pl.col("date").dt.month() == month)
                
                # 存储路径
                save_path = self.root / freq / f"year={year}" / f"month={month:02d}" / "data.parquet"
                save_path.parent.mkdir(parents=True, exist_ok=True)
                
                # 读取已有数据并合并
                if save_path.exists():
                    existing_df = pl.read_parquet(save_path)
                    # 合并：保留新的，保留不在新数据中的
                    new_symbols = month_df["symbol"].unique().to_list()
                    existing_filtered = existing_df.filter(~pl.col("symbol").is_in(new_symbols))
                    combined_df = pl.concat([existing_filtered, month_df])
                else:
                    combined_df = month_df
                
                # 保存
                combined_df.write_parquet(save_path)
                logger.info(f"  Saved {year}-{month:02d}: {len(combined_df)} records to {save_path}")
                
                # 更新manifest
                self.update_manifest(
                    freq=freq,
                    year=year,
                    month=month,
                    row_count=len(combined_df),
                    label_count=len([c for c in combined_df.columns if any(c.startswith(p) for p in self.LABEL_PREFIXES)])
                )
        
        logger.info(f"Label save complete for {freq}")
    
    def load_labels(self, freq: str = "daily", start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pl.DataFrame]:
        """
        加载标签数据
        
        Args:
            freq: 数据频率 (daily/min60)
            start_date: 开始日期 (YYYY-MM-DD)
            end_date: 结束日期 (YYYY-MM-DD)
            
        Returns:
            标签DataFrame
        """
        freq_dir = self.root / freq
        if not freq_dir.exists():
            logger.warning(f"Label directory not found: {freq_dir}")
            return None
        
        # 收集所有parquet文件
        parquet_files = list(freq_dir.glob("year=*/month=*/data.parquet"))
        if not parquet_files:
            logger.warning(f"No label files found in {freq_dir}")
            return None
        
        # 按日期过滤
        dfs = []
        for file in sorted(parquet_files):
            try:
                parts = file.parts
                file_year = int([p for p in parts if p.startswith("year=")][0].split("=")[1])
                file_month = int([p for p in parts if p.startswith("month=")][0].split("=")[1])
                file_date_str = f"{file_year}-{file_month:02d}-01"
                
                # 日期过滤
                if start_date and file_date_str < start_date:
                    continue
                if end_date and file_date_str > end_date:
                    continue
                
                df = pl.read_parquet(file)
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Error reading {file}: {e}")
        
        if not dfs:
            logger.warning(f"No label data loaded for {freq}")
            return None
        
        combined_df = pl.concat(dfs)
        logger.info(f"Loaded {len(combined_df)} label records for {freq} ({start_date} to {end_date})")
        
        return combined_df
    
    def get_available_dates(self, freq: str = "daily") -> List[str]:
        """获取有标签数据的日期列表"""
        manifest = self.get_manifest()
        if manifest is None:
            return []
        
        freq_manifest = manifest.filter(pl.col("freq") == freq)
        if freq_manifest.is_empty():
            return []
        
        # 从manifest中提取日期范围
        dates = []
        for row in freq_manifest.iter_rows(named=True):
            year = row["year"]
            month = row["month"]
            # 返回年月，调用者需要获取具体日期
            dates.append(f"{year}-{month:02d}")
        
        return sorted(dates)


if __name__ == "__main__":
    # 测试Label Store
    store = LabelStore()
    store.ensure_dir()
    
    # 检查目录结构
    print("Label Store initialized:")
    print(f"  Root: {store.root}")
    print(f"  Manifest: {store.manifest_path}")
    
    # 检查manifest
    manifest = store.get_manifest()
    if manifest is not None:
        print(f"\nAvailable labels:")
        print(manifest)
    else:
        print("\nNo labels found yet")
