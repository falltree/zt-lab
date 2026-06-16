"""
MarketStateEngine - 市场状态快照引擎
负责: 从raw数据生成每日市场状态快照(Tradability Layer)

核心思想:
  - 与Feature Layer(CS)解耦, 独立管理tradability metadata
  - 数据来源: raw layer (天然包含OHLCV+amount)
  - 生成时机: DataHub.update后自动调用
  - 存储方式: 按月分区, 与raw/factor/cs同构

字段说明:
  symbol        - 股票代码
  date          - 交易日期
  close         - 收盘价 (价格过滤)
  volume        - 成交量(手)
  amount        - 成交额(万元) (流动性核心指标)
  avg_amount_20d - 20日平均成交额(万元)
  pct_change    - 涨跌幅 (涨跌停判断)
  is_suspend    - 是否停牌 (volume=0)
  is_limit_up   - 是否涨停 (pct_change >= 9.8%)
  is_limit_down - 是否跌停 (pct_change <= -9.8%)
  turnover      - 换手率(需总股本, 暂为null)
  universe_flag - 是否可交易 (综合判断)
"""
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import polars as pl

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("market_state_engine", "datahub")


class MarketStateEngine:
    """市场状态快照引擎"""

    # 涨跌停阈值 (考虑四舍五入, 用9.8%而非10%)
    LIMIT_UP_THRESHOLD = 0.098
    LIMIT_DOWN_THRESHOLD = -0.098
    # 科创板/创业板涨跌停阈值20%
    LIMIT_UP_THRESHOLD_20 = 0.198
    LIMIT_DOWN_THRESHOLD_20 = -0.198

    @classmethod
    def build_daily_snapshot(
        cls,
        target_date: Optional[date] = None,
        force: bool = False,
    ) -> pl.DataFrame:
        """构建指定日期的市场状态快照

        Args:
            target_date: 目标日期, None则取raw最新日期
            force: 是否强制重建

        Returns:
            当日市场状态DataFrame
        """
        # 1. 确定目标日期
        if target_date is None:
            target_date = cls._get_latest_raw_date()
            if target_date is None:
                logger.error("No raw daily data available")
                return pl.DataFrame()

        # 2. 检查是否已有快照
        year, month = target_date.year, target_date.month
        snap_dir = PathGuard.get_market_state_path(year, month)
        snap_file = snap_dir / "data.parquet"

        if not force and PathGuard.exists(snap_file):
            existing = pl.scan_parquet(str(snap_file)).filter(
                pl.col("date") == target_date
            ).collect()
            if not existing.is_empty():
                logger.info(f"Market state snapshot exists for {target_date}")
                return existing

        # 3. 从raw数据加载目标日期 + 前20个交易日
        # 需要前20日数据计算avg_amount_20d
        lookback_start = target_date - timedelta(days=40)  # 40自然日≈20交易日
        raw_df = cls._load_raw_range(lookback_start, target_date)

        if raw_df.is_empty():
            logger.warning(f"No raw data for {target_date}")
            return pl.DataFrame()

        # 4. 计算市场状态
        snapshot = cls._compute_market_state(raw_df, target_date)

        # 5. 写入分区 (合并到月度parquet)
        cls._save_to_partition(snapshot, year, month, force)

        logger.info(
            f"Market state snapshot: {target_date}, "
            f"{len(snapshot)} symbols, "
            f"suspend={snapshot.filter(pl.col('is_suspend')).height}, "
            f"limit_up={snapshot.filter(pl.col('is_limit_up')).height}, "
            f"tradable={snapshot.filter(pl.col('universe_flag')).height}"
        )
        return snapshot

    @classmethod
    def build_incremental(cls, force: bool = False) -> bool:
        """增量构建: 从raw最新日期到market_state最新日期之间的所有缺失日期

        在DataHub.update后自动调用

        Returns:
            是否成功
        """
        # 获取raw最新日期
        raw_latest = cls._get_latest_raw_date()
        if raw_latest is None:
            logger.error("No raw daily data available")
            return False

        # 获取market_state最新日期
        ms_latest = cls._get_latest_snapshot_date()

        if ms_latest is not None and raw_latest <= ms_latest:
            logger.info(f"Market state already up-to-date: {ms_latest}")
            return True

        # 确定起始日期
        start_date = ms_latest + timedelta(days=1) if ms_latest else raw_latest - timedelta(days=40)

        logger.info(f"Building market state snapshots: {start_date} → {raw_latest}")

        # 加载所需raw数据范围
        lookback_start = start_date - timedelta(days=40)
        raw_df = cls._load_raw_range(lookback_start, raw_latest)

        if raw_df.is_empty():
            logger.warning("No raw data in range")
            return False

        # 获取所有需要处理的日期
        all_dates = sorted(raw_df["date"].unique().to_list())
        target_dates = [d for d in all_dates if d >= start_date and d <= raw_latest]

        if not target_dates:
            logger.info("No new dates to process")
            return True

        # 按月分组处理
        from collections import defaultdict
        monthly_groups = defaultdict(list)
        for d in target_dates:
            monthly_groups[(d.year, d.month)].append(d)

        for (year, month), dates in monthly_groups.items():
            # 计算该月所有日期的快照
            month_snapshots = []
            for d in dates:
                snap = cls._compute_market_state(raw_df, d)
                if not snap.is_empty():
                    month_snapshots.append(snap)

            if not month_snapshots:
                continue

            # 合并该月所有快照
            month_df = pl.concat(month_snapshots)

            # 写入分区
            snap_dir = PathGuard.get_market_state_path(year, month)
            snap_file = snap_dir / "data.parquet"

            if PathGuard.exists(snap_file):
                existing = pl.scan_parquet(str(snap_file)).collect()
                # 移除已有日期的数据(避免重复)
                existing = existing.filter(~pl.col("date").is_in(dates))
                month_df = pl.concat([existing, month_df])

            PathGuard.ensure_dir(snap_dir)
            PathGuard.write_parquet(month_df, snap_file)

        n_processed = sum(len(d) for d in monthly_groups.values())
        logger.info(f"Market state incremental: {n_processed} dates processed")
        return True

    @classmethod
    def load_snapshot(cls, target_date: date) -> Optional[pl.DataFrame]:
        """加载指定日期的市场状态快照

        Args:
            target_date: 目标日期

        Returns:
            市场状态DataFrame, 如果不存在返回None
        """
        year, month = target_date.year, target_date.month
        snap_dir = PathGuard.get_market_state_path(year, month)
        snap_file = snap_dir / "data.parquet"

        if not PathGuard.exists(snap_file):
            # 尝试实时构建
            snapshot = cls.build_daily_snapshot(target_date)
            if snapshot.is_empty():
                return None
            return snapshot

        result = pl.scan_parquet(str(snap_file)).filter(
            pl.col("date") == target_date
        ).collect()

        if result.is_empty():
            return None
        return result

    @classmethod
    def get_tradable_symbols(cls, target_date: date) -> set:
        """获取指定日期的可交易股票集合

        Args:
            target_date: 目标日期

        Returns:
            可交易股票代码集合
        """
        snap = cls.load_snapshot(target_date)
        if snap is None:
            return set()
        return set(snap.filter(pl.col("universe_flag"))["symbol"].to_list())

    # ================================================================
    # 内部计算方法
    # ================================================================

    @classmethod
    def _compute_market_state(cls, raw_df: pl.DataFrame, target_date: date) -> pl.DataFrame:
        """计算指定日期的市场状态

        Args:
            raw_df: raw数据(含前20日)
            target_date: 目标日期

        Returns:
            市场状态DataFrame
        """
        # 当日数据
        today = raw_df.filter(pl.col("date") == target_date)
        if today.is_empty():
            return pl.DataFrame()

        # 计算20日平均成交额
        avg_amount_20d = (
            raw_df.filter(pl.col("date") <= target_date)
            .sort("date")
            .group_by("symbol")
            .agg(
                pl.col("amount").rolling_mean(20, min_periods=10).last().alias("avg_amount_20d")
            )
        )

        # 计算涨跌幅 (需要前一日收盘价)
        prev_close = (
            raw_df.filter(pl.col("date") <= target_date)
            .sort("date")
            .group_by("symbol")
            .agg([
                pl.col("close").shift(1).last().alias("prev_close"),
            ])
        )

        # 合并
        result = today.select([
            "symbol", "date", "close", "volume", "amount"
        ]).join(avg_amount_20d, on="symbol", how="left").join(
            prev_close, on="symbol", how="left"
        )

        # 计算涨跌幅
        result = result.with_columns(
            pl.when(pl.col("prev_close").is_not_null() & (pl.col("prev_close") > 0))
            .then((pl.col("close") - pl.col("prev_close")) / pl.col("prev_close"))
            .otherwise(None)
            .alias("pct_change")
        )

        # 判断涨跌停 (科创板688/创业板300涨跌幅20%, 其他10%)
        is_20cm = pl.col("symbol").str.starts_with("688") | pl.col("symbol").str.starts_with("300")
        result = result.with_columns([
            # 停牌: volume=0
            (pl.col("volume") == 0).alias("is_suspend"),
            # 涨停
            pl.when(is_20cm)
            .then(pl.col("pct_change") >= cls.LIMIT_UP_THRESHOLD_20)
            .otherwise(pl.col("pct_change") >= cls.LIMIT_UP_THRESHOLD)
            .fill_null(False)
            .alias("is_limit_up"),
            # 跌停
            pl.when(is_20cm)
            .then(pl.col("pct_change") <= cls.LIMIT_DOWN_THRESHOLD_20)
            .otherwise(pl.col("pct_change") <= cls.LIMIT_DOWN_THRESHOLD)
            .fill_null(False)
            .alias("is_limit_down"),
        ])

        # 综合可交易标志
        result = result.with_columns(
            (
                ~pl.col("is_suspend")
                & ~pl.col("is_limit_up")
                & ~pl.col("is_limit_down")
            ).alias("universe_flag")
        )

        # 选择最终列
        result = result.select([
            "symbol", "date", "close", "volume", "amount",
            "avg_amount_20d", "pct_change",
            "is_suspend", "is_limit_up", "is_limit_down",
            "universe_flag",
        ]).sort("symbol")

        return result

    @classmethod
    def _load_raw_range(cls, start_date: date, end_date: date) -> pl.DataFrame:
        """加载指定日期范围的raw数据

        Args:
            start_date: 起始日期
            end_date: 结束日期

        Returns:
            raw DataFrame
        """
        dfs = []
        # 遍历可能涉及的月份分区
        year, month = start_date.year, start_date.month
        end_ym = end_date.year * 12 + end_date.month
        cur_ym = year * 12 + month

        while cur_ym <= end_ym:
            raw_path = PathGuard.get_raw_path("daily", year=year, month=month) / "data.parquet"
            if PathGuard.exists(raw_path):
                part = pl.scan_parquet(str(raw_path)).filter(
                    (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
                ).select(["symbol", "date", "close", "volume", "amount"]).collect()
                if not part.is_empty():
                    dfs.append(part)

            # 下一个月
            month += 1
            if month > 12:
                month = 1
                year += 1
            cur_ym = year * 12 + month

        if not dfs:
            return pl.DataFrame()

        return pl.concat(dfs)

    @classmethod
    def _save_to_partition(cls, snapshot: pl.DataFrame, year: int, month: int, force: bool):
        """保存快照到月度分区

        如果分区已存在, 合并去重
        """
        snap_dir = PathGuard.get_market_state_path(year, month)
        snap_file = snap_dir / "data.parquet"
        target_date = snapshot["date"].max()

        if PathGuard.exists(snap_file) and not force:
            existing = pl.scan_parquet(str(snap_file)).collect()
            # 移除已有日期
            existing = existing.filter(pl.col("date") != target_date)
            merged = pl.concat([existing, snapshot])
        else:
            merged = snapshot

        PathGuard.ensure_dir(snap_dir)
        PathGuard.write_parquet(merged, snap_file)

    @classmethod
    def _get_latest_raw_date(cls) -> Optional[date]:
        """获取raw daily最新日期"""
        raw_base = PathGuard.get_raw_path("daily")
        if not raw_base.exists():
            return None

        # 倒序遍历year目录
        year_dirs = sorted([d for d in raw_base.iterdir() if d.is_dir() and d.name.startswith("year=")], reverse=True)
        for yd in year_dirs:
            month_dirs = sorted([d for d in yd.iterdir() if d.is_dir() and d.name.startswith("month=")], reverse=True)
            for md in month_dirs:
                snap_file = md / "data.parquet"
                if PathGuard.exists(snap_file):
                    try:
                        latest = pl.scan_parquet(str(snap_file)).select(
                            pl.col("date").max()
                        ).collect().item()
                        if latest:
                            return latest
                    except Exception:
                        continue
        return None

    @classmethod
    def _get_latest_snapshot_date(cls) -> Optional[date]:
        """获取market_state最新日期"""
        ms_base = PathGuard.get_market_state_path()
        if not ms_base.exists():
            return None

        year_dirs = sorted([d for d in ms_base.iterdir() if d.is_dir() and d.name.startswith("year=")], reverse=True)
        for yd in year_dirs:
            month_dirs = sorted([d for d in yd.iterdir() if d.is_dir() and d.name.startswith("month=")], reverse=True)
            for md in month_dirs:
                snap_file = md / "data.parquet"
                if PathGuard.exists(snap_file):
                    try:
                        latest = pl.scan_parquet(str(snap_file)).select(
                            pl.col("date").max()
                        ).collect().item()
                        if latest:
                            return latest
                    except Exception:
                        continue
        return None
