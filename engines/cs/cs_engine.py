"""
CS Engine - 横截面快照引擎
CS缓存 = 因子缓存的横截面快照，只保存33个注册因子的原始值
不做z-score标准化，标准化在训练/回测阶段计算
数据流: raw -> factor_engine -> CS cache(原始因子值) -> training(z-score)
"""
from pathlib import Path
from typing import List, Optional, Tuple
import polars as pl
import gc
from datetime import datetime, date

from core.path_guard import PathGuard
from core.execution_guard import ExecutionGuard
from core.state_manager import StateManager
from core.logger import Logger
from engines.factors.registry.factor_registry import get_registry

logger = Logger.get_logger("cs_engine", "datahub")

FACTOR_COLUMNS = [
    "pdi", "mdi", "adx",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3",
    "k", "d", "j",
    "vol", "mavol5", "mavol35",
    "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd",
    "cci",
]

ID_COLUMNS = ["symbol", "date"]
PARTITION_COLUMNS = ["year", "month"]


class CSEngine:

    @staticmethod
    def _get_factor_columns(freq: str) -> List[str]:
        if freq == "daily":
            return FACTOR_COLUMNS
        return FACTOR_COLUMNS

    @staticmethod
    def _get_month_partitions(freq: str = "daily") -> List[Tuple[int, int]]:
        factor_path = PathGuard.get_factor_path(freq)
        partitions = []

        if not factor_path.exists():
            return partitions

        for year_dir in sorted(factor_path.glob("year=*")):
            year = int(year_dir.name.split("=")[1])
            for month_dir in sorted(year_dir.glob("month=*")):
                month = int(month_dir.name.split("=")[1])
                data_file = month_dir / "data.parquet"
                if data_file.exists():
                    partitions.append((year, month))

        return partitions

    @staticmethod
    def _extract_factor_snapshot(df: pl.DataFrame, freq: str = "daily") -> pl.DataFrame:
        time_col = "datetime" if "datetime" in df.columns else "date"
        factor_cols = CSEngine._get_factor_columns(freq)
        available_factor_cols = [c for c in factor_cols if c in df.columns]

        cols_to_keep = ID_COLUMNS[:1] + [time_col] + available_factor_cols
        if "year" in df.columns:
            cols_to_keep.append("year")
        if "month" in df.columns:
            cols_to_keep.append("month")

        df_cs = df.select(cols_to_keep)

        if "year" not in df_cs.columns:
            df_cs = df_cs.with_columns(pl.col(time_col).dt.year().alias("year"))
        if "month" not in df_cs.columns:
            df_cs = df_cs.with_columns(pl.col(time_col).dt.month().alias("month"))

        # Universe过滤：排除ST/退市/北交所/新股等不可交易股票
        df_cs = CSEngine._filter_universe(df_cs, freq)

        float_cols = [c for c in available_factor_cols if c in df_cs.columns]
        cast_dict = {c: pl.Float32 for c in float_cols}
        if cast_dict:
            df_cs = df_cs.cast(cast_dict)

        return df_cs

    @staticmethod
    def _filter_universe(df: pl.DataFrame, freq: str = "daily") -> pl.DataFrame:
        """过滤不可交易股票：ST/退市/北交所/新股/停牌。

        仅对日线数据过滤，60分钟数据不过滤（60min用于训练特征构建）。

        过滤规则:
        1. 静态排除: ST + 退市 + 北交所 + 新股 (来自metadata)
        2. 动态排除: 停牌股 (vol=0，当日无成交)
        """
        if freq != "daily":
            return df

        try:
            from engines.universe.universe_engine import UniverseEngine
            meta = UniverseEngine.get_metadata()

            if meta is None or meta.is_empty():
                logger.warning("CS universe filter: no metadata available, skipping filter")
                # 即使没有metadata，仍然过滤停牌股
                df = CSEngine._filter_suspended(df)
                return df

            # 构建不可交易股票集合：ST + 退市 + 北交所 + 新股
            excluded = meta.filter(
                pl.col("is_st")
                | pl.col("name").str.contains("退")
                | pl.col("is_bj")
                | pl.col("is_new_stock")
            )
            excluded_symbols = set(excluded["symbol"].to_list())

            before = df.height
            if excluded_symbols:
                df = df.filter(~pl.col("symbol").is_in(excluded_symbols))

            # 动态过滤: 停牌股 (vol=0)
            df = CSEngine._filter_suspended(df)

            removed = before - df.height
            if removed > 0:
                logger.info(f"  CS universe filter: {before} → {df.height} (removed {removed} ST/退市/北交所/新股/停牌)")

            return df

        except Exception as e:
            logger.warning(f"CS universe filter failed: {e}, skipping filter")
            # 即使metadata失败，仍然过滤停牌股
            df = CSEngine._filter_suspended(df)
            return df

    @staticmethod
    def _filter_suspended(df: pl.DataFrame) -> pl.DataFrame:
        """过滤停牌股: vol=0 的股票当日无成交，不应出现在CS数据中"""
        if "vol" not in df.columns:
            return df

        before = df.height
        df = df.filter(pl.col("vol") > 0)
        removed = before - df.height
        if removed > 0:
            logger.info(f"  CS 停牌过滤: {before} → {df.height} (removed {removed} vol=0)")
        return df

    @staticmethod
    def _save_month_data(df: pl.DataFrame, freq: str, year: int, month: int) -> bool:
        output_path = PathGuard.get_cs_path(freq, year, month)
        PathGuard.ensure_dir(output_path)
        df.write_parquet(output_path / "data.parquet", compression="zstd")
        return True

    @staticmethod
    def rebuild_daily(force: bool = False) -> bool:
        with ExecutionGuard.enter("cs_engine"):
            logger.info("=" * 80)
            logger.info("Starting daily CS rebuild (FACTOR SNAPSHOT MODE)")
            logger.info("=" * 80)

            try:
                partitions = CSEngine._get_month_partitions("daily")

                if len(partitions) == 0:
                    logger.warning("No daily factor data found")
                    return False

                logger.info(f"Found {len(partitions)} months to process")

                success_count = 0
                total_records = 0

                for idx, (year, month) in enumerate(partitions):
                    logger.info(f"\n--- Processing month {idx+1}/{len(partitions)}: {year}-{month:02d} ---")

                    factor_path = PathGuard.get_factor_path("daily", year, month)
                    data_file = factor_path / "data.parquet"

                    if not data_file.exists():
                        logger.warning(f"No factor data for {year}-{month:02d}")
                        continue

                    df_month = pl.read_parquet(data_file)
                    logger.info(f"Loaded {len(df_month):,} records")

                    df_cs = CSEngine._extract_factor_snapshot(df_month, "daily")

                    CSEngine._save_month_data(df_cs, "daily", year, month)

                    logger.info(f"Saved {len(df_cs):,} records, {len(df_cs.columns)-3} factors for {year}-{month:02d}")
                    success_count += 1
                    total_records += len(df_cs)

                    del df_month, df_cs
                    gc.collect()

                logger.info("\n" + "=" * 80)
                logger.info(f"Daily CS rebuild complete!")
                logger.info(f"Processed {success_count}/{len(partitions)} months")
                logger.info(f"Total records: {total_records:,}")
                logger.info("=" * 80)

                factor_date_str = StateManager.get_last_update("factor_daily")
                if factor_date_str:
                    StateManager.set_last_update("cs_daily", factor_date_str)
                else:
                    StateManager.set_last_update("cs_daily", date.today().isoformat())
                StateManager.save()

                return True

            except Exception as e:
                logger.error(f"Error rebuilding daily CS: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return False

    @staticmethod
    def rebuild_min60(force: bool = False) -> bool:
        with ExecutionGuard.enter("cs_engine"):
            logger.info("=" * 80)
            logger.info("Starting min60 CS rebuild (FACTOR SNAPSHOT MODE)")
            logger.info("=" * 80)

            try:
                partitions = CSEngine._get_month_partitions("min60")

                if len(partitions) == 0:
                    logger.warning("No min60 factor data found")
                    return False

                logger.info(f"Found {len(partitions)} months to process")

                success_count = 0
                total_records = 0

                for idx, (year, month) in enumerate(partitions):
                    logger.info(f"\n--- Processing month {idx+1}/{len(partitions)}: {year}-{month:02d} ---")

                    factor_path = PathGuard.get_factor_path("min60", year, month)
                    data_file = factor_path / "data.parquet"

                    if not data_file.exists():
                        logger.warning(f"No factor data for {year}-{month:02d}")
                        continue

                    df_month = pl.read_parquet(data_file)
                    logger.info(f"Loaded {len(df_month):,} records")

                    df_cs = CSEngine._extract_factor_snapshot(df_month, "min60")

                    CSEngine._save_month_data(df_cs, "min60", year, month)

                    logger.info(f"Saved {len(df_cs):,} records, {len(df_cs.columns)-3} factors for {year}-{month:02d}")
                    success_count += 1
                    total_records += len(df_cs)

                    del df_month, df_cs
                    gc.collect()

                logger.info("\n" + "=" * 80)
                logger.info(f"Min60 CS rebuild complete!")
                logger.info(f"Processed {success_count}/{len(partitions)} months")
                logger.info(f"Total records: {total_records:,}")
                logger.info("=" * 80)

                factor_date_str = StateManager.get_last_update("factor_min60")
                if factor_date_str:
                    StateManager.set_last_update("cs_min60", factor_date_str)
                else:
                    StateManager.set_last_update("cs_min60", date.today().isoformat())
                StateManager.save()

                return True

            except Exception as e:
                logger.error(f"Error rebuilding min60 CS: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return False

    @staticmethod
    def update_daily() -> bool:
        logger.info("Starting daily CS update (incremental)")
        StateManager.load()
        factor_date = StateManager.get_last_update("factor_daily")
        cs_date = StateManager.get_last_update("cs_daily")

        if not factor_date:
            logger.info("No factor data date found, doing full rebuild")
            return CSEngine.rebuild_daily(force=True)

        if factor_date == cs_date:
            logger.info("CS already up to date")
            return True

        logger.info("Doing incremental CS update")
        return CSEngine._incremental_update("daily")

    @staticmethod
    def update_min60() -> bool:
        logger.info("Starting min60 CS update (incremental)")
        StateManager.load()
        factor_date = StateManager.get_last_update("factor_min60")
        cs_date = StateManager.get_last_update("cs_min60")

        if not factor_date:
            logger.info("No factor data date found, doing full rebuild")
            return CSEngine.rebuild_min60(force=True)

        if factor_date == cs_date:
            logger.info("CS already up to date")
            return True

        logger.info("Doing incremental CS update")
        return CSEngine._incremental_update("min60")

    @staticmethod
    def _incremental_update(freq: str) -> bool:
        with ExecutionGuard.enter("cs_engine"):
            logger.info(f"=" * 80)
            logger.info(f"Starting {freq} CS incremental update")
            logger.info(f"=" * 80)

            try:
                factor_date_str = StateManager.get_last_update(f"factor_{freq}")
                cs_date_str = StateManager.get_last_update(f"cs_{freq}")

                if not factor_date_str:
                    logger.warning(f"No factor date found for {freq}, doing full rebuild")
                    if freq == "daily":
                        return CSEngine.rebuild_daily(force=True)
                    else:
                        return CSEngine.rebuild_min60(force=True)

                logger.info(f"Factor date: {factor_date_str}")
                logger.info(f"CS date: {cs_date_str if cs_date_str else 'Never'}")

                partitions = CSEngine._get_month_partitions(freq)

                if len(partitions) == 0:
                    logger.warning(f"No {freq} factor data found")
                    return False

                partitions_to_process = []
                if cs_date_str:
                    try:
                        cs_date = datetime.strptime(cs_date_str, "%Y-%m-%d").date()
                        cs_year, cs_month = cs_date.year, cs_date.month

                        for year, month in partitions:
                            if year > cs_year or (year == cs_year and month >= cs_month):
                                partitions_to_process.append((year, month))
                    except Exception as e:
                        logger.warning(f"Error parsing cs_date {cs_date_str}: {e}, processing all partitions")
                        partitions_to_process = partitions
                else:
                    partitions_to_process = partitions

                logger.info(f"Found {len(partitions)} total partitions, processing {len(partitions_to_process)}")

                success_count = 0
                total_records = 0

                for idx, (year, month) in enumerate(partitions_to_process):
                    logger.info(f"\n--- Processing month {idx+1}/{len(partitions_to_process)}: {year}-{month:02d} ---")

                    factor_path = PathGuard.get_factor_path(freq, year, month)
                    data_file = factor_path / "data.parquet"

                    if not data_file.exists():
                        logger.warning(f"No factor data for {year}-{month:02d}")
                        continue

                    df_month = pl.read_parquet(data_file)
                    logger.info(f"Loaded {len(df_month):,} records")

                    df_cs = CSEngine._extract_factor_snapshot(df_month, freq)

                    CSEngine._save_month_data(df_cs, freq, year, month)

                    logger.info(f"Saved {len(df_cs):,} records for {year}-{month:02d}")
                    success_count += 1
                    total_records += len(df_cs)

                    del df_month, df_cs
                    gc.collect()

                factor_date_str = StateManager.get_last_update(f"factor_{freq}")
                if factor_date_str:
                    StateManager.set_last_update(f"cs_{freq}", factor_date_str)
                else:
                    StateManager.set_last_update(f"cs_{freq}", datetime.now().strftime("%Y-%m-%d"))
                StateManager.save()

                logger.info("\n" + "=" * 80)
                logger.info(f"{freq} CS incremental update complete!")
                logger.info(f"Processed {success_count}/{len(partitions_to_process)} months")
                logger.info(f"Total records: {total_records:,}")
                logger.info("=" * 80)

                return True

            except Exception as e:
                logger.error(f"Error in {freq} CS incremental update: {e}")
                import traceback
                logger.error(traceback.format_exc())
                return False
