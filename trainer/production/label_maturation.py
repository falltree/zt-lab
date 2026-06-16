import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, List

import polars as pl
import numpy as np

from core.logger import Logger
from core.path_guard import PathGuard
from core.state_manager import StateManager

logger = Logger.get_logger("label_maturation", "trainhub")

MATURITY_HORIZON = 5

SNAPSHOT_REQUIRED_COLS = ["symbol", "date", "score"]
SNAPSHOT_OPTIONAL_COLS = ["confidence", "regime_trend", "regime_vol", "regime_liquidity"]


class LabelMaturation:

    def __init__(self, horizon: int = MATURITY_HORIZON):
        self.horizon = horizon

    def _get_latest_data_date(self) -> Optional[date]:
        from trainer.loader import load_cs_latest
        try:
            cs = load_cs_latest("daily", n_days=10)
            if cs is not None and not cs.is_empty():
                return sorted(cs["date"].unique().to_list())[-1]
        except Exception:
            pass
        return None

    def scan_matured_dates(self, reference_date: date = None) -> List[date]:
        snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        if not snapshot_dir.exists():
            return []

        latest_data_date = self._get_latest_data_date()
        if latest_data_date is None:
            if reference_date is None:
                reference_date = date.today()
            latest_data_date = reference_date

        matured = []
        for f in sorted(snapshot_dir.glob("*.parquet")):
            stem = f.stem
            try:
                pred_date = date.fromisoformat(stem)
            except ValueError:
                continue

            min_required_date = pred_date + timedelta(days=self.horizon + 2)
            if latest_data_date >= min_required_date:
                matured.append(pred_date)

        return sorted(matured)

    def find_unmatured_dates(self, reference_date: date = None) -> List[date]:
        snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        if not snapshot_dir.exists():
            return []

        latest_data_date = self._get_latest_data_date()
        if latest_data_date is None:
            if reference_date is None:
                reference_date = date.today()
            latest_data_date = reference_date

        unmatured = []
        for f in sorted(snapshot_dir.glob("*.parquet")):
            stem = f.stem
            try:
                pred_date = date.fromisoformat(stem)
            except ValueError:
                continue

            min_required_date = pred_date + timedelta(days=self.horizon + 2)
            if latest_data_date < min_required_date:
                unmatured.append(pred_date)

        return sorted(unmatured)

    def compute_labels_for_date(self, pred_date: date) -> Optional[pl.DataFrame]:
        snapshot_dir = PathGuard.get_project_root() / "storage" / "predictions" / "snapshots"
        snapshot_path = snapshot_dir / f"{pred_date.isoformat()}.parquet"
        if not snapshot_path.exists():
            logger.warning(f"Snapshot not found: {snapshot_path}")
            return None

        snapshot = PathGuard.read_parquet(snapshot_path)
        if snapshot.is_empty():
            return None

        symbols = snapshot["symbol"].unique().to_list()
        if not symbols:
            return None

        daily_cs = self._load_cs_for_labeling(pred_date, symbols)
        if daily_cs is None:
            logger.warning(f"Cannot load CS for labeling {pred_date}")
            return None

        labeled = self._attach_labels(snapshot, daily_cs, pred_date)
        return labeled

    def process_all_matured(self, reference_date: date = None) -> int:
        if reference_date is None:
            reference_date = date.today()

        matured_dates = self.scan_matured_dates(reference_date)
        already_labeled = self._get_labeled_dates()

        new_dates = [d for d in matured_dates if d not in already_labeled]

        if not new_dates:
            logger.info("No new matured dates to process")
            return 0

        logger.info(f"Found {len(new_dates)} matured dates to label (cutoff: T+{self.horizon * 2} days)")

        total = 0
        for pred_date in new_dates:
            labeled_df = self.compute_labels_for_date(pred_date)
            if labeled_df is not None and not labeled_df.is_empty():
                self._save_matured_labels(labeled_df, pred_date)
                total += 1
                logger.info(f"  {pred_date}: {len(labeled_df)} samples labeled")

        logger.info(f"Total: {total}/{len(new_dates)} dates labeled")
        return total

    def load_matured_labels(self, start_date: date = None, end_date: date = None) -> Optional[pl.DataFrame]:
        matured_dir = PathGuard.get_project_root() / "storage" / "online_learning" / "matured_labels"
        if not matured_dir.exists():
            return None

        dfs = []
        for f in sorted(matured_dir.glob("*.parquet")):
            try:
                df = PathGuard.read_parquet(f)
                dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return None

        result = pl.concat(dfs)

        if start_date is not None:
            result = result.filter(pl.col("date") >= start_date)
        if end_date is not None:
            result = result.filter(pl.col("date") <= end_date)

        return result.sort(["date", "symbol"])

    def _load_cs_for_labeling(self, pred_date: date, symbols: List[str]) -> Optional[pl.DataFrame]:
        from trainer.loader import load_cs

        end_date = pred_date + timedelta(days=self.horizon * 2)
        start_date = pred_date - timedelta(days=5)

        try:
            cs_df = load_cs("daily", start_date=start_date.isoformat(), end_date=end_date.isoformat())
        except Exception as e:
            logger.error(f"Failed to load CS for labeling: {e}")
            return None

        if cs_df is None or cs_df.is_empty():
            return None

        if "close" not in cs_df.columns:
            raw_path = PathGuard.get_raw_path("daily")
            if raw_path.exists():
                cs_df = self._load_close_from_raw(cs_df, pred_date, end_date, symbols)

        if "close" not in cs_df.columns:
            logger.warning("Cannot obtain close prices for label computation")
            return None

        cs_df = cs_df.filter(pl.col("symbol").is_in(symbols))
        return cs_df

    def _load_close_from_raw(self, cs_df: pl.DataFrame, start_date: date,
                             end_date: date, symbols: List[str]) -> pl.DataFrame:
        raw_base = PathGuard.get_raw_path("daily")
        if not raw_base.exists():
            return cs_df

        try:
            dfs = []
            for year_dir in sorted(raw_base.iterdir()):
                if not year_dir.is_dir() or not year_dir.name.startswith("year="):
                    continue
                for month_dir in sorted(year_dir.iterdir()):
                    if not month_dir.is_dir() or not month_dir.name.startswith("month="):
                        continue
                    data_file = month_dir / "data.parquet"
                    if data_file.exists():
                        try:
                            part = PathGuard.read_parquet(data_file, hive_partitioning=False)
                            if "close" in part.columns and "symbol" in part.columns and "date" in part.columns:
                                dfs.append(part.select(["symbol", "date", "close"]))
                        except Exception:
                            continue

            if dfs:
                close_df = pl.concat(dfs).unique(subset=["symbol", "date"])
                close_df = close_df.filter(
                    (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
                )
                cs_df = cs_df.drop("close", strict=False)
                cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
                logger.info(f"  Loaded close prices from raw: {len(close_df)} records")
        except Exception as e:
            logger.warning(f"Failed to load close from raw: {e}")

        return cs_df

    def _attach_labels(self, snapshot: pl.DataFrame, cs_df: pl.DataFrame, pred_date: date) -> pl.DataFrame:
        cs_close = cs_df.select(["symbol", "date", "close"]).sort(["symbol", "date"])

        pred_close_df = cs_close.filter(pl.col("date") == pred_date).select(
            ["symbol", pl.col("close").alias("pred_close")]
        )
        pred_close_df = pred_close_df.unique(subset=["symbol"])

        result = snapshot.join(pred_close_df, on="symbol", how="left")

        if "pred_close" not in result.columns:
            logger.warning(f"No close prices for {pred_date}")
            return snapshot

        for h in [1, 5, 10]:
            target_date = pred_date + timedelta(days=h * 2)
            future_close_df = (
                cs_close
                .filter(pl.col("date") <= target_date)
                .sort(["symbol", "date"])
                .group_by("symbol")
                .agg([pl.col("date").max().alias("actual_date"), pl.col("close").last().alias(f"future_close_{h}d")])
            )
            result = result.join(future_close_df, on="symbol", how="left", suffix="_dup")

            if f"future_close_{h}d" in result.columns:
                result = result.with_columns(
                    ((pl.col(f"future_close_{h}d") / pl.col("pred_close") - 1.0) * 100).alias(f"future_return_{h}d")
                )
                result = result.drop(f"future_close_{h}d")

            if "actual_date" in result.columns:
                result = result.drop("actual_date")
            if "actual_date_dup" in result.columns:
                result = result.drop("actual_date_dup")

        if "pred_close" in result.columns:
            result = result.drop("pred_close")

        if "future_return_5d" in result.columns:
            mkt_ret = result.select(pl.col("future_return_5d").median()).item()
            result = result.with_columns(
                (pl.col("future_return_5d") - mkt_ret).alias("excess_return_5d")
            )

            result = result.with_columns(
                pl.col("excess_return_5d")
                .rank(method="ordinal", descending=True)
                .over("date")
                .alias("rank_5d")
            )
            result = result.with_columns(
                (pl.col("rank_5d") / pl.col("rank_5d").max().over("date")).alias("rank_5d_pct")
            )

            n_bins = 5
            result = result.with_columns(
                pl.col("excess_return_5d")
                .qcut(n_bins, labels=[str(i) for i in range(n_bins)], allow_duplicates=True)
                .over("date")
                .cast(pl.Int32)
                .alias("label_rank_bin")
            )

        result = result.with_columns(pl.lit(pred_date.isoformat()).alias("matured_date"))

        return result

    def _save_matured_labels(self, labeled_df: pl.DataFrame, pred_date: date):
        matured_dir = PathGuard.get_project_root() / "storage" / "online_learning" / "matured_labels"
        PathGuard.ensure_dir(matured_dir)

        output_path = matured_dir / f"{pred_date.isoformat()}.parquet"
        PathGuard.write_parquet(labeled_df, output_path)
        logger.info(f"  Saved matured labels: {output_path}")

    def _get_labeled_dates(self) -> set:
        matured_dir = PathGuard.get_project_root() / "storage" / "online_learning" / "matured_labels"
        if not matured_dir.exists():
            return set()

        dates = set()
        for f in matured_dir.glob("*.parquet"):
            try:
                dates.add(date.fromisoformat(f.stem))
            except ValueError:
                continue
        return dates
