"""Index Factor Engine — 指数因子计算引擎。

对指数raw数据计算与股票相同的33个因子。
输出到 storage/factors/index_daily/
"""
import polars as pl
import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
from datetime import date

from core.path_guard import PathGuard
from core.logger import Logger
from engines.ecology.index_classifier import INDEX_REGISTRY

logger = Logger.get_logger("index_factor_engine", "datahub")


class IndexFactorEngine:
    """指数因子计算引擎"""

    FACTOR_GROUPS = [
        "macd", "dmi", "rsi", "kdj", "cci",
        "boll", "vol", "adtm", "dxqr", "zlcc",
    ]

    @classmethod
    def rebuild(cls) -> Dict:
        """全量重建指数因子。"""
        logger.info("Index Factor Engine: rebuild started")

        from engines.ecology.index_raw_engine import IndexRawEngine
        from engines.factors.validated_factor_calculator import get_calculator

        raw_data = IndexRawEngine.load_index_data()
        if raw_data is None or raw_data.is_empty():
            logger.warning("No index raw data for factor computation")
            return {"status": "error", "message": "no raw data"}

        index_codes = raw_data["index_code"].unique().to_list()
        logger.info(f"Computing factors for {len(index_codes)} indices")

        all_factor_dfs = []

        for idx_code in index_codes:
            idx_raw = raw_data.filter(pl.col("index_code") == idx_code).sort("date")
            if idx_raw.height < 60:
                continue

            idx_raw = idx_raw.with_columns([
                pl.lit(idx_code).alias("symbol"),
            ])

            try:
                calculator = get_calculator()
                factor_df = calculator.compute_all_factors(
                    idx_raw, target_dates=None
                )
                if factor_df is not None and not factor_df.is_empty():
                    factor_df = factor_df.with_columns([
                        pl.col("symbol").alias("index_code"),
                    ])
                    factor_df = factor_df.drop("symbol")
                    all_factor_dfs.append(factor_df)
            except Exception as e:
                logger.warning(f"Factor computation failed for {idx_code}: {e}")
                continue

        if not all_factor_dfs:
            logger.warning("No factor data computed")
            return {"status": "error", "message": "no factors computed"}

        combined = pl.concat(all_factor_dfs, how="diagonal_relaxed")

        output_dir = PathGuard.get_project_root() / "storage" / "factors" / "index_daily"
        PathGuard.ensure_dir(output_dir)

        if "year" in combined.columns and "month" in combined.columns:
            months = combined.select(["year", "month"]).unique().sort(["year", "month"])
            for row in months.iter_rows():
                y, m = int(row[0]), int(row[1])
                month_df = combined.filter(
                    (pl.col("year") == y) & (pl.col("month") == m)
                )
                part_dir = output_dir / f"year={y}" / f"month={m:02d}"
                PathGuard.ensure_dir(part_dir)
                PathGuard.write_parquet(month_df, part_dir / "data.parquet")
        else:
            combined = combined.with_columns([
                pl.col("date").dt.year().alias("year"),
                pl.col("date").dt.month().alias("month"),
            ])
            months = combined.select(["year", "month"]).unique().sort(["year", "month"])
            for row in months.iter_rows():
                y, m = int(row[0]), int(row[1])
                month_df = combined.filter(
                    (pl.col("year") == y) & (pl.col("month") == m)
                )
                part_dir = output_dir / f"year={y}" / f"month={m:02d}"
                PathGuard.ensure_dir(part_dir)
                PathGuard.write_parquet(month_df, part_dir / "data.parquet")

        n_indices = combined["index_code"].n_unique() if "index_code" in combined.columns else 0
        n_rows = combined.height
        n_factors = len([c for c in combined.columns if c not in
                         ["date", "index_code", "index_name", "year", "month",
                          "open", "high", "low", "close", "volume", "amount"]])

        logger.info(f"Index Factor Engine: rebuild complete - {n_indices} indices, "
                     f"{n_factors} factors, {n_rows} rows")

        return {
            "status": "ok",
            "n_indices": n_indices,
            "n_factors": n_factors,
            "n_rows": n_rows,
        }

    @classmethod
    def update(cls, last_date: str = None) -> Dict:
        """增量更新指数因子。"""
        return cls.rebuild()

    @classmethod
    def load_index_factors(cls, index_code: str = None,
                           start_date: str = None,
                           end_date: str = None) -> Optional[pl.DataFrame]:
        """加载指数因子数据。"""
        from engines.ecology.index_raw_engine import IndexRawEngine

        output_dir = PathGuard.get_project_root() / "storage" / "factors" / "index_daily"
        if not output_dir.exists():
            return None

        parquet_files = sorted(output_dir.rglob("data.parquet"))
        if not parquet_files:
            return None

        dfs = []
        for pf in parquet_files:
            try:
                df = PathGuard.read_parquet(str(pf))
                dfs.append(df)
            except Exception:
                continue

        if not dfs:
            return None

        combined = pl.concat(dfs, how="diagonal_relaxed")

        if index_code:
            combined = combined.filter(pl.col("index_code") == index_code)
        if start_date:
            sd = IndexRawEngine._parse_date(start_date)
            if sd:
                combined = combined.filter(pl.col("date") >= sd)
        if end_date:
            ed = IndexRawEngine._parse_date(end_date)
            if ed:
                combined = combined.filter(pl.col("date") <= ed)

        return combined.sort(["index_code", "date"])
