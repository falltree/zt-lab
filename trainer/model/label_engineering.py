import polars as pl
import numpy as np
from typing import Dict, List, Optional
from core.logger import Logger

logger = Logger.get_logger("label_engineering", "trainhub")


class LabelEngineering:

    HORIZONS = [1, 5, 10, 20]

    def __init__(self, close_col: str = "close", horizons: List[int] = None):
        self.close_col = close_col
        self.horizons = horizons or self.HORIZONS

    def build_all_labels(self, df: pl.DataFrame) -> pl.DataFrame:
        if self.close_col not in df.columns:
            logger.error(f"Close column '{self.close_col}' not found")
            return df

        df = df.sort(["symbol", "date"])

        logger.info("Building multi-horizon returns...")
        df = self._build_multi_horizon_returns(df)

        logger.info("Building market excess returns...")
        df = self._build_excess_returns(df)

        logger.info("Building cross-sectional rank labels...")
        df = self._build_rank_labels(df)

        logger.info("Building persistence labels...")
        df = self._build_persistence_labels(df)

        logger.info("Building primary label...")
        df = self._build_primary_label(df)

        label_cols = [c for c in df.columns if c.startswith("label_") or c.startswith("rank_") or c.startswith("excess_") or c.startswith("future_") or c.startswith("persist_")]
        logger.info(f"Label engineering complete: {len(label_cols)} label columns")

        return df

    def _build_multi_horizon_returns(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs = []
        for h in self.horizons:
            exprs.append(
                (pl.col(self.close_col).shift(-h) / pl.col(self.close_col) - 1.0)
                .over("symbol")
                .alias(f"future_return_{h}d")
            )

        df = df.with_columns(exprs)

        if 20 in self.horizons:
            df = df.with_columns(pl.col("future_return_20d").alias("future_return"))
        else:
            df = df.with_columns(
                (pl.col(self.close_col).shift(-20) / pl.col(self.close_col) - 1.0)
                .over("symbol")
                .alias("future_return")
            )

        return df

    def _build_excess_returns(self, df: pl.DataFrame) -> pl.DataFrame:
        return_cols = [f"future_return_{h}d" for h in self.horizons] + ["future_return"]
        existing_returns = [c for c in return_cols if c in df.columns]

        for ret_col in existing_returns:
            mkt_ret_col = f"mkt_{ret_col}"
            excess_col = ret_col.replace("future_return", "excess_return")

            daily_mkt = (
                df.group_by("date")
                .agg(pl.col(ret_col).median().alias(mkt_ret_col))
            )
            df = df.join(daily_mkt, on="date", how="left")
            df = df.with_columns(
                (pl.col(ret_col) - pl.col(mkt_ret_col)).alias(excess_col)
            )
            df = df.drop(mkt_ret_col)

        return df

    def _build_rank_labels(self, df: pl.DataFrame) -> pl.DataFrame:
        excess_cols = [c for c in df.columns if c.startswith("excess_return")]

        for excess_col in excess_cols:
            rank_col = excess_col.replace("excess_return", "rank")

            df = df.with_columns(
                pl.col(excess_col)
                .rank(method="ordinal", descending=True)
                .over("date")
                .alias(rank_col)
            )

            pctrank_col = rank_col + "_pct"
            df = df.with_columns(
                (pl.col(rank_col) / pl.col(rank_col).max().over("date"))
                .alias(pctrank_col)
            )

        for excess_col in excess_cols:
            bin_col = excess_col.replace("excess_return", "rank_bin")
            n_bins = 5
            df = df.with_columns(
                pl.col(excess_col)
                .qcut(n_bins, labels=[str(i) for i in range(n_bins)], allow_duplicates=True)
                .over("date")
                .cast(pl.Utf8)
                .cast(pl.Int32)
                .alias(bin_col)
            )

        return df

    def _build_persistence_labels(self, df: pl.DataFrame) -> pl.DataFrame:
        for h in self.horizons:
            if h < 5:
                continue

            excess_col = f"excess_return_{h}d"
            if excess_col not in df.columns:
                continue

            rank_col = f"rank_{h}d"
            if rank_col not in df.columns:
                continue

            persist_col = f"persist_{h}d"
            n_sub = min(5, h)
            sub_period = h // n_sub

            if sub_period < 1:
                continue

            sub_ranks = []
            for i in range(n_sub):
                start_shift = -(i * sub_period)
                end_shift = -((i + 1) * sub_period)

                sub_ret = (
                    (pl.col(self.close_col).shift(start_shift) / pl.col(self.close_col).shift(end_shift) - 1.0)
                    .over("symbol")
                )
                sub_ranks.append(sub_ret)

            if sub_ranks:
                avg_expr = sub_ranks[0]
                for sr in sub_ranks[1:]:
                    avg_expr = avg_expr + sr
                avg_expr = avg_expr / n_sub

                df = df.with_columns(avg_expr.alias(f"_sub_avg_{h}d"))

                daily_mkt = (
                    df.group_by("date")
                    .agg(pl.col(f"_sub_avg_{h}d").median().alias(f"_mkt_sub_avg_{h}d"))
                )
                df = df.join(daily_mkt, on="date", how="left")
                df = df.with_columns(
                    (pl.col(f"_sub_avg_{h}d") - pl.col(f"_mkt_sub_avg_{h}d"))
                    .rank(method="ordinal", descending=True)
                    .over("date")
                    .alias(persist_col)
                )
                df = df.drop([f"_sub_avg_{h}d", f"_mkt_sub_avg_{h}d"])

        return df

    def _build_primary_label(self, df: pl.DataFrame) -> pl.DataFrame:
        primary_col = "excess_return_5d"
        if primary_col not in df.columns:
            primary_col = "excess_return"
        if primary_col not in df.columns:
            primary_col = "future_return"

        df = df.with_columns(pl.lit(primary_col).alias("label_source"))

        n_bins = 5
        bin_col = "label_rank_bin"
        df = df.with_columns(
            pl.col(primary_col)
            .qcut(n_bins, labels=[str(i) for i in range(n_bins)], allow_duplicates=True)
            .over("date")
            .cast(pl.Utf8)
            .cast(pl.Int32)
            .alias(bin_col)
        )

        rank_col = "label_rank"
        df = df.with_columns(
            pl.col(primary_col)
            .rank(method="ordinal", descending=True)
            .over("date")
            .alias(rank_col)
        )

        pctrank_col = "label_rank_pct"
        df = df.with_columns(
            (pl.col(rank_col) / pl.col(rank_col).max().over("date"))
            .alias(pctrank_col)
        )

        logger.info(f"Primary label: {primary_col} → {bin_col}, {rank_col}, {pctrank_col}")

        return df

    def get_label_summary(self, df: pl.DataFrame) -> None:
        print("\n" + "=" * 80)
        print("Label Engineering Summary")
        print("=" * 80)

        label_groups = {
            "Raw Returns": [c for c in df.columns if c.startswith("future_return")],
            "Excess Returns": [c for c in df.columns if c.startswith("excess_return")],
            "Rank Labels": [c for c in df.columns if c.startswith("rank_") and not c.startswith("rank_label")],
            "Rank Bins": [c for c in df.columns if c.startswith("rank_bin")],
            "Persistence": [c for c in df.columns if c.startswith("persist_")],
            "Primary Label": [c for c in df.columns if c.startswith("label_")],
        }

        for group_name, cols in label_groups.items():
            if not cols:
                continue
            print(f"\n  [{group_name}] ({len(cols)} columns)")
            for col in cols[:5]:
                if col in df.columns:
                    if df[col].dtype == pl.Utf8:
                        print(f"    {col:<35} (string)")
                        continue
                    mean_val = df[col].drop_nulls().mean()
                    std_val = df[col].drop_nulls().std()
                    null_pct = df[col].null_count() / len(df) * 100
                    print(f"    {col:<35} mean={mean_val:>10.4f}  std={std_val:>10.4f}  null={null_pct:.1f}%")
            if len(cols) > 5:
                print(f"    ... and {len(cols) - 5} more")

        print("\n" + "=" * 80)

    def get_training_labels(self) -> Dict[str, str]:
        return {
            "primary_bin": "label_rank_bin",
            "primary_rank": "label_rank",
            "primary_pct": "label_rank_pct",
            "5d_excess": "excess_return_5d",
            "10d_excess": "excess_return_10d",
            "20d_excess": "excess_return_20d",
            "5d_rank_bin": "rank_bin_5d",
            "10d_rank_bin": "rank_bin_10d",
            "20d_rank_bin": "rank_bin_20d",
            "5d_persist": "persist_5d",
            "10d_persist": "persist_10d",
        }
