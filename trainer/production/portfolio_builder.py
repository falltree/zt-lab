import numpy as np
import polars as pl
from typing import Dict, List, Optional, Set
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("portfolio_builder", "trainhub")

ST_PREFIXES = ("ST", "*ST", "S*ST", "SST")
LIMIT_UP_SUFFIX = "涨停"
LIMIT_DOWN_SUFFIX = "跌停"


class PortfolioBuilder:

    def __init__(
        self,
        max_industry_pct: float = 0.20,
        min_turnover_amount: float = 5000,
        max_volatility_pct: float = 0.95,
        max_single_weight: float = 0.10,
        n_portfolio: int = 20,
    ):
        self.max_industry_pct = max_industry_pct
        self.min_turnover_amount = min_turnover_amount
        self.max_volatility_pct = max_volatility_pct
        self.max_single_weight = max_single_weight
        self.n_portfolio = n_portfolio

    def build(
        self,
        top_pred: pl.DataFrame,
        cs_df: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        if top_pred.is_empty():
            return top_pred

        filtered = top_pred
        n_before = len(filtered)

        filtered = self._filter_st(filtered)
        logger.info(f"  ST filter: {n_before} → {len(filtered)}")
        n_before = len(filtered)

        if cs_df is not None:
            filtered = self._filter_liquidity(filtered, cs_df)
            logger.info(f"  Liquidity filter: {n_before} → {len(filtered)}")
            n_before = len(filtered)

            filtered = self._filter_volatility(filtered, cs_df)
            logger.info(f"  Volatility filter: {n_before} → {len(filtered)}")
            n_before = len(filtered)

            filtered = self._filter_limit_up(filtered, cs_df)
            logger.info(f"  Limit-up/down filter: {n_before} → {len(filtered)}")
            n_before = len(filtered)

        filtered = self._apply_industry_constraint(filtered, cs_df)
        logger.info(f"  Industry constraint: {n_before} → {len(filtered)}")

        filtered = self._apply_weight_constraint(filtered)
        filtered = filtered.head(self.n_portfolio)

        logger.info(f"  Final portfolio: {len(filtered)} stocks")
        return filtered

    def _filter_st(self, df: pl.DataFrame) -> pl.DataFrame:
        if "symbol" not in df.columns:
            return df

        if "name" in df.columns:
            return df.filter(
                ~pl.col("name").str.to_uppercase().str.starts_with("ST")
            )

        st_codes = self._get_st_codes()
        if st_codes:
            return df.filter(~pl.col("symbol").is_in(st_codes))

        return df

    def _filter_liquidity(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
        if "symbol" not in cs_df.columns or "date" not in cs_df.columns:
            return pred_df

        latest_date = cs_df["date"].max()
        latest_cs = cs_df.filter(pl.col("date") == latest_date)

        liquidity_cols = []
        if "amount" in latest_cs.columns:
            liquidity_cols.append(("amount", pl.col("amount").median()))
        elif "vol" in latest_cs.columns and "close" in latest_cs.columns:
            liquidity_cols.append(("amount", (pl.col("vol") * pl.col("close")).median()))

        if not liquidity_cols:
            return pred_df

        liquidity_df = latest_cs.group_by().agg(
            [col.alias(f"median_{name}") for name, col in liquidity_cols]
        )

        if liquidity_df.is_empty():
            return pred_df

        median_amount = liquidity_df[f"median_{liquidity_cols[0][0]}"][0]
        threshold = max(median_amount * 0.1, self.min_turnover_amount)

        stock_liquidity = latest_cs.select(["symbol", liquidity_cols[0][0].alias("turnover")])
        liquid_symbols = stock_liquidity.filter(pl.col("turnover") >= threshold)["symbol"].to_list()

        return pred_df.filter(pl.col("symbol").is_in(liquid_symbols))

    def _filter_volatility(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
        if "symbol" not in cs_df.columns or "close" not in cs_df.columns:
            return pred_df

        latest_date = cs_df["date"].max()
        recent_cs = cs_df.filter(pl.col("date") >= latest_date - pl.duration(days=30))

        if recent_cs.is_empty():
            return pred_df

        vol_df = recent_cs.group_by("symbol").agg(
            (pl.col("close").pct_change().std() * np.sqrt(252)).alias("annual_vol")
        )

        if vol_df.is_empty():
            return pred_df

        vol_threshold = vol_df["annual_vol"].quantile(self.max_volatility_pct)
        low_vol_symbols = vol_df.filter(pl.col("annual_vol") <= vol_threshold)["symbol"].to_list()

        return pred_df.filter(pl.col("symbol").is_in(low_vol_symbols))

    def _filter_limit_up(self, pred_df: pl.DataFrame, cs_df: pl.DataFrame) -> pl.DataFrame:
        if "symbol" not in cs_df.columns or "close" not in cs_df.columns:
            return pred_df

        latest_date = cs_df["date"].max()
        latest_cs = cs_df.filter(pl.col("date") == latest_date)

        if latest_cs.is_empty() or "pct_chg" not in latest_cs.columns:
            if all(c in latest_cs.columns for c in ["open", "close", "high", "low"]):
                latest_cs = latest_cs.with_columns(
                    ((pl.col("close") - pl.col("close").shift(1).over("symbol"))
                     / (pl.col("close").shift(1).over("symbol") + 1e-10) * 100).alias("pct_chg")
                )
            else:
                return pred_df

        if "pct_chg" not in latest_cs.columns:
            return pred_df

        tradable = latest_cs.filter(
            (pl.col("pct_chg") < 9.5) & (pl.col("pct_chg") > -9.5)
        )
        tradable_symbols = set(tradable["symbol"].to_list())

        return pred_df.filter(pl.col("symbol").is_in(tradable_symbols))

    def _apply_industry_constraint(
        self,
        pred_df: pl.DataFrame,
        cs_df: Optional[pl.DataFrame],
    ) -> pl.DataFrame:
        if cs_df is None or "industry" not in cs_df.columns:
            return pred_df

        latest_date = cs_df["date"].max()
        industry_map = (
            cs_df.filter(pl.col("date") == latest_date)
            .select(["symbol", "industry"])
            .unique(subset=["symbol"])
        )

        pred_with_industry = pred_df.join(industry_map, on="symbol", how="left")
        if pred_with_industry.is_empty() or "industry" not in pred_with_industry.columns:
            return pred_df

        max_per_industry = max(1, int(self.n_portfolio * self.max_industry_pct))

        result = (
            pred_with_industry
            .sort("score", descending=True)
            .group_by("industry")
            .head(max_per_industry)
            .sort("score", descending=True)
        )

        return result.drop("industry")

    def _apply_weight_constraint(self, df: pl.DataFrame) -> pl.DataFrame:
        if "score" not in df.columns or df.is_empty():
            return df

        scores = df["score"].to_numpy()
        total_score = np.sum(np.maximum(scores, 0))
        if total_score <= 0:
            return df

        weights = np.maximum(scores, 0) / total_score
        max_weight_idx = np.argmax(weights)

        if weights[max_weight_idx] > self.max_single_weight:
            capped = np.minimum(weights, self.max_single_weight)
            residual = 1.0 - np.sum(capped)
            others = capped < self.max_single_weight
            if others.any() and residual > 0:
                capped[others] += residual * (capped[others] / (capped[others].sum() + 1e-10))

            df = df.with_columns(pl.Series("weight", np.round(capped, 4)))

        return df

    def _get_st_codes(self) -> Set[str]:
        st_codes = set()
        raw_dir = PathGuard.get_project_root().parent / "tdxraw" / "daily"
        if not raw_dir.exists():
            return st_codes

        for f in raw_dir.glob("*.txt"):
            try:
                name_part = f.stem.split("#")[-1] if "#" in f.stem else ""
                if not name_part:
                    continue
            except Exception:
                continue

        return st_codes
