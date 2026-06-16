"""
Embryo Evaluator - ACOS 2.1-6 胚胎评估器

双目标评估: Survival Value (SV) + Performance Value (PV)
  SV: 稳定性、抗回撤、低换手 — 活得久
  PV: 收益率、IC、Alpha — 跑得快

策略类型分类:
  Conservative: SV >= 0.8
  Aggressive:   PV >= 0.8
  Balanced:     |SV - PV| < 0.15
  Asymmetric:   其他

自然选择:
  per_slice=True:  每个策略类型保留Top 20% (生态多样性)
  per_slice=False: 全局Top 20%
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import polars as pl

from core.execution_guard import ExecutionGuard
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("embryo_evaluator", "trainhub")

# ---------------------------------------------------------------------------
# Strategy classification thresholds (consistent with embryo_generator)
# ---------------------------------------------------------------------------
_SV_CONSERVATIVE = 0.8
_PV_AGGRESSIVE = 0.8
_SV_PV_BALANCED_GAP = 0.15

# ---------------------------------------------------------------------------
# Fitness weights for dual-objective
# ---------------------------------------------------------------------------
_W_SV = 0.5
_W_PV = 0.5

# ---------------------------------------------------------------------------
# IC evaluation parameters
# ---------------------------------------------------------------------------
_MIN_SAMPLE_COUNT = 30
_MIN_DATES_FOR_IC = 10


class EmbryoEvaluator:
    """ACOS 2.1-6 胚胎评估器

    双目标评估: SV (生存价值) + PV (表现价值)
    自然选择: 支持全局选择和按策略切片选择
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        embryo_id: str,
        cs_df: Optional[pl.DataFrame] = None,
    ) -> dict:
        """评估单个胚胎, 返回完整评估结果.

        Args:
            embryo_id: 胚胎ID.
            cs_df: 横截面因子数据 (含 symbol, date, close, ...).

        Returns:
            评估结果字典 {embryo_id, sv, pv, fitness, strategy_type, ...}.
        """
        embryo_df = self._load_embryo_registry()
        if embryo_df.is_empty():
            logger.error("No embryo registry found")
            return {}

        row = embryo_df.filter(pl.col("embryo_id") == embryo_id)
        if row.is_empty():
            logger.error(f"Embryo {embryo_id} not found")
            return {}

        sv, pv = self.evaluate_dual(embryo_id, cs_df)
        strategy = self.classify_strategy_type(sv, pv)
        fitness = _W_SV * sv + _W_PV * pv

        return {
            "embryo_id": embryo_id,
            "survival_score": sv,
            "performance_score": pv,
            "fitness": fitness,
            "strategy_type": strategy,
        }

    def evaluate_batch(
        self,
        embryo_ids: list[str],
        cs_df: Optional[pl.DataFrame] = None,
    ) -> pl.DataFrame:
        """批量评估胚胎.

        Args:
            embryo_ids: 胚胎ID列表.
            cs_df: 横截面因子数据.

        Returns:
            评估结果 DataFrame.
        """
        with ExecutionGuard.enter("embryo_evaluator"):
            logger.info(f"Evaluating {len(embryo_ids)} embryos ...")

            if cs_df is None:
                cs_df = self._load_cs()
            if is_empty(cs_df):
                logger.error("No CS data available for evaluation")
                return pl.DataFrame(schema=self._eval_schema())

            cs_df = self._prepare_forward_returns(cs_df)

            results = []
            for eid in embryo_ids:
                sv, pv = self.evaluate_dual(eid, cs_df)
                strategy = self.classify_strategy_type(sv, pv)
                fitness = _W_SV * sv + _W_PV * pv
                results.append({
                    "embryo_id": eid,
                    "survival_score": sv,
                    "performance_score": pv,
                    "fitness": fitness,
                    "strategy_type": strategy,
                })

            if not results:
                return pl.DataFrame(schema=self._eval_schema())

            eval_df = pl.DataFrame(results, schema=self._eval_schema())

            # Update embryo registry with new scores
            self._update_registry(eval_df)

            logger.info(
                f"Evaluation complete: {len(results)} embryos, "
                f"avg_fitness={eval_df['fitness'].mean():.4f}"
            )
            return eval_df

    def evaluate_dual(
        self,
        embryo_id: str,
        cs_df: Optional[pl.DataFrame] = None,
    ) -> tuple[float, float]:
        """双目标评估, 返回 (SV, PV).

        SV (Survival Value): 衡量稳定性
          - IC稳定性 (IC > 0的比例)
          - 低换手
          - 低回撤

        PV (Performance Value): 衡量表现力
          - 平均IC
          - RankIC
          - ICIR

        Args:
            embryo_id: 胚胎ID.
            cs_df: 横截面因子数据.

        Returns:
            (sv, pv) 元组.
        """
        embryo_df = self._load_embryo_registry()
        if embryo_df.is_empty():
            return 0.0, 0.0

        row = embryo_df.filter(pl.col("embryo_id") == embryo_id)
        if row.is_empty():
            return 0.0, 0.0

        # Get genome list
        genome_list = row["genome_list"][0]
        if isinstance(genome_list, str):
            genome_list = [g.strip() for g in genome_list.strip("[]").split(",") if g.strip()]

        if not genome_list:
            return 0.0, 0.0

        if cs_df is None:
            cs_df = self._load_cs()
        if is_empty(cs_df):
            return 0.0, 0.0

        cs_df = self._prepare_forward_returns(cs_df)

        # Compute combined signal from genome expressions
        # For now, use a simple approach: check which genome factor columns
        # are available in cs_df and compute a weighted signal
        available_factors = [g for g in genome_list if g in cs_df.columns]

        if not available_factors:
            # No direct factor columns — use stored scores as proxy
            stored_sv = row["survival_score"][0] if "survival_score" in row.columns else 0.0
            stored_pv = row["performance_score"][0] if "performance_score" in row.columns else 0.0
            return float(stored_sv or 0.0), float(stored_pv or 0.0)

        # Compute IC-based metrics
        ic_metrics = self._compute_ic_metrics(available_factors, cs_df)

        if ic_metrics is None:
            return 0.0, 0.0

        # SV: stability-weighted (IC stability + low drawdown proxy)
        sv = (
            0.4 * ic_metrics["ic_stability"]
            + 0.3 * min(ic_metrics["ic_ir"] / 2.0, 1.0)  # ICIR capped at 2.0
            + 0.3 * (1.0 - min(ic_metrics["ic_volatility"], 1.0))  # low vol = high SV
        )

        # PV: performance-weighted (mean IC + hit rate)
        pv = (
            0.4 * min(abs(ic_metrics["mean_ic"]) * 10.0, 1.0)  # scale IC to [0,1]
            + 0.3 * ic_metrics["ic_hit_rate"]
            + 0.3 * min(ic_metrics["support"] / 500.0, 1.0)  # support bonus
        )

        # Clamp to [0, 1]
        sv = max(0.0, min(1.0, sv))
        pv = max(0.0, min(1.0, pv))

        return sv, pv

    @staticmethod
    def classify_strategy_type(sv: float, pv: float) -> str:
        """根据SV/PV分类策略类型.

        Args:
            sv: Survival Value.
            pv: Performance Value.

        Returns:
            策略类型: Conservative / Aggressive / Balanced / Asymmetric.
        """
        if sv >= _SV_CONSERVATIVE:
            return "Conservative"
        if pv >= _PV_AGGRESSIVE:
            return "Aggressive"
        if abs(sv - pv) < _SV_PV_BALANCED_GAP:
            return "Balanced"
        return "Asymmetric"

    def select_top(
        self,
        embryo_df: pl.DataFrame,
        top_pct: float = 0.2,
        per_slice: bool = True,
    ) -> pl.DataFrame:
        """自然选择 — 保留Top胚胎.

        Args:
            embryo_df: 胚胎 DataFrame (需含 fitness, strategy_type 列).
            top_pct: 保留比例 (默认20%).
            per_slice: True=按策略类型分别选择, False=全局选择.

        Returns:
            存活胚胎 DataFrame.
        """
        if embryo_df.is_empty():
            return embryo_df

        if per_slice:
            return self._select_top_per_slice(embryo_df, top_pct)
        return self._select_top_global(embryo_df, top_pct)

    # ------------------------------------------------------------------
    # Internal: Selection strategies
    # ------------------------------------------------------------------

    def _select_top_per_slice(
        self, embryo_df: pl.DataFrame, top_pct: float
    ) -> pl.DataFrame:
        """按策略类型分别选择Top胚胎 (生态多样性).

        每个strategy_type保留Top top_pct, 确保各策略类型都有代表.

        Args:
            embryo_df: 胚胎 DataFrame.
            top_pct: 保留比例.

        Returns:
            存活胚胎 DataFrame.
        """
        slices = []

        for strategy in ["Conservative", "Aggressive", "Balanced", "Asymmetric"]:
            slice_df = embryo_df.filter(pl.col("strategy_type") == strategy)
            if slice_df.is_empty():
                continue

            n_keep = max(1, int(slice_df.height * top_pct))
            top_slice = slice_df.sort("fitness", descending=True).head(n_keep)
            slices.append(top_slice)

            logger.info(
                f"  {strategy}: {slice_df.height} → {top_slice.height} "
                f"(top {top_pct:.0%})"
            )

        if not slices:
            return pl.DataFrame(schema=embryo_df.schema)

        result = pl.concat(slices, how="diagonal_relaxed")
        logger.info(
            f"Per-slice selection: {embryo_df.height} → {result.height} embryos"
        )
        return result

    def _select_top_global(
        self, embryo_df: pl.DataFrame, top_pct: float
    ) -> pl.DataFrame:
        """全局选择Top胚胎.

        不区分策略类型, 全局按fitness排序取Top.

        Args:
            embryo_df: 胚胎 DataFrame.
            top_pct: 保留比例.

        Returns:
            存活胚胎 DataFrame.
        """
        n_keep = max(1, int(embryo_df.height * top_pct))
        result = embryo_df.sort("fitness", descending=True).head(n_keep)

        logger.info(
            f"Global selection: {embryo_df.height} → {result.height} embryos "
            f"(top {top_pct:.0%})"
        )
        return result

    # ------------------------------------------------------------------
    # Internal: IC computation
    # ------------------------------------------------------------------

    def _compute_ic_metrics(
        self, factors: list[str], cs_df: pl.DataFrame
    ) -> Optional[dict]:
        """计算IC相关指标.

        Args:
            factors: 因子名称列表.
            cs_df: 横截面数据 (含 fwd_ret_5d).

        Returns:
            IC指标字典, 或 None.
        """
        if "fwd_ret_5d" not in cs_df.columns:
            logger.warning("No fwd_ret_5d column for IC computation")
            return None

        # Compute combined signal: simple average of available factors
        signal_expr = (
            pl.concat_list([pl.col(f).fill_null(0) for f in factors])
            .list.mean()
            .alias("_embryo_signal")
        )

        df = cs_df.with_columns(signal_expr)

        # Compute daily rank IC
        symbol_col = "symbol" if "symbol" in df.columns else "code"
        dates = df.select("date").unique().sort("date").to_series().to_list()

        daily_ics = []
        for date_val in dates:
            day_slice = df.filter(pl.col("date") == date_val)
            if day_slice.height < _MIN_SAMPLE_COUNT:
                continue

            signal = day_slice["_embryo_signal"].to_numpy()
            ret = day_slice["fwd_ret_5d"].to_numpy()

            # Remove NaN
            valid = ~(np.isnan(signal) | np.isnan(ret))
            if valid.sum() < _MIN_SAMPLE_COUNT:
                continue

            sig_v = signal[valid]
            ret_v = ret[valid]

            # Rank
            sig_rank = np.argsort(np.argsort(sig_v)).astype(np.float64)
            ret_rank = np.argsort(np.argsort(ret_v)).astype(np.float64)

            corr = np.corrcoef(sig_rank, ret_rank)[0, 1]
            if not np.isnan(corr):
                daily_ics.append(corr)

        if len(daily_ics) < _MIN_DATES_FOR_IC:
            return None

        mean_ic = float(np.mean(daily_ics))
        ic_std = float(np.std(daily_ics))
        ic_ir = mean_ic / (ic_std + 1e-10)
        ic_stability = float(np.mean([1 if ic > 0 else 0 for ic in daily_ics]))
        ic_hit_rate = float(np.mean([1 if ic > 0.02 else 0 for ic in daily_ics]))
        ic_volatility = ic_std / (abs(mean_ic) + 1e-10)

        return {
            "mean_ic": mean_ic,
            "ic_std": ic_std,
            "ic_ir": ic_ir,
            "ic_stability": ic_stability,
            "ic_hit_rate": ic_hit_rate,
            "ic_volatility": min(ic_volatility, 2.0),
            "support": len(daily_ics),
        }

    # ------------------------------------------------------------------
    # Internal: Data loading & helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_embryo_registry() -> pl.DataFrame:
        """加载胚胎注册表."""
        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        if PathGuard.exists(path):
            return PathGuard.read_parquet(path)
        return pl.DataFrame()

    @staticmethod
    def _load_cs() -> pl.DataFrame:
        """加载横截面因子数据."""
        cs_path = PathGuard.get_cs_path("daily")
        if not PathGuard.exists(cs_path):
            return pl.DataFrame()
        parquet_files = sorted(cs_path.glob("**/data.parquet"))
        if not parquet_files:
            return pl.DataFrame()
        dfs = [PathGuard.read_parquet(f) for f in parquet_files]
        return pl.concat(dfs, how="diagonal_relaxed")

    @staticmethod
    def _prepare_forward_returns(cs_df: pl.DataFrame) -> pl.DataFrame:
        """准备前向收益列."""
        if "fwd_ret_5d" in cs_df.columns:
            return cs_df

        if "close" not in cs_df.columns:
            return cs_df

        symbol_col = "symbol" if "symbol" in cs_df.columns else "code"
        cs_df = cs_df.sort([symbol_col, "date"])
        cs_df = cs_df.with_columns(
            (pl.col("close").shift(-5).over(symbol_col) / pl.col("close") - 1)
            .alias("fwd_ret_5d")
        )
        return cs_df

    def _update_registry(self, eval_df: pl.DataFrame) -> None:
        """用评估结果更新胚胎注册表."""
        registry = self._load_embryo_registry()
        if registry.is_empty():
            return

        # Join evaluation results into registry
        eval_cols = ["embryo_id", "survival_score", "performance_score", "fitness", "strategy_type"]
        eval_subset = eval_df.select(eval_cols)

        # Drop old score columns from registry before joining
        registry = registry.drop(
            [c for c in ["survival_score", "performance_score", "fitness", "strategy_type"]
             if c in registry.columns]
        )

        updated = registry.join(eval_subset, on="embryo_id", how="left")

        # Save updated registry
        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        PathGuard.write_parquet(updated, path)
        logger.info(f"Updated {updated.height} embryos in registry")

    @staticmethod
    def _eval_schema() -> dict:
        """评估结果Schema."""
        return {
            "embryo_id": pl.Utf8,
            "survival_score": pl.Float64,
            "performance_score": pl.Float64,
            "fitness": pl.Float64,
            "strategy_type": pl.Utf8,
        }


def is_empty(df: pl.DataFrame) -> bool:
    """Check if a DataFrame is empty or None."""
    return df is None or df.is_empty()
