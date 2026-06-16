import polars as pl
from typing import Dict, List, Any, Optional
from core.logger import Logger

logger = Logger.get_logger("alpha_audit", "trainhub")


class AlphaAudit:

    def __init__(self, config: Dict = None):
        self.config = config or {}

        self.min_ic_mean_cont = self.config.get("min_ic_mean_cont", 0.02)
        self.min_ic_ir_cont = self.config.get("min_ic_ir_cont", 0.5)

        self.min_ic_mean_event = self.config.get("min_ic_mean_event", 0.005)
        self.min_pos_rate_event = self.config.get("min_pos_rate_event", 0.55)
        self.min_count_event = self.config.get("min_count_event", 1000)

        self.min_ic_mean_combo = self.config.get("min_ic_mean_combo", 0.03)
        self.min_ic_ir_combo = self.config.get("min_ic_ir_combo", 0.8)

    def filter(self, ic_df: pl.DataFrame, alpha_type_col: Optional[str] = None) -> pl.DataFrame:
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Auditing {ic_df.height} alphas with layered criteria...")

        if alpha_type_col and alpha_type_col in ic_df.columns:
            return self._filter_by_type(ic_df, alpha_type_col)
        else:
            return self._filter_by_inference(ic_df)

    def _filter_by_type(self, ic_df: pl.DataFrame, type_col: str) -> pl.DataFrame:
        filtered = ic_df.filter(
            (
                (pl.col(type_col) == "continuous")
                & (pl.col("ic_mean") > self.min_ic_mean_cont)
                & (pl.col("ic_ir") > self.min_ic_ir_cont)
            )
            | (
                (pl.col(type_col) == "event")
                & (pl.col("ic_mean") > self.min_ic_mean_event)
                & (pl.col("pos_rate") > self.min_pos_rate_event)
                & (pl.col("n_days") > self.min_count_event)
            )
        )

        logger.info(f"After layered filter: {filtered.height} alphas passed")
        return filtered

    def _filter_by_inference(self, ic_df: pl.DataFrame) -> pl.DataFrame:
        alpha_types = []
        for alpha in ic_df["alpha"].to_list():
            if self._is_event_alpha(alpha):
                alpha_types.append("event")
            else:
                alpha_types.append("continuous")

        type_df = pl.DataFrame({
            "alpha": ic_df["alpha"].to_list(),
            "alpha_type": alpha_types,
        })

        merged = ic_df.join(type_df, on="alpha")
        return self._filter_by_type(merged, "alpha_type")

    def _is_event_alpha(self, alpha: str) -> bool:
        event_prefixes = ["ev_", "a_ev_"]
        return any(alpha.startswith(p) for p in event_prefixes)

    def filter_loose(self, ic_df: pl.DataFrame, top_k: int = 100) -> pl.DataFrame:
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Loose pre-filter: keeping top {top_k} alphas...")

        loose_filter = (
            (pl.col("ic_mean") > 0.003)
            & (pl.col("pos_rate") > 0.50)
            & (pl.col("n_days") > 100)
        )

        filtered = ic_df.filter(loose_filter)

        if filtered.height > top_k:
            filtered = filtered.sort("ic_ir", descending=True).head(top_k)

        if filtered.height < 5 and ic_df.height >= 5:
            logger.warning("Loose filter too strict, using top alphas by IR...")
            filtered = ic_df.sort("ic_ir", descending=True).head(top_k)

        logger.info(f"After loose filter: {filtered.height} alphas")
        return filtered

    def evaluate_combo(
        self,
        df: pl.DataFrame,
        alpha_list: List[str],
        combo_name: str = "alpha_combo",
        label_col: str = "label",
    ) -> Dict[str, Any]:
        logger.info(f"Evaluating combo of {len(alpha_list)} alphas...")

        if len(alpha_list) == 0:
            return {}

        actual_label = label_col
        if label_col not in df.columns:
            if "future_return" in df.columns:
                actual_label = "future_return"
            else:
                logger.error(f"Label column '{label_col}' not found and no 'future_return'")
                return {}

        combo_expr = pl.sum_horizontal([pl.col(c) for c in alpha_list]).alias(combo_name)
        df = df.with_columns([combo_expr])

        ic_by_date = (
            df.group_by("date")
            .agg([
                pl.corr(combo_name, actual_label).alias("ic")
            ])
            .filter(pl.col("ic").is_not_nan())
        )

        if ic_by_date.height < 10:
            return {}

        ic_mean = ic_by_date["ic"].mean()
        ic_std = ic_by_date["ic"].std()
        ic_ir = ic_mean / (ic_std + 1e-8)
        pos_rate = (ic_by_date["ic"] > 0).mean()
        n_days = ic_by_date.height

        result = {
            "combo_ic_mean": ic_mean,
            "combo_ic_std": ic_std,
            "combo_ic_ir": ic_ir,
            "combo_pos_rate": pos_rate,
            "combo_n_days": n_days,
            "pass_combo": ic_mean > self.min_ic_mean_combo and ic_ir > self.min_ic_ir_combo,
            "n_alphas_in_combo": len(alpha_list),
        }

        logger.info(f"Combo: IC={ic_mean:.4f}, IR={ic_ir:.4f}, PosRate={pos_rate:.1%}, Pass={result['pass_combo']}")
        return result

    def audit_with_multi_round_combo(
        self,
        df: pl.DataFrame,
        ic_df: pl.DataFrame,
        top_k: int = 20,
        label_col: str = "label",
    ) -> Dict[str, Any]:
        if ic_df.is_empty():
            return {"final_alphas": pl.DataFrame(), "combo_results": []}

        loose_filtered = self.filter_loose(ic_df, top_k=100)
        if loose_filtered.height < 5:
            return {
                "final_alphas": loose_filtered,
                "combo_results": [],
                "selected_strategy": "loose_only",
            }

        combo_results = []
        best_combo = None
        best_alpha_list = None

        rounds = [
            (20, "ic_ir", "top20_by_ic_ir"),
            (30, "ic_ir", "top30_by_ic_ir"),
            (10, "ic_ir", "top10_by_ic_ir"),
            (20, "ic_mean", "top20_by_ic_mean"),
            (15, "ic_ir", "top15_by_ic_ir"),
        ]

        for n, sort_col, strategy in rounds:
            subset = loose_filtered.sort(sort_col, descending=True).head(n)
            alpha_list = subset["alpha"].to_list()
            combo_result = self.evaluate_combo(df, alpha_list, f"combo_{strategy}", label_col)
            combo_results.append({
                "round": len(combo_results) + 1,
                "strategy": strategy,
                "n_alphas": len(alpha_list),
                **combo_result,
            })

            if combo_result.get("pass_combo"):
                best_combo = combo_result
                best_alpha_list = alpha_list
                break

        if best_alpha_list:
            final_df = loose_filtered.filter(pl.col("alpha").is_in(best_alpha_list))
            selected_strategy = combo_results[-1]["strategy"]
        else:
            final_df = loose_filtered.sort("ic_ir", descending=True).head(10)
            selected_strategy = "manual_review"
            logger.warning("All rounds failed. Returning top 10 for manual review.")

        return {
            "final_alphas": final_df,
            "combo_results": combo_results,
            "best_combo": best_combo,
            "selected_strategy": selected_strategy,
            "loose_filtered_count": loose_filtered.height,
        }

    def audit(self, df: pl.DataFrame, ic_df: pl.DataFrame, label_col: str = "future_return") -> Dict:
        result = self.audit_with_multi_round_combo(df, ic_df, label_col=label_col)
        return result
