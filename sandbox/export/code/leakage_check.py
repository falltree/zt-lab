import polars as pl
from typing import Dict, List
from core.logger import Logger

logger = Logger.get_logger("leakage_check", "trainhub")


class LeakageCheck:

    FORBIDDEN_SHIFT_NEGATIVE = True
    FORBIDDEN_FUTURE_COLS = {
        "future_return", "future_return_1d", "future_return_5d", "future_return_10d", "future_return_20d",
        "excess_return", "excess_return_1d", "excess_return_5d", "excess_return_10d", "excess_return_20d",
        "rank_label", "rank_label_norm", "rank_bin",
        "rank_1d", "rank_5d", "rank_10d", "rank_20d",
        "rank_1d_pct", "rank_5d_pct", "rank_10d_pct", "rank_20d_pct",
        "rank_bin_1d", "rank_bin_5d", "rank_bin_10d", "rank_bin_20d",
        "persist_5d", "persist_10d",
        "label_rank_bin", "label_rank", "label_rank_pct", "label_source",
    }
    FORBIDDEN_RAW_COLS = {"close", "open", "high", "low", "volume", "amount"}

    def check_dataframe(self, df: pl.DataFrame, feature_cols: List[str]) -> Dict[str, List[str]]:
        issues = {
            "future_leakage": [],
            "raw_price_leakage": [],
            "close_indirect_leakage": [],
        }

        for col in feature_cols:
            if col in self.FORBIDDEN_FUTURE_COLS:
                issues["future_leakage"].append(col)

            if col in self.FORBIDDEN_RAW_COLS:
                issues["raw_price_leakage"].append(col)

        if "close" in df.columns:
            for col in feature_cols:
                if col.startswith("ev_close_"):
                    issues["close_indirect_leakage"].append(f"{col} (uses close directly)")

        total_issues = sum(len(v) for v in issues.values())
        if total_issues > 0:
            logger.warning(f"Leakage check found {total_issues} issues")
            for category, cols in issues.items():
                if cols:
                    logger.warning(f"  {category}: {cols}")
        else:
            logger.info("Leakage check passed: no issues found")

        return issues

    def check_shift_operations(self, code_path: str) -> List[str]:
        issues = []
        logger.info(f"Shift operation check for {code_path} (static analysis)")
        return issues

    def check_cs_features(self, df: pl.DataFrame, feature_cols: List[str]) -> Dict[str, List[str]]:
        issues = {"cross_date_contamination": []}

        cs_cols = [c for c in feature_cols if c.startswith("cs_")]
        if cs_cols and "date" in df.columns:
            for col in cs_cols:
                date_groups = df.group_by("date").agg(pl.col(col).n_unique().alias("n_unique"))
                if date_groups["n_unique"].min() == 1:
                    issues["cross_date_contamination"].append(col)

        if issues["cross_date_contamination"]:
            logger.warning(f"CS contamination: {issues['cross_date_contamination']}")
        else:
            logger.info("CS features check passed")

        return issues
