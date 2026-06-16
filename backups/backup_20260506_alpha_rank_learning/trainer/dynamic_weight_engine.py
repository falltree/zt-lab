import polars as pl


class DynamicWeightEngine:
    def __init__(self, factor_groups: dict):
        """
        factor_groups:
            {
                "trend": ["zl3", "zl6", "adx"],
                "mean_revert": ["lb", "ub"],
                "vol": ["std", "band_width"]
            }
        """
        self.factor_groups = factor_groups

    def apply(self, df: pl.DataFrame, regime_df: pl.DataFrame):
        df = df.join(regime_df, on="date", how="left")

        # === 方法1: 直接调整alpha_score的权重 ===
        if "alpha_score" in df.columns:
            # 根据regime调整alpha_score的权重
            df = df.with_columns([
                pl.when(pl.col("regime") == "trend")
                  .then(pl.col("alpha_score") * 1.2)
                .when(pl.col("regime") == "range")
                  .then(pl.col("alpha_score") * 1.1)
                .when(pl.col("regime") == "high_vol")
                  .then(pl.col("alpha_score") * 0.9)
                .otherwise(pl.col("alpha_score"))
                .alias("alpha_dyn")
            ])
        else:
            # === 方法2: 如果没有alpha_score，使用因子计算 ===
            all_factor_cols = []
            for group, cols in self.factor_groups.items():
                for c in cols:
                    if c in df.columns:
                        all_factor_cols.append(c)

            if all_factor_cols:
                # 计算各因子组的得分
                group_scores = []
                for group, cols in self.factor_groups.items():
                    valid_cols = [c for c in cols if c in df.columns]
                    if valid_cols:
                        # 对每个因子组计算标准化得分
                        group_sum = pl.sum_horizontal(valid_cols)
                        group_scores.append(group_sum.alias(f"{group}_score"))

                df = df.with_columns(group_scores)

                # 根据regime加权组合
                trend_score = pl.col("trend_score") if "trend_score" in df.columns else pl.lit(0)
                mr_score = pl.col("mean_revert_score") if "mean_revert_score" in df.columns else pl.lit(0)
                vol_score = pl.col("vol_score") if "vol_score" in df.columns else pl.lit(0)

                df = df.with_columns([
                    pl.when(pl.col("regime") == "trend")
                      .then(1.5 * trend_score + 0.7 * mr_score + 0.7 * vol_score)
                    .when(pl.col("regime") == "range")
                      .then(0.7 * trend_score + 1.5 * mr_score + 0.7 * vol_score)
                    .when(pl.col("regime") == "high_vol")
                      .then(0.7 * trend_score + 0.7 * mr_score + 1.5 * vol_score)
                    .otherwise(trend_score + mr_score + vol_score)
                    .alias("alpha_dyn")
                ])
            else:
                df = df.with_columns([pl.lit(0.0).alias("alpha_dyn")])

        return df

