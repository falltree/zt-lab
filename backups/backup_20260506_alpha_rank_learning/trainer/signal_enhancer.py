import polars as pl


class SignalEnhancer:
    def enhance(self, df: pl.DataFrame):
        # === 排名 ===
        df = df.with_columns([
            pl.col("alpha_dyn")
              .rank("dense", descending=True)
              .over("date")
              .alias("rank")
        ])

        # === 稳定性（过去5天平均排名）===
        df = df.with_columns([
            pl.col("rank")
              .rolling_mean(5)
              .over("symbol_index")
              .alias("rank_stability")
        ])

        # === zscore ===
        df = df.with_columns([
            (
                (pl.col("alpha_dyn") - pl.col("alpha_dyn").mean().over("date"))
                / pl.col("alpha_dyn").std().over("date")
            ).alias("zscore")
        ])

        # === 信号分类 ===
        df = df.with_columns([
            pl.when((pl.col("rank") <= 10) & (pl.col("zscore") > 1))
              .then(pl.lit("🔥 Strong Buy"))

            .when((pl.col("rank") <= 20) & (pl.col("zscore") > 0))
              .then(pl.lit("✅ Buy"))

            .when(pl.col("rank") <= 30)
              .then(pl.lit("⚠️ Watch"))

            .otherwise(pl.lit("❌ Ignore"))
            .alias("signal")
        ])

        return df

