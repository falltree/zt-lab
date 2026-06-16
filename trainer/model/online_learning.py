import numpy as np
import polars as pl
from typing import Dict, List, Optional
from core.logger import Logger
from trainer.model.lgb_ranker import LGBRanker
from trainer.model.rank_label import RankLabel

logger = Logger.get_logger("online_learning", "trainhub")


class OnlineLearning:

    def __init__(
        self,
        recent_weight: float = 3.0,
        decay_halflife_days: int = 60,
    ):
        self.recent_weight = recent_weight
        self.decay_halflife_days = decay_halflife_days

    def compute_sample_weights(
        self,
        df: pl.DataFrame,
        date_col: str = "date",
    ) -> pl.DataFrame:
        if date_col not in df.columns:
            logger.warning(f"Date column '{date_col}' not found")
            return df

        max_date = df[date_col].max()
        df = df.with_columns(
            (max_date - pl.col(date_col)).dt.total_days().alias("_days_ago")
        )

        decay_factor = np.log(2) / self.decay_halflife_days
        days_ago = df["_days_ago"].to_numpy().astype(np.float64)
        weights = np.where(
            days_ago > 0,
            self.recent_weight * np.exp(-decay_factor * days_ago),
            self.recent_weight,
        )
        df = df.with_columns(pl.Series("sample_weight", weights))

        df = df.drop("_days_ago")
        logger.info(f"Sample weights: min={df['sample_weight'].min():.3f}, max={df['sample_weight'].max():.3f}")
        return df

    def incremental_train(
        self,
        existing_model: LGBRanker,
        new_data: pl.DataFrame,
        feature_cols: List[str],
        label_col: str = "rank_bin",
        n_boost_round: int = 50,
    ) -> LGBRanker:
        logger.info(f"Incremental training with {len(new_data)} new samples, {n_boost_round} rounds")

        rank_label = RankLabel(return_col="future_return")
        new_data = rank_label.build(new_data)

        new_data = self.compute_sample_weights(new_data)

        if "sample_weight" in new_data.columns:
            weights = new_data["sample_weight"].to_numpy()
        else:
            weights = None

        ranker = LGBRanker(num_boost_round=n_boost_round, learning_rate=0.01)
        ranker.fit(new_data, label_col=label_col, feature_cols=feature_cols)

        logger.info("Incremental training completed")
        return ranker

    def time_weighted_train(
        self,
        df: pl.DataFrame,
        feature_cols: List[str],
        label_col: str = "rank_bin",
        split_date=None,
    ) -> LGBRanker:
        df = self.compute_sample_weights(df)

        if split_date is not None:
            train_df = df.filter(pl.col("date") < split_date)
            valid_df = df.filter(pl.col("date") >= split_date)
        else:
            dates = sorted(df["date"].unique().to_list())
            n = len(dates)
            split_date = dates[int(n * 0.8)]
            train_df = df.filter(pl.col("date") < split_date)
            valid_df = df.filter(pl.col("date") >= split_date)

        logger.info(f"Time-weighted training: train={len(train_df)}, valid={len(valid_df)}")

        ranker = LGBRanker(num_boost_round=150, learning_rate=0.03)
        ranker.fit(train_df, label_col=label_col, feature_cols=feature_cols, valid_sets=valid_df)

        return ranker
