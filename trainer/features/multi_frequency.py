import polars as pl
from core.logger import Logger
from trainer.loader import aggregate_min60_to_daily

logger = Logger.get_logger("multi_freq_fusion", "trainhub")


class MultiFreqFusion:

    def fuse(self, daily_cs: pl.DataFrame, min60_cs: pl.DataFrame) -> pl.DataFrame:
        if daily_cs is None or daily_cs.is_empty():
            logger.error("Daily CS data is empty")
            return pl.DataFrame()

        if min60_cs is None or min60_cs.is_empty():
            logger.warning("Min60 CS data is empty, returning daily only")
            return daily_cs.clone()

        min60_agg = aggregate_min60_to_daily(min60_cs)
        if min60_agg.is_empty():
            logger.warning("Min60 aggregation produced empty result")
            return daily_cs.clone()

        result = daily_cs.join(min60_agg, on=["symbol", "date"], how="left")
        logger.info(f"Fused daily({len(daily_cs)}) + min60({len(min60_cs)}): {len(result)} rows, {len(result.columns)} columns")
        return result
