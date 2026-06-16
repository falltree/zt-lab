import polars as pl
from typing import List, Optional
from core.logger import Logger
from trainer.loader import get_factor_columns

logger = Logger.get_logger("alpha_generator", "trainhub")

MAX_ALPHA = 150


class AlphaContinuous:

    def generate(self, df: pl.DataFrame, valid_events: Optional[List[str]] = None) -> pl.DataFrame:
        if valid_events is not None:
            events = valid_events
        else:
            events = [c for c in df.columns if c.startswith("ev_")]

        if not events:
            logger.warning("No event columns found")
            return df

        cont_factors = self._get_continuous_factors(df)
        logger.info(f"Found {len(events)} events, {len(cont_factors)} continuous factors")

        exprs = []

        for e in events:
            exprs.append(pl.col(e).alias(f"a_{e}"))

        n_event_factor = 0
        for e in events:
            for c in cont_factors:
                exprs.append(
                    (pl.col(e).cast(pl.Float64) * pl.col(c)).alias(f"a_{e}_{c}")
                )
                n_event_factor += 1
                if len(exprs) >= MAX_ALPHA:
                    break
            if len(exprs) >= MAX_ALPHA:
                break

        if len(exprs) < MAX_ALPHA:
            for e in events:
                decay = pl.col(e).cast(pl.Int32).rolling_sum(window_size=5).over("symbol")
                exprs.append(decay.alias(f"a_{e}_decay5"))
                if len(exprs) >= MAX_ALPHA:
                    break

        if len(exprs) < MAX_ALPHA:
            for e in events:
                decay = pl.col(e).cast(pl.Int32).rolling_sum(window_size=5).over("symbol").cast(pl.Float64)
                for c in cont_factors:
                    exprs.append(
                        (decay * pl.col(c)).alias(f"a_{e}_decay5_{c}")
                    )
                    if len(exprs) >= MAX_ALPHA:
                        break
                if len(exprs) >= MAX_ALPHA:
                    break

        if len(exprs) > MAX_ALPHA:
            exprs = exprs[:MAX_ALPHA]

        logger.info(f"Generated {len(exprs)} alpha expressions")
        return df.with_columns(exprs)

    def _get_continuous_factors(self, df: pl.DataFrame) -> List[str]:
        registered = set(get_factor_columns())
        exclude = {"date", "symbol", "close", "open", "high", "low", "volume", "amount",
                   "future_return", "label", "regime"}
        ev_cols = {c for c in df.columns if c.startswith("ev_")}
        a_cols = {c for c in df.columns if c.startswith("a_")}
        exclude.update(ev_cols)
        exclude.update(a_cols)

        cont = []
        for c in df.columns:
            if c in exclude:
                continue
            if c.startswith("m60_") or c in registered:
                cont.append(c)
        return cont
