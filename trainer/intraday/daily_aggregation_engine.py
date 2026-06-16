"""
Daily Aggregation Engine — V2核心模块
将intraday event + state + factor聚合为完整的日线上下文特征。

流程:
  min60 factor → IntradayEventEngine → events
  min60 factor → IntradayStateMachine → states
  events + states + daily factor → DailyAggregationEngine → daily context features
"""
import polars as pl
import numpy as np
from typing import List, Dict, Optional
from core.logger import Logger

from trainer.intraday.intraday_event_engine import IntradayEventEngine
from trainer.intraday.intraday_state_machine import IntradayStateMachine

logger = Logger.get_logger("daily_aggregation_engine", "trainhub")


class DailyAggregationEngine:
    """
    日线聚合引擎：将min60数据通过event/state pipeline转化为日线上下文特征。
    这是V2多周期融合的核心——min60不是直接输入，而是先形成状态再聚合。
    """

    def __init__(self):
        self._event_engine = IntradayEventEngine()
        self._state_machine = IntradayStateMachine()

    def generate(self, min60_df: pl.DataFrame) -> pl.DataFrame:
        """
        输入: min60 CS数据 (symbol, date/datetime, 因子列...)
        输出: 日线上下文特征 (symbol, date, ev60_* + st60_* 列)
        """
        if min60_df is None or min60_df.is_empty():
            return pl.DataFrame()

        logger.info(f"DailyAggregationEngine: processing {len(min60_df):,} min60 records")

        # Step 1: 生成日内事件
        daily_events = self._event_engine.generate(min60_df)
        logger.info(f"  Intraday events: {len(daily_events):,} daily rows")

        # Step 2: 生成日内状态
        daily_states = self._state_machine.generate(min60_df)
        logger.info(f"  Intraday states: {len(daily_states):,} daily rows")

        # Step 3: 合并事件和状态
        if daily_events.is_empty() and daily_states.is_empty():
            return pl.DataFrame()

        if daily_events.is_empty():
            return daily_states

        if daily_states.is_empty():
            return daily_events

        # 避免列名冲突（除symbol/date外）
        event_cols = [c for c in daily_events.columns if c not in ("symbol", "date")]
        state_cols = [c for c in daily_states.columns if c not in ("symbol", "date")]

        # 合并
        result = daily_events.join(daily_states, on=["symbol", "date"], how="outer")
        logger.info(f"  Daily context features: {len(result):,} rows, {len(result.columns)} columns")

        return result

    def get_all_feature_columns(self) -> List[str]:
        return self._event_engine.get_event_columns() + self._state_machine.get_state_columns()
