"""
Enhanced Event Engine - ACOS 3.0
增强型L1L2事件引擎: 从33因子挖掘丰富的状态变化事件

事件类型:
  1. State Event (状态事件): 因子当前处于什么状态 (原有101个)
  2. Breakout Event (突破事件): 因子突破关键阈值 (新增~150个)
  3. Cross Event (交叉事件): 因子A上穿/下穿因子B (新增~20个)
  4. Transition Event (转换事件): 状态从X变到Y (新增~200个)

设计原则:
  - 突破事件: 检测因子值从阈值一侧穿越到另一侧
    例如: rsi1从<20突破到>20 (低位突破), rsi1从<50突破到>50 (中位突破)
  - 交叉事件: 检测因子A从<B变为>B (金叉/死叉)
    例如: qd上穿sd (金叉), dif上穿dea (MACD金叉)
  - 转换事件: 检测因子状态从state_i变为state_j
    例如: rsi1从OVERSOLD变为BOUNCE (低位反弹), k从OVERSOLD变为NEUTRAL (低位回升)
  - Combo限制: 不在L1L2层做combo (combo在后续步骤做), 避免组合爆炸

输出: 宽格式 [date, code, event_1, event_2, ...]
  每个event列为float32 intensity值, 0表示未触发
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import polars as pl

from core.logger import Logger

logger = Logger.get_logger("enhanced_event_engine", "trainhub")

# ============================================================
# 突破事件定义: (factor, threshold, direction)
# direction: "up" = 从下方突破, "down" = 从上方跌破
# ============================================================

# 有固定阈值范围的因子 → 突破阈值
_BREAKOUT_FACTORS: Dict[str, List[Tuple[float, str]]] = {
    # RSI: 0-100范围, 关键阈值 20/30/50/70/80
    "rsi1": [(20, "up"), (30, "up"), (50, "up"), (70, "up"), (80, "up"),
             (20, "down"), (30, "down"), (50, "down"), (70, "down"), (80, "down")],
    "rsi2": [(20, "up"), (30, "up"), (50, "up"), (70, "up"), (80, "up"),
             (20, "down"), (30, "down"), (50, "down"), (70, "down"), (80, "down")],
    "rsi3": [(20, "up"), (30, "up"), (50, "up"), (70, "up"), (80, "up"),
             (20, "down"), (30, "down"), (50, "down"), (70, "down"), (80, "down")],
    # KDJ K/D: 0-100范围, 关键阈值 20/50/80
    "k":  [(20, "up"), (50, "up"), (80, "up"), (20, "down"), (50, "down"), (80, "down")],
    "d":  [(20, "up"), (50, "up"), (80, "up"), (20, "down"), (50, "down"), (80, "down")],
    # KDJ J: -20~120范围, 关键阈值 0/50/100
    "j":  [(0, "up"), (50, "up"), (100, "up"), (0, "down"), (50, "down"), (100, "down")],
    # CCI: 典型范围 -200~200, 关键阈值 -100/0/100
    "cci": [(-100, "up"), (0, "up"), (100, "up"), (-100, "down"), (0, "down"), (100, "down")],
    # ADTM: 范围约-1~1, 关键阈值 -0.5/0/0.5
    "adtm": [(-0.5, "up"), (0, "up"), (0.5, "up"), (-0.5, "down"), (0, "down"), (0.5, "down")],
    # BOLL bb: 0~1范围, 关键阈值 0.2/0.5/0.8
    "bb": [(0.2, "up"), (0.5, "up"), (0.8, "up"), (0.2, "down"), (0.5, "down"), (0.8, "down")],
    # MACD dif/dea: 使用0作为关键阈值
    "dif":  [(0, "up"), (0, "down")],
    "dea":  [(0, "up"), (0, "down")],
    "macd": [(0, "up"), (0, "down")],
    # DXQR qd/sd/zd: 使用0作为关键阈值
    "qd": [(0, "up"), (0, "down")],
    "sd": [(0, "up"), (0, "down")],
    "zd": [(0, "up"), (0, "down")],
    # ZLCC: 使用0作为关键阈值
    "zl1":  [(0, "up"), (0, "down")],
    "zl2":  [(0, "up"), (0, "down")],
    "zl3":  [(0, "up"), (0, "down")],
    "zl6":  [(0, "up"), (0, "down")],
    "zl12": [(0, "up"), (0, "down")],
}

# ============================================================
# 交叉事件定义: (factor_a, factor_b, cross_type)
# cross_type: "golden" = A上穿B, "death" = A下穿B
# ============================================================

_CROSS_EVENTS: List[Tuple[str, str, str]] = [
    # DMI: pdi vs mdi
    ("pdi", "mdi", "golden"),   # pdi上穿mdi = 多头趋势
    ("pdi", "mdi", "death"),    # pdi下穿mdi = 空头趋势
    # DXQR: qd vs sd
    ("qd", "sd", "golden"),     # qd上穿sd = 趋势增强
    ("qd", "sd", "death"),      # qd下穿sd = 趋势减弱
    # KDJ: k vs d
    ("k", "d", "golden"),       # K上穿D = KDJ金叉
    ("k", "d", "death"),        # K下穿D = KDJ死叉
    # MACD: dif vs dea
    ("dif", "dea", "golden"),   # DIF上穿DEA = MACD金叉
    ("dif", "dea", "death"),    # DIF下穿DEA = MACD死叉
    # VOL: vol vs mavol5
    ("vol", "mavol5", "golden"),   # 成交量突破5日均量
    ("vol", "mavol5", "death"),    # 成交量跌破5日均量
    # MAVOL: mavol5 vs mavol35
    ("mavol5", "mavol35", "golden"),  # 短期均量上穿长期均量
    ("mavol5", "mavol35", "death"),   # 短期均量下穿长期均量
]

# ============================================================
# 状态转换事件定义: (factor, from_state, to_state)
# 只定义有意义的转换, 不是所有state_i→state_j
# ============================================================

# 从SingleEventEngine的FACTOR_STATES提取有意义的转换
_TRANSITION_EVENTS: List[Tuple[str, str, str]] = [
    # RSI: 低位反弹/高位回落
    ("rsi1", "OVERSOLD", "BOUNCE"),       # 低位反弹
    ("rsi1", "BOUNCE", "NEUTRAL"),        # 反弹确认
    ("rsi1", "NEUTRAL", "OVERBOUGHT"),    # 进入强势
    ("rsi1", "OVERBOUGHT", "COLLAPSE"),   # 高位回落
    ("rsi1", "COLLAPSE", "OVERBOUGHT"),   # 高位企稳
    ("rsi2", "OVERSOLD", "BOUNCE"),
    ("rsi2", "BOUNCE", "NEUTRAL"),
    ("rsi2", "NEUTRAL", "OVERBOUGHT"),
    ("rsi2", "OVERBOUGHT", "COLLAPSE"),
    ("rsi3", "OVERSOLD", "BOUNCE"),
    ("rsi3", "BOUNCE", "NEUTRAL"),
    ("rsi3", "NEUTRAL", "OVERBOUGHT"),
    ("rsi3", "OVERBOUGHT", "COLLAPSE"),
    # KDJ: 低位金叉/高位死叉
    ("k", "OVERSOLD", "NEUTRAL"),         # K从超卖回升
    ("k", "NEUTRAL", "OVERBOUGHT"),       # K进入超买
    ("k", "OVERBOUGHT", "NEUTRAL"),       # K从超买回落
    ("d", "OVERSOLD", "NEUTRAL"),
    ("d", "NEUTRAL", "OVERBOUGHT"),
    ("d", "OVERBOUGHT", "NEUTRAL"),
    ("j", "EXTREME_LOW", "NEUTRAL"),      # J从极端低位回升
    ("j", "NEUTRAL", "EXTREME_HIGH"),     # J进入极端高位
    ("j", "EXTREME_HIGH", "NEUTRAL"),     # J从极端高位回落
    # CCI
    ("cci", "OVERSOLD", "NEUTRAL"),       # CCI从超卖回升
    ("cci", "NEUTRAL", "OVERBOUGHT"),     # CCI进入超买
    ("cci", "OVERBOUGHT", "NEUTRAL"),     # CCI从超买回落
    # ADTM
    ("adtm", "BEARISH", "RECOVERING"),    # 从看空到恢复
    ("adtm", "RECOVERING", "BULLISH"),    # 从恢复到看多
    ("adtm", "BULLISH", "EXHAUSTING"),    # 从看多到过热
    ("adtm", "EXHAUSTING", "BULLISH"),    # 从过热回调
    # VOL
    ("vol", "DRY", "NORMAL"),             # 从缩量到正常
    ("vol", "NORMAL", "SURGE"),           # 从正常到放量
    ("vol", "SURGE", "CLIMAX"),           # 从放量到天量
    ("vol", "CLIMAX", "DECLINE"),         # 从天量到缩量
    # BOLL
    ("band_width", "SQUEEZE", "EXPANDING"),   # 从压缩到扩张
    ("band_width", "EXPANDING", "WIDE"),       # 从扩张到宽幅
    ("band_width", "WIDE", "NORMALIZING"),     # 从宽幅到回归
    ("band_width", "NORMALIZING", "SQUEEZE"),  # 从回归到压缩
    ("bb", "BELOW", "NEUTRAL"),            # 从布林下轨回到中轨
    ("bb", "NEUTRAL", "ABOVE"),            # 从中轨到上轨
    ("bb", "ABOVE", "NEUTRAL"),            # 从上轨回到中轨
    # MACD
    ("dif", "NEGATIVE", "NEUTRAL"),        # DIF从负到中性
    ("dif", "NEUTRAL", "POSITIVE"),        # DIF从中性到正
    ("dif", "POSITIVE", "NEUTRAL"),        # DIF从正到中性
    ("macd", "NEGATIVE", "NEUTRAL"),
    ("macd", "NEUTRAL", "POSITIVE"),
    ("macd", "POSITIVE", "NEUTRAL"),
    # DMI
    ("pdi", "RANGING", "WEAKENING"),       # PDI从盘整到走弱
    ("pdi", "WEAKENING", "TRENDING"),      # PDI从走弱到趋势
    ("pdi", "TRENDING", "WEAKENING"),      # PDI从趋势到走弱
    ("mdi", "RANGING", "WEAKENING"),
    ("mdi", "WEAKENING", "TRENDING"),
    ("mdi", "TRENDING", "WEAKENING"),
    ("adx", "WEAK", "MODERATE"),           # ADX从弱到中
    ("adx", "MODERATE", "STRONG"),         # ADX从中到强
    ("adx", "STRONG", "MODERATE"),         # ADX从强到中
    # DXQR
    ("qd", "FALLING", "NEUTRAL"),          # QD从下降到中性
    ("qd", "NEUTRAL", "RISING"),           # QD从中性到上升
    ("qd", "RISING", "NEUTRAL"),           # QD从上升到中性
    ("sd", "FALLING", "NEUTRAL"),
    ("sd", "NEUTRAL", "RISING"),
    ("sd", "RISING", "NEUTRAL"),
    ("jqd", "WEAK", "NEUTRAL"),
    ("jqd", "NEUTRAL", "STRONG"),
    ("jqd", "STRONG", "NEUTRAL"),
    # ZLCC
    ("zl1", "NEGATIVE", "NEUTRAL"),
    ("zl1", "NEUTRAL", "POSITIVE"),
    ("zl1", "POSITIVE", "NEUTRAL"),
    ("zl3", "NEGATIVE", "NEUTRAL"),
    ("zl3", "NEUTRAL", "POSITIVE"),
    ("zl3", "POSITIVE", "NEUTRAL"),
    # MAVOL
    ("mavol5", "FALLING", "NEUTRAL"),
    ("mavol5", "NEUTRAL", "RISING"),
    ("mavol5", "RISING", "NEUTRAL"),
    ("mavol35", "FALLING", "NEUTRAL"),
    ("mavol35", "NEUTRAL", "RISING"),
    ("mavol35", "RISING", "NEUTRAL"),
]


class EnhancedEventEngine:
    """ACOS 3.0 增强型事件引擎

    在原有State Event基础上, 增加:
    - Breakout Event: 因子突破关键阈值
    - Cross Event: 因子A上穿/下穿因子B
    - Transition Event: 状态从X变到Y

    输出: 宽格式 [date, code, event_1, event_2, ...]
    """

    @staticmethod
    def compute_events(cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算增强型事件 (宽格式)"""
        logger.info(f"Computing enhanced events from {cs_df.height:,} rows")

        fragments = []

        # 1. State Events (原有)
        try:
            from trainer.genome.single_event_engine import (
                FACTOR_STATES, _ORDERED_FACTORS, _EXPR_BUILDERS,
            )
            available = [f for f in _ORDERED_FACTORS if f in cs_df.columns]
            if available:
                all_exprs = []
                for factor in available:
                    builder = _EXPR_BUILDERS.get(factor)
                    if builder is not None:
                        all_exprs.extend(builder())

                if all_exprs:
                    df = cs_df.with_columns(all_exprs)
                    event_exprs = []
                    event_names = []
                    for factor in available:
                        states = FACTOR_STATES.get(factor, [])
                        for si, state_name in enumerate(states):
                            ev_name = f"{factor}_{state_name}"
                            event_names.append(ev_name)
                            event_exprs.append(
                                pl.when(pl.col(f"{factor}_state") == si)
                                .then(pl.col(f"{factor}_intensity"))
                                .otherwise(0.0)
                                .cast(pl.Float32).alias(ev_name)
                            )

                    state_wide = df.with_columns(event_exprs)
                    state_wide = state_wide.select(["date", "symbol"] + event_names)
                    state_wide = state_wide.rename({"symbol": "code"})
                    fragments.append(state_wide)
                    logger.info(f"  State events: {len(event_names)}")
        except Exception as e:
            logger.warning(f"State events failed: {e}")

        # 2. Breakout Events (突破事件)
        try:
            breakout_wide = EnhancedEventEngine._compute_breakout_events(cs_df)
            if not breakout_wide.is_empty():
                fragments.append(breakout_wide)
                n = len([c for c in breakout_wide.columns if c not in ("date", "code")])
                logger.info(f"  Breakout events: {n}")
        except Exception as e:
            logger.warning(f"Breakout events failed: {e}")

        # 3. Cross Events (交叉事件)
        try:
            cross_wide = EnhancedEventEngine._compute_cross_events(cs_df)
            if not cross_wide.is_empty():
                fragments.append(cross_wide)
                n = len([c for c in cross_wide.columns if c not in ("date", "code")])
                logger.info(f"  Cross events: {n}")
        except Exception as e:
            logger.warning(f"Cross events failed: {e}")

        # 4. Transition Events (状态转换事件)
        try:
            trans_wide = EnhancedEventEngine._compute_transition_events(cs_df)
            if not trans_wide.is_empty():
                fragments.append(trans_wide)
                n = len([c for c in trans_wide.columns if c not in ("date", "code")])
                logger.info(f"  Transition events: {n}")
        except Exception as e:
            logger.warning(f"Transition events failed: {e}")

        if not fragments:
            return cs_df.select([
                pl.col("date"),
                pl.col("symbol").alias("code"),
            ])

        # Join all fragments
        result = fragments[0]
        for frag in fragments[1:]:
            result = result.join(frag, on=["date", "code"], how="left")

        # Fill nulls
        event_cols = [c for c in result.columns if c not in ("date", "code")]
        fill_exprs = [pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in event_cols]
        result = result.with_columns(fill_exprs)

        logger.info(f"  Total enhanced events: {len(event_cols)}")
        return result

    @staticmethod
    def _compute_breakout_events(cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算突破事件: 因子突破关键阈值

        突破 = 前一天 factor < threshold, 当天 factor >= threshold (up)
              或 前一天 factor >= threshold, 当天 factor < threshold (down)
        """
        available_factors = {
            f: thresholds
            for f, thresholds in _BREAKOUT_FACTORS.items()
            if f in cs_df.columns
        }

        if not available_factors:
            return pl.DataFrame()

        # 计算前一天的因子值
        df = cs_df.sort(["symbol", "date"])
        shift_exprs = []
        for factor in available_factors:
            shift_exprs.append(
                pl.col(factor).shift(1).over("symbol").alias(f"{factor}_prev")
            )
        df = df.with_columns(shift_exprs)

        # 计算突破事件
        event_exprs = []
        event_names = []
        for factor, thresholds in available_factors.items():
            col = pl.col(factor)
            prev = pl.col(f"{factor}_prev")

            for threshold, direction in thresholds:
                if direction == "up":
                    # 从下方突破: prev < threshold AND cur >= threshold
                    ev_name = f"{factor}_brk_{threshold}_up"
                    event_names.append(ev_name)
                    denom = abs(threshold) + 1e-8
                    expr = pl.when(
                        (prev < threshold) & (col >= threshold) & prev.is_not_null()
                    ).then(
                        # intensity: 突破幅度, 归一化到0-1
                        ((col - threshold) / denom).clip(0.0, 1.0).cast(pl.Float32)
                    ).otherwise(
                        pl.lit(0.0, dtype=pl.Float32)
                    ).alias(ev_name)
                    event_exprs.append(expr)
                else:  # down
                    # 从上方跌破: prev >= threshold AND cur < threshold
                    ev_name = f"{factor}_brk_{threshold}_down"
                    event_names.append(ev_name)
                    denom = abs(threshold) + 1e-8
                    expr = pl.when(
                        (prev >= threshold) & (col < threshold) & prev.is_not_null()
                    ).then(
                        ((threshold - col) / denom).clip(0.0, 1.0).cast(pl.Float32)
                    ).otherwise(
                        pl.lit(0.0, dtype=pl.Float32)
                    ).alias(ev_name)
                    event_exprs.append(expr)

        df = df.with_columns(event_exprs)

        # Select output
        result = df.select(["date", "symbol"] + event_names)
        result = result.rename({"symbol": "code"})

        # Drop prev columns (already excluded by select)
        return result

    @staticmethod
    def _compute_cross_events(cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算交叉事件: 因子A上穿/下穿因子B

        金叉 = 前一天 A < B, 当天 A >= B
        死叉 = 前一天 A >= B, 当天 A < B
        """
        available_crosses = [
            (a, b, ct) for a, b, ct in _CROSS_EVENTS
            if a in cs_df.columns and b in cs_df.columns
        ]

        if not available_crosses:
            return pl.DataFrame()

        df = cs_df.sort(["symbol", "date"])

        # 计算前一天的值
        shift_exprs = []
        cross_factors = set()
        for a, b, _ in available_crosses:
            cross_factors.add(a)
            cross_factors.add(b)
        for f in cross_factors:
            shift_exprs.append(
                pl.col(f).shift(1).over("symbol").alias(f"{f}_prev")
            )
        df = df.with_columns(shift_exprs)

        # 计算交叉事件
        event_exprs = []
        event_names = []
        for factor_a, factor_b, cross_type in available_crosses:
            a = pl.col(factor_a)
            b = pl.col(factor_b)
            a_prev = pl.col(f"{factor_a}_prev")
            b_prev = pl.col(f"{factor_b}_prev")

            if cross_type == "golden":
                # 金叉: prev_a < prev_b AND cur_a >= cur_b
                ev_name = f"{factor_a}_x_{factor_b}_golden"
                event_names.append(ev_name)
                expr = pl.when(
                    (a_prev < b_prev) & (a >= b) & a_prev.is_not_null() & b_prev.is_not_null()
                ).then(
                    # intensity: 交叉幅度
                    ((a - b) / (b.abs() + pl.lit(1e-8))).clip(0.0, 1.0).cast(pl.Float32)
                ).otherwise(
                    pl.lit(0.0, dtype=pl.Float32)
                ).alias(ev_name)
                event_exprs.append(expr)
            else:  # death
                # 死叉: prev_a >= prev_b AND cur_a < cur_b
                ev_name = f"{factor_a}_x_{factor_b}_death"
                event_names.append(ev_name)
                expr = pl.when(
                    (a_prev >= b_prev) & (a < b) & a_prev.is_not_null() & b_prev.is_not_null()
                ).then(
                    ((b - a) / (a.abs() + pl.lit(1e-8))).clip(0.0, 1.0).cast(pl.Float32)
                ).otherwise(
                    pl.lit(0.0, dtype=pl.Float32)
                ).alias(ev_name)
                event_exprs.append(expr)

        df = df.with_columns(event_exprs)

        result = df.select(["date", "symbol"] + event_names)
        result = result.rename({"symbol": "code"})
        return result

    @staticmethod
    def _compute_transition_events(cs_df: pl.DataFrame) -> pl.DataFrame:
        """计算状态转换事件: 因子状态从X变到Y

        需要先计算当前和前一天的state, 然后检测转换
        """
        try:
            from trainer.genome.single_event_engine import (
                FACTOR_STATES, _ORDERED_FACTORS, _EXPR_BUILDERS,
            )
        except ImportError:
            return pl.DataFrame()

        # 只处理有转换定义的因子
        transition_factors = set(f for f, _, _ in _TRANSITION_EVENTS)
        available = [f for f in _ORDERED_FACTORS if f in cs_df.columns and f in transition_factors]

        if not available:
            return pl.DataFrame()

        # 计算当前state
        all_exprs = []
        for factor in available:
            builder = _EXPR_BUILDERS.get(factor)
            if builder is not None:
                all_exprs.extend(builder())

        if not all_exprs:
            return pl.DataFrame()

        df = cs_df.sort(["symbol", "date"])
        df = df.with_columns(all_exprs)

        # 计算前一天的state
        shift_exprs = []
        for factor in available:
            shift_exprs.append(
                pl.col(f"{factor}_state").shift(1).over("symbol").alias(f"{factor}_state_prev")
            )
        df = df.with_columns(shift_exprs)

        # 计算转换事件
        event_exprs = []
        event_names = []

        for factor, from_state, to_state in _TRANSITION_EVENTS:
            if factor not in available:
                continue

            states = FACTOR_STATES.get(factor, [])
            if from_state not in states or to_state not in states:
                continue

            from_idx = states.index(from_state)
            to_idx = states.index(to_state)

            ev_name = f"{factor}_{from_state}_to_{to_state}"
            event_names.append(ev_name)

            cur_state = pl.col(f"{factor}_state")
            prev_state = pl.col(f"{factor}_state_prev")

            expr = pl.when(
                (prev_state == from_idx) & (cur_state == to_idx) & prev_state.is_not_null()
            ).then(
                pl.col(f"{factor}_intensity").cast(pl.Float32)
            ).otherwise(
                pl.lit(0.0, dtype=pl.Float32)
            ).alias(ev_name)
            event_exprs.append(expr)

        if not event_exprs:
            return pl.DataFrame()

        df = df.with_columns(event_exprs)

        result = df.select(["date", "symbol"] + event_names)
        result = result.rename({"symbol": "code"})
        return result
