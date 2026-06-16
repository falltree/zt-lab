import polars as pl
from typing import Dict, List, Any
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_generator')


class AlphaGenerator:
    """
    Alpha生成器 - 自动生成结构化组合（优化版）

    核心优化：
    1. 只保留有效事件（传入筛选后的事件列表）
    2. 只生成有意义组合：事件 × 连续因子
    3. 限制总Alpha数量 MAX_ALPHA = 150
    4. 去掉事件×事件无意义组合
    """

    MAX_ALPHA = 150

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.event_prefix = "ev_"
        self.alpha_prefix = "a_"

    def generate(self, df: pl.DataFrame, valid_events: List[str] = None) -> pl.DataFrame:
        """
        生成Alpha组合（优化版）

        Args:
            df: 包含事件因子的DataFrame
            valid_events: 有效事件列表（EventAudit筛选后），如果为None则使用所有事件

        Returns:
            pl.DataFrame: 添加了Alpha列的DataFrame
        """
        if valid_events is not None:
            events = valid_events
        else:
            events = [c for c in df.columns if c.startswith(self.event_prefix)]

        logger.info(f"Found {len(events)} events")

        exclude_cols = {'date', 'symbol_index', 'symbol', 'stock_code',
                        'close', 'open', 'high', 'low', 'volume', 'amount',
                        'future_return', 'label', 'regime'}
        exclude_cols.update(set(events))

        cont_factors = [c for c in df.columns if c not in exclude_cols]
        logger.info(f"Found {len(cont_factors)} continuous factors")

        exprs = []

        # 1️⃣ 单事件Alpha（保留）
        for e in events:
            exprs.append(pl.col(e).alias(f"{self.alpha_prefix}{e}"))

        # 2️⃣ 事件 × 连续因子（核心组合，只保留这个）
        selected_cont = cont_factors[:15]
        for e in events[:12]:
            for c in selected_cont:
                exprs.append(
                    (pl.col(e) * pl.col(c)).alias(f"{self.alpha_prefix}{e}_{c}")
                )

        # 3️⃣ 事件衰减（rolling_sum离散事件→连续信号）
        for e in events[:10]:
            exprs.append(
                pl.col(e)
                .rolling_sum(window_size=5)
                .over("symbol_index")
                .alias(f"{self.alpha_prefix}{e}_decay5")
            )

        # 4️⃣ 事件衰减 × 连续因子
        for e in events[:8]:
            for c in cont_factors[:8]:
                exprs.append(
                    (
                        pl.col(e).rolling_sum(window_size=5).over("symbol_index") * pl.col(c)
                    ).alias(f"{self.alpha_prefix}{e}_decay5_{c}")
                )

        # ❌ 删除：无意义的事件×事件组合（不保留）
        # ❌ 删除：三事件组合（太多冗余）

        logger.info(f"Generated {len(exprs)} raw alpha expressions")

        # 限制总Alpha数量
        if len(exprs) > self.MAX_ALPHA:
            logger.info(f"Limiting to {self.MAX_ALPHA} alphas (from {len(exprs)})")
            exprs = exprs[:self.MAX_ALPHA]

        logger.info(f"Generating {len(exprs)} alpha expressions...")

        return df.with_columns(exprs)

    def generate_with_config(self, df: pl.DataFrame, config: Dict = None) -> pl.DataFrame:
        """使用配置生成Alpha组合"""
        if config is None:
            config = {}

        events = [c for c in df.columns if c.startswith(self.event_prefix)]

        exclude_cols = {'date', 'symbol_index', 'symbol', 'stock_code',
                        'close', 'open', 'high', 'low', 'volume', 'amount',
                        'future_return', 'label', 'regime'}
        exclude_cols.update(set(events))

        cont_factors = [c for c in df.columns if c not in exclude_cols]

        exprs = []

        n_events = config.get('n_events', len(events))
        n_cont = config.get('n_cont', min(15, len(cont_factors)))
        enable_decay = config.get('enable_decay', True)

        # 单事件
        for e in events[:n_events]:
            exprs.append(pl.col(e).alias(f"{self.alpha_prefix}{e}"))

        # 事件 × 连续因子
        for e in events[:min(n_events, 12)]:
            for c in cont_factors[:n_cont]:
                exprs.append(
                    (pl.col(e) * pl.col(c)).alias(f"{self.alpha_prefix}{e}_{c}")
                )

        # 事件衰减
        if enable_decay:
            for e in events[:min(n_events, 10)]:
                exprs.append(
                    pl.col(e)
                    .rolling_sum(window_size=5)
                    .over("symbol_index")
                    .alias(f"{self.alpha_prefix}{e}_decay5")
                )

        if len(exprs) > self.MAX_ALPHA:
            exprs = exprs[:self.MAX_ALPHA]

        logger.info(f"Generating {len(exprs)} alpha expressions with config...")

        return df.with_columns(exprs)

    def get_alpha_list(self, df: pl.DataFrame) -> List[str]:
        """获取所有生成的Alpha名称"""
        return [c for c in df.columns if c.startswith(self.alpha_prefix)]

    def get_alpha_summary(self, df: pl.DataFrame) -> Dict[str, int]:
        """获取Alpha生成摘要"""
        alpha_cols = self.get_alpha_list(df)

        decay_count = sum(1 for c in alpha_cols if '_decay' in c)

        summary = {
            'total_alphas': len(alpha_cols),
            'single_event': sum(1 for c in alpha_cols if c.count('_') == 2),
            'event_factor': sum(1 for c in alpha_cols if '_decay' not in c and c.count('_') > 2),
            'event_decay': decay_count,
        }

        logger.info(f"Alpha Summary: {summary}")
        return summary
