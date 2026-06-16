import polars as pl
from typing import List, Dict
from utils.logger import AlphaLogger

logger = AlphaLogger('state_encoder')


class StateEncoder:
    """
    状态编码器 - 把连续因子变成"可挖掘状态"

    核心功能：
    1. 横截面分位数编码
    2. 时间序列z-score编码
    3. 变化量编码（delta）
    """

    def __init__(self):
        pass

    def encode(self, df: pl.DataFrame, factor_cols: List[str]) -> pl.DataFrame:
        """
        对因子进行状态编码

        Args:
            df: 输入数据
            factor_cols: 因子列名列表

        Returns:
            添加了状态编码列的DataFrame
        """
        logger.info(f"Encoding {len(factor_cols)} factors...")

        exprs = []
        delta_exprs = []

        for col in factor_cols:
            if col not in df.columns:
                continue

            # 检查列类型，只处理数值列
            dtype = df.schema[col]
            if dtype not in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, 
                            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                            pl.Float32, pl.Float64):
                continue

            # === 1. 分位数（横截面）===
            exprs.append(
                (
                    pl.col(col)
                    .rank("dense").over("date") /
                    pl.count().over("date")
                ).alias(f"{col}_pct")
            )

            # === 2. z-score（时间序列）===
            exprs.append(
                (
                    (pl.col(col) - pl.col(col).rolling_mean(20).over("symbol_index")) /
                    (pl.col(col).rolling_std(20).over("symbol_index") + 1e-8)
                ).alias(f"{col}_z")
            )

            # === 3. delta（变化）===
            delta_expr = (pl.col(col) - pl.col(col).shift(1).over("symbol_index"))
            exprs.append(delta_expr.alias(f"{col}_delta"))

            # === 4. 变化方向（使用delta表达式而非列名）===
            exprs.append(
                pl.when(delta_expr > 0)
                .then(1)
                .when(delta_expr < 0)
                .then(-1)
                .otherwise(0)
                .alias(f"{col}_dir")
            )

        if exprs:
            df = df.with_columns(exprs)

        logger.info(f"Generated {len(exprs)} encoded columns")
        return df

    def get_encoded_cols(self, factor_cols: List[str]) -> List[str]:
        """获取编码后的列名"""
        cols = []
        for col in factor_cols:
            cols.extend([
                f"{col}_pct",
                f"{col}_z",
                f"{col}_delta",
                f"{col}_dir"
            ])
        return cols
