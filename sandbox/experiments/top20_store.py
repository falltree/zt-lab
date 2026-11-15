"""Top20 结果文件的安全合并工具

背景 (2026-10-19 踩坑):
  replay 命令若直接 `write_parquet(固定路径)` 会全量覆盖该文件, 把命令日期段
  之外的历史数据一并抹掉。例如只 replay 2026-10-14~10-16, 会导致 2022-01-01
  至 10-13 的全部选股结果丢失。

本模块提供 merge_replay_result: 仅替换"新数据自身覆盖到的日期", 保留其余历史日期。
与 V4/V8/Vanguard replay 中已有的"按 replay 日期集合过滤后拼接"逻辑语义一致,
但无需显式传入日期范围 (直接使用新数据的日期集合)。
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

from pathlib import Path

import polars as pl

from core.logger import Logger

logger = Logger.get_logger("top20_store", "trainhub")


def merge_replay_result(output_path, new_df: pl.DataFrame) -> pl.DataFrame:
    """将 replay 新结果增量合并进已有 parquet 文件。

    仅移除已有文件中与 new_df 同日期的行, 再拼接 new_df;
    new_df 日期段之外的历史数据被完整保留。

    Args:
        output_path: 已有 parquet 路径 (Path 或 str)
        new_df: 本次 replay 生成的数据 (必须含 date 列)

    Returns:
        合并后的 DataFrame; 若已有文件不存在/为空/读取失败, 返回 new_df
    """
    if new_df is None or new_df.is_empty() or "date" not in new_df.columns:
        return new_df

    output_path = Path(output_path)
    if not output_path.exists():
        return new_df

    try:
        existing = pl.read_parquet(str(output_path))
        if existing.is_empty() or "date" not in existing.columns:
            return new_df

        new_dates = (
            new_df.select(pl.col("date").cast(pl.Utf8).str.slice(0, 10))
            .unique()["date"]
            .to_list()
        )
        if not new_dates:
            return new_df

        kept = existing.filter(
            ~pl.col("date").cast(pl.Utf8).str.slice(0, 10).is_in(new_dates)
        )
        combined = pl.concat([kept, new_df], how="diagonal_relaxed")
        return combined
    except Exception as e:
        logger.warning(f"merge_replay_result 合并失败, 仅保留新数据: {e}")
        return new_df
