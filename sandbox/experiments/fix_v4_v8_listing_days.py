"""为 V4/V8 top20 parquet 补充上榜天数列 (is_new / consecutive_days / total_days)

逻辑与 Vanguard/v2/2.1 一致:
  - 仅基于 rank <= 20 的上榜历史计算
  - total_days: 近 20 个交易日中该股票上榜天数
  - consecutive_days: 从当日往回连续上榜天数
  - is_new: total_days == 1 (首次上榜)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

from collections import defaultdict
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
FILES = {
    "v4": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v4_top20.parquet",
    "v8": PROJECT_ROOT / "sandbox" / "experiments" / "hunter_v8_top20.parquet",
}


def fix_listing_days(path: Path):
    """为 parquet 文件补充上榜天数列"""
    print(f"=== {path.name} ===")
    df = pl.read_parquet(str(path))
    print(f"  原始: {len(df)} 行, {df['date'].n_unique()} 天")

    # 仅基于 rank <= 20 计算上榜历史
    top20 = df.filter(pl.col("rank") <= 20).select(["date", "symbol"])

    # 构建 history: symbol -> set(date_key)
    history = defaultdict(set)
    trading_dates = set()
    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]
        history[sym].add(dk)
        trading_dates.add(dk)

    sorted_dates = sorted(trading_dates)

    # 为 top20 的每行计算上榜天数
    is_new_map = {}
    consecutive_map = {}
    total_map = {}

    for row in top20.iter_rows(named=True):
        sym = row["symbol"]
        d = row["date"]
        dk = str(d).replace("-", "")[:8]

        hist = history.get(sym, {dk})
        recent_dates = [x for x in sorted_dates if x <= dk][-20:]

        total = sum(1 for x in recent_dates if x in hist)
        consecutive = 0
        for x in reversed(recent_dates):
            if x in hist:
                consecutive += 1
            else:
                break

        key = (sym, d)
        is_new_map[key] = total == 1
        consecutive_map[key] = consecutive
        total_map[key] = total

    # 构建带上榜天数的 DataFrame
    keys = list(is_new_map.keys())
    listing_df = pl.DataFrame({
        "symbol": [k[0] for k in keys],
        "date": [k[1] for k in keys],
        "is_new": [is_new_map[k] for k in keys],
        "consecutive_days": [consecutive_map[k] for k in keys],
        "total_days": [total_map[k] for k in keys],
    })

    # 删除旧的上榜天数列 (如果存在), 避免 join 产生 _right 后缀
    for col in ("is_new", "consecutive_days", "total_days"):
        if col in df.columns:
            df = df.drop(col)

    # left join 回原 DataFrame (rank > 20 的行将得到 null)
    df = df.join(listing_df, on=["symbol", "date"], how="left")
    # rank > 20 的行填充默认值
    df = df.with_columns([
        pl.col("is_new").fill_null(False),
        pl.col("consecutive_days").fill_null(0),
        pl.col("total_days").fill_null(0),
    ])

    df.write_parquet(str(path))

    # 统计
    top20_with = df.filter(pl.col("rank") <= 20)
    n_new = top20_with.filter(pl.col("is_new")).height
    avg_consec = top20_with["consecutive_days"].mean()
    avg_total = top20_with["total_days"].mean()
    print(f"  ✓ 已补充 is_new / consecutive_days / total_days")
    print(f"  首次上榜: {n_new}/{len(top20_with)} ({n_new/len(top20_with)*100:.1f}%)")
    print(f"  平均连续上榜: {avg_consec:.1f} 天")
    print(f"  平均总上榜: {avg_total:.1f} 天")
    print()


if __name__ == "__main__":
    for ver, path in FILES.items():
        if path.exists():
            fix_listing_days(path)
        else:
            print(f"{ver}: 文件不存在 {path}")
