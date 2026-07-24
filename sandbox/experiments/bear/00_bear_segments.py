"""阶段0: 熊市段定义 + 收盘价矩阵

从 index_daily 读取沪深300/中证1000, 定义熊市时间段;
从 CS 数据获取熊段内所有 symbol, 并行加载前复权 close,
输出 bear_close_matrix.parquet 供后续阶段使用.
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import os
import glob
import multiprocessing as mp
from collections import defaultdict
from datetime import date
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"
TDX_DAILY_DIR = "/home/falltree/tdxraw/daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

N_WORKERS = 4


def load_index_close(symbol_file: str) -> dict:
    """加载指数 日期->收盘价"""
    path = os.path.join(TDX_INDEX_DIR, symbol_file)
    closes = {}
    with open(path, "r", encoding="gbk", errors="ignore") as f:
        lines = f.readlines()
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            d = parts[0].replace("/", "")
            close = float(parts[4])
            closes[d] = close
        except (ValueError, IndexError):
            continue
    return closes


def symbol_to_filename(symbol: str) -> str:
    """股票代码 -> 通达信文件名前缀"""
    if symbol.startswith(("60", "68", "11", "13")):
        return f"SH#{symbol}.txt"
    elif symbol.startswith(("00", "30", "12")):
        return f"SZ#{symbol}.txt"
    elif symbol.startswith(("83", "87", "92", "43", "88", "9")):
        return f"BJ#{symbol}.txt"
    else:
        return f"SZ#{symbol}.txt"


def _load_one_close(args):
    """worker: 加载单只股票 close (返回 list of (symbol, date_str, close))"""
    symbol, tdx_dir = args
    fname = symbol_to_filename(symbol)
    path = os.path.join(tdx_dir, fname)
    rows = []
    if not os.path.exists(path):
        return symbol, rows
    try:
        with open(path, "r", encoding="gbk", errors="ignore") as f:
            lines = f.readlines()
        for line in lines[2:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                d_str = parts[0].replace("/", "")
                close = float(parts[4])
                if close > 0:
                    rows.append((symbol, d_str, close))
            except (ValueError, IndexError):
                continue
    except Exception:
        pass
    return symbol, rows


def main():
    print("=" * 70)
    print(" 阶段0: 熊市段定义 + 收盘价矩阵")
    print("=" * 70)

    # 1. 定义熊市段
    print("\n[1] 加载指数数据...")
    hs300 = load_index_close("SH#000300.txt")
    zz1000 = load_index_close("SH#000852.txt")
    print(f"  沪深300: {len(hs300)} 条, {min(hs300)} ~ {max(hs300)}")
    print(f"  中证1000: {len(zz1000)} 条, {min(zz1000)} ~ {max(zz1000)}")

    def seg_ret(closes, start, end):
        """计算某时间段收益率"""
        sd = start.replace("-", "")
        ed = end.replace("-", "")
        # 找最接近的日期
        start_dk = min((k for k in closes if k >= sd), default=None)
        end_dk = max((k for k in closes if k <= ed), default=None)
        if not start_dk or not end_dk:
            return None, None
        sc = closes[start_dk]
        ec = closes[end_dk]
        return (ec - sc) / sc * 100, (start_dk, end_dk)

    # 熊市段定义 (seg_id, start, end, 描述)
    bear_defs = [
        ("bear_2018", "2018-01-01", "2018-12-31", "2018全年大熊市"),
        ("bear_2022", "2022-01-01", "2022-12-31", "2022全年熊市"),
        ("bear_2023", "2023-01-01", "2023-12-31", "2023阴跌(样外)"),
        ("bear_2015q3", "2015-07-01", "2015-09-30", "2015Q3股灾"),
        ("bear_2022q1", "2022-01-01", "2022-03-31", "2022Q1大跌"),
        ("bear_2022q3", "2022-07-01", "2022-09-30", "2022Q3大跌"),
        ("bear_2018q2", "2018-04-01", "2018-06-30", "2018Q2大跌"),
    ]

    seg_rows = []
    for seg_id, start, end, desc in bear_defs:
        hs_ret, hs_range = seg_ret(hs300, start, end)
        zz_ret, zz_range = seg_ret(zz1000, start, end)
        actual_start = hs_range[0] if hs_range else start.replace("-", "")
        actual_end = hs_range[1] if hs_range else end.replace("-", "")
        seg_rows.append({
            "seg_id": seg_id,
            "start": start,
            "end": end,
            "actual_start": actual_start,
            "actual_end": actual_end,
            "hs300_ret": hs_ret,
            "csi1000_ret": zz_ret,
            "description": desc,
        })
        print(f"  {seg_id}: HS300={hs_ret:.2f}% CSI1000={zz_ret:.2f}% ({desc})")

    seg_df = pl.DataFrame(seg_rows)
    seg_path = BEAR_DIR / "bear_segments.parquet"
    seg_df.write_parquet(str(seg_path))
    print(f"\n  熊市段定义已保存: {seg_path}")

    # 2. 从CS数据获取熊段内所有unique symbol
    print("\n[2] 从CS数据获取熊段内symbol...")
    bear_years = {2015, 2018, 2022, 2023}
    all_symbols = set()
    bear_dates = set()

    for yd in sorted(os.listdir(str(CS_DAILY_DIR))):
        if not yd.startswith("year="):
            continue
        year = int(yd.split("=")[1])
        if year not in bear_years:
            continue
        year_path = CS_DAILY_DIR / yd
        for md in sorted(os.listdir(str(year_path))):
            if not md.startswith("month="):
                continue
            fpath = year_path / md / "data.parquet"
            if not fpath.exists():
                continue
            try:
                df = pl.read_parquet(str(fpath), columns=["symbol", "date"])
                for s in df["symbol"].unique().to_list():
                    all_symbols.add(s)
                for d in df["date"].unique().to_list():
                    bear_dates.add(str(d).replace("-", "")[:8])
            except Exception:
                continue

    symbols = sorted(all_symbols)
    print(f"  熊段内unique symbol数: {len(symbols)}")
    print(f"  熊段内交易日数: {len(bear_dates)}")

    # 保存交易日序列
    sorted_dates = sorted(bear_dates)
    dates_path = BEAR_DIR / "bear_trading_dates.txt"
    with open(str(dates_path), "w") as f:
        for d in sorted_dates:
            f.write(d + "\n")
    print(f"  交易日序列已保存: {dates_path}")

    # 3. 并行加载所有symbol的close
    print(f"\n[3] 并行加载 {len(symbols)} 只股票收盘价 (workers={N_WORKERS})...")
    ctx = mp.get_context("spawn")
    args_list = [(s, TDX_DAILY_DIR) for s in symbols]

    all_rows = []
    found = 0
    with ctx.Pool(N_WORKERS) as pool:
        for i, (sym, rows) in enumerate(pool.imap_unordered(_load_one_close, args_list)):
            if rows:
                all_rows.extend(rows)
                found += 1
            if (i + 1) % 500 == 0:
                print(f"  [{i+1}/{len(symbols)}] 已加载 {found} 只, 累计 {len(all_rows)} 行")

    print(f"  完成: {found}/{len(symbols)} 只股票有数据, 共 {len(all_rows)} 行")

    # 4. 构建close矩阵并保存
    print("\n[4] 构建close矩阵...")
    close_df = pl.DataFrame(
        all_rows,
        schema={"symbol": pl.Utf8, "date": pl.Utf8, "close": pl.Float64},
        orient="row",
    )
    # 转date列为Date类型方便后续join
    close_df = close_df.with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y%m%d").alias("date")
    )
    close_df = close_df.unique(subset=["symbol", "date"]).sort(["symbol", "date"])

    close_path = BEAR_DIR / "bear_close_matrix.parquet"
    close_df.write_parquet(str(close_path))
    print(f"  close矩阵已保存: {close_path}")
    print(f"  行数: {len(close_df)}, symbol数: {close_df['symbol'].n_unique()}, 日期数: {close_df['date'].n_unique()}")
    print(f"  日期范围: {close_df['date'].min()} ~ {close_df['date'].max()}")

    print("\n" + "=" * 70)
    print(" 阶段0完成")
    print("=" * 70)
    print(f"  bear_segments.parquet: {len(seg_df)} 个熊市段")
    print(f"  bear_close_matrix.parquet: {len(close_df)} 行")
    print(f"  bear_trading_dates.txt: {len(sorted_dates)} 个交易日")


if __name__ == "__main__":
    main()
