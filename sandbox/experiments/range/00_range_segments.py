"""阶段00: 震荡段识别 + 收盘价矩阵

从 regime_map.json 的 sideways 标签识别震荡时间段,
用 HS300/CSI1000 指数验证, 并行加载前复权 close.

输出:
  range_segments.parquet     [seg_id, start, end, n_days, split, hs300_ret, csi1000_ret]
  range_close_matrix.parquet [symbol, date, close]
  range_trading_dates.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import os
import json
import multiprocessing as mp
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"
TDX_DAILY_DIR = "/home/falltree/tdxraw/daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
REGIME_MAP_PATH = PROJECT_ROOT / "storage" / "regime_map" / "regime_map.json"

N_WORKERS = 4
MIN_DAYS = 15
OOS_CUTOFF = date(2023, 1, 1)
MAX_GAP_DAYS = 3


def load_index_close(symbol_file: str) -> dict:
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
    if symbol.startswith(("60", "68", "11", "13")):
        return f"SH#{symbol}.txt"
    elif symbol.startswith(("00", "30", "12")):
        return f"SZ#{symbol}.txt"
    elif symbol.startswith(("83", "87", "92", "43", "88", "9")):
        return f"BJ#{symbol}.txt"
    else:
        return f"SZ#{symbol}.txt"


def _load_one_close(args):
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


def load_sideways_dates() -> list:
    """从 regime_map.json 加载 sideways 日期"""
    with open(str(REGIME_MAP_PATH), "r", encoding="utf-8") as f:
        regime_map = json.load(f)
    sideways_dates = []
    for date_str, regime in regime_map.items():
        if regime == "sideways":
            try:
                d = datetime.strptime(date_str.split()[0], "%Y-%m-%d").date()
                sideways_dates.append(d)
            except ValueError:
                continue
    sideways_dates.sort()
    print(f"  regime_map.json: {len(regime_map)} 总天数, {len(sideways_dates)} sideways 天")
    return sideways_dates


def group_into_segments(dates: list, max_gap: int = MAX_GAP_DAYS) -> list:
    """将连续日期分组 (间隔 ≤ max_gap 自然日)"""
    if not dates:
        return []
    segments = []
    current = [dates[0]]
    for i in range(1, len(dates)):
        gap = (dates[i] - dates[i - 1]).days
        if gap <= max_gap:
            current.append(dates[i])
        else:
            segments.append(current)
            current = [dates[i]]
    segments.append(current)
    return segments


def seg_ret(closes: dict, start: date, end: date):
    """计算某时间段指数收益率"""
    sd = start.strftime("%Y%m%d")
    ed = end.strftime("%Y%m%d")
    start_dk = min((k for k in closes if k >= sd), default=None)
    end_dk = max((k for k in closes if k <= ed), default=None)
    if not start_dk or not end_dk:
        return None
    sc = closes[start_dk]
    ec = closes[end_dk]
    return (ec - sc) / sc * 100


def main():
    print("=" * 70)
    print(" 阶段00: 震荡段识别 + 收盘价矩阵")
    print("=" * 70)

    # 1. 加载 sideways 日期并分组
    print("\n[1] 加载 regime_map.json sideways 日期...")
    sideways_dates = load_sideways_dates()
    print(f"  sideways 日期范围: {sideways_dates[0]} ~ {sideways_dates[-1]}")

    raw_segments = group_into_segments(sideways_dates, MAX_GAP_DAYS)
    print(f"  原始分段: {len(raw_segments)} 段")
    for seg in raw_segments:
        print(f"    {seg[0]} ~ {seg[-1]} ({len(seg)} 天)")

    # 2. 过滤 ≥ MIN_DAYS
    filtered = [seg for seg in raw_segments if len(seg) >= MIN_DAYS]
    print(f"\n  过滤 ≥{MIN_DAYS} 天: {len(filtered)} 段, 共 {sum(len(s) for s in filtered)} 天")

    # 3. 加载指数验证
    print("\n[2] 加载 HS300/CSI1000 指数验证...")
    hs300 = load_index_close("SH#000300.txt")
    zz1000 = load_index_close("SH#000852.txt")
    print(f"  HS300: {len(hs300)} 条, 日期范围 {min(hs300)} ~ {max(hs300)}")
    print(f"  CSI1000: {len(zz1000)} 条, 日期范围 {min(zz1000)} ~ {max(zz1000)}")

    seg_rows = []
    for i, seg in enumerate(filtered):
        seg_start = seg[0]
        seg_end = seg[-1]
        n_days = len(seg)
        split = "train" if seg_start < OOS_CUTOFF else "oos"
        seg_id = f"range_{seg_start.strftime('%Y%m')}"

        hs_ret = seg_ret(hs300, seg_start, seg_end)
        zz_ret = seg_ret(zz1000, seg_start, seg_end)

        if hs_ret is None:
            validated = "N/A"
            hs_str, zz_str = "N/A", "N/A"
        else:
            validated = "OK" if abs(hs_ret) < 5.0 else "WARN"
            hs_str = f"{hs_ret:.2f}%"
            zz_str = f"{zz_ret:.2f}%" if zz_ret is not None else "N/A"

        seg_rows.append({
            "seg_id": seg_id,
            "start": str(seg_start),
            "end": str(seg_end),
            "n_days": n_days,
            "split": split,
            "hs300_ret": hs_ret if hs_ret is not None else 0.0,
            "csi1000_ret": zz_ret if zz_ret is not None else 0.0,
            "validated": validated,
        })
        print(f"  {seg_id}: {seg_start} ~ {seg_end} ({n_days}天) {split} "
              f"HS300={hs_str} CSI1000={zz_str} [{validated}]")

    seg_df = pl.DataFrame(seg_rows)
    seg_path = RANGE_DIR / "range_segments.parquet"
    seg_df.write_parquet(str(seg_path))
    print(f"\n  段定义已保存: {seg_path}")

    n_train = seg_df.filter(pl.col("split") == "train").height
    n_oos = seg_df.filter(pl.col("split") == "oos").height
    train_days = seg_df.filter(pl.col("split") == "train")["n_days"].sum()
    oos_days = seg_df.filter(pl.col("split") == "oos")["n_days"].sum()
    print(f"  训练: {n_train} 段, {train_days} 天")
    print(f"  OOS:  {n_oos} 段, {oos_days} 天")

    # 4. 从CS数据获取涉及年份的 unique symbol
    print("\n[3] 从CS数据获取震荡段内symbol...")
    involved_years = set()
    for row in seg_rows:
        involved_years.add(int(row["start"][:4]))
        involved_years.add(int(row["end"][:4]))
    print(f"  涉及年份: {sorted(involved_years)}")

    all_symbols = set()
    all_dates = set()
    for yd in sorted(os.listdir(str(CS_DAILY_DIR))):
        if not yd.startswith("year="):
            continue
        year = int(yd.split("=")[1])
        if year not in involved_years:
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
                    all_dates.add(str(d).replace("-", "")[:8])
            except Exception:
                continue

    symbols = sorted(all_symbols)
    sorted_dates = sorted(all_dates)
    print(f"  unique symbol数: {len(symbols)}")
    print(f"  交易日数: {len(sorted_dates)}")

    dates_path = RANGE_DIR / "range_trading_dates.txt"
    with open(str(dates_path), "w") as f:
        for d in sorted_dates:
            f.write(d + "\n")
    print(f"  交易日序列已保存: {dates_path}")

    # 5. 并行加载 close
    print(f"\n[4] 并行加载 {len(symbols)} 只股票收盘价 (workers={N_WORKERS})...")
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

    # 6. 构建close矩阵
    print("\n[5] 构建close矩阵...")
    close_df = pl.DataFrame(
        all_rows,
        schema={"symbol": pl.Utf8, "date": pl.Utf8, "close": pl.Float64},
        orient="row",
    )
    close_df = close_df.with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y%m%d").alias("date")
    )
    close_df = close_df.unique(subset=["symbol", "date"]).sort(["symbol", "date"])

    close_path = RANGE_DIR / "range_close_matrix.parquet"
    close_df.write_parquet(str(close_path))
    print(f"  close矩阵已保存: {close_path}")
    print(f"  行数: {len(close_df)}, symbol数: {close_df['symbol'].n_unique()}, 日期数: {close_df['date'].n_unique()}")
    print(f"  日期范围: {close_df['date'].min()} ~ {close_df['date'].max()}")

    print("\n" + "=" * 70)
    print(" 阶段00完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
