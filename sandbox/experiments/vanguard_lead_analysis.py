"""
Vanguard 严格"提前首次命中"分析
================================

定义:
  对于股票 S, 设
    - vg_first[S] = Vanguard 首次上榜 S 的日期
    - v2_first[S] = v2     首次上榜 S 的日期
    - v21_first[S]= v2.1   首次上榜 S 的日期

  若 vg_first[S] < v2_first[S] <= vg_first[S] + 3 自然日 (或交易日) 内,
  则认为 Vanguard 提前命中 v2 (同理 v2.1)。

输出:
  1. 年度提前命中率统计 (按 Vanguard 首次上榜股票数分母)
  2. 每年具体例子 (Vanguard 首次上榜日 → v2/v2.1 首次上榜日)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

from datetime import date as date_type, timedelta
from pathlib import Path
from collections import defaultdict

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
VANGUARD_PATH = PROJECT_ROOT / "sandbox" / "experiments" / "vanguard_top20.parquet"
V2_DIR = PROJECT_ROOT / "storage" / "predictions" / "civilization"
V21_PATH = PROJECT_ROOT / "storage" / "predictions" / "acos21" / "top20_all.parquet"


def compute_first_appearance(df: pl.DataFrame) -> dict:
    """返回 {symbol: first_date}"""
    if df.is_empty() or "symbol" not in df.columns or "date" not in df.columns:
        return {}
    g = df.group_by("symbol").agg(pl.col("date").min().alias("first_date"))
    return {row["symbol"]: row["first_date"] for row in g.iter_rows(named=True)}


def load_vanguard() -> pl.DataFrame:
    df = pl.read_parquet(str(VANGUARD_PATH))
    df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
    return df


def load_v2() -> pl.DataFrame:
    """从 storage/predictions/civilization/YYYYMMDD/top20.parquet 加载所有 v2 预测"""
    records = []
    if V2_DIR.exists():
        for d in sorted(V2_DIR.iterdir()):
            if not d.is_dir() or not d.name.startswith("20") or len(d.name) != 8:
                continue
            top20_path = d / "top20.parquet"
            if not top20_path.exists():
                continue
            try:
                df = pl.read_parquet(str(top20_path), columns=["symbol"])
                date_val = date_type(int(d.name[:4]), int(d.name[4:6]), int(d.name[6:8]))
                for sym in df["symbol"].to_list():
                    records.append({"date": date_val, "symbol": sym})
            except Exception:
                pass
    if not records:
        return pl.DataFrame()
    return pl.DataFrame(records)


def load_v21() -> pl.DataFrame:
    if not V21_PATH.exists():
        return pl.DataFrame()
    df = pl.read_parquet(str(V21_PATH))
    df = df.with_columns(pl.col("date").cast(pl.Date).alias("date"))
    return df.select(["date", "symbol"])


def get_all_trading_days(*dfs) -> list:
    """合并所有日期并排序"""
    all_dates = set()
    for df in dfs:
        if not df.is_empty():
            all_dates.update(df["date"].unique().to_list())
    return sorted(all_dates)


def find_future_trading_days(target_date, trading_days: list, max_days: int = 3) -> list:
    """返回 target_date 之后的 max_days 个交易日"""
    future = [d for d in trading_days if d > target_date][:max_days]
    return future


def main():
    print("=" * 70)
    print("Vanguard 严格提前首次命中分析")
    print("=" * 70)

    vg_df = load_vanguard()
    v2_df = load_v2()
    v21_df = load_v21()

    print(f"\n数据概览:")
    print(f"  Vanguard: {len(vg_df)} 条, {vg_df['date'].n_unique()} 天, {vg_df['symbol'].n_unique()} 只股票")
    print(f"  V2:       {len(v2_df)} 条, {v2_df['date'].n_unique() if not v2_df.is_empty() else 0} 天, {v2_df['symbol'].n_unique() if not v2_df.is_empty() else 0} 只股票")
    print(f"  V2.1:     {len(v21_df)} 条, {v21_df['date'].n_unique() if not v21_df.is_empty() else 0} 天, {v21_df['symbol'].n_unique() if not v21_df.is_empty() else 0} 只股票")

    # 计算各数据源的"首次上榜日期"
    vg_first = compute_first_appearance(vg_df)
    v2_first = compute_first_appearance(v2_df)
    v21_first = compute_first_appearance(v21_df)

    # 取所有交易日列表 (使用 Vanguard 的日期序列)
    vg_trading_days = sorted(vg_df["date"].unique().to_list())

    # 按年统计
    print("\n" + "=" * 70)
    print("年度统计: Vanguard 首次上榜的股票中, v2/v2.1 在 1-3 交易日内首次上榜的比例")
    print("=" * 70)
    print(f"\n  {'年份':<6} {'VG首次':<10} {'v2提前':<10} {'v2%':<8} {'v21提前':<10} {'v21%':<8} {'任一提前':<10} {'任一%':<8}")
    print(f"  {'─'*6} {'─'*10} {'─'*10} {'─'*8} {'─'*10} {'─'*8} {'─'*10} {'─'*8}")

    # 按 Vanguard 首次上榜日所在年份分组
    vg_first_by_year = defaultdict(list)
    for sym, first_d in vg_first.items():
        vg_first_by_year[first_d.year].append((sym, first_d))

    examples_by_year = defaultdict(list)  # {year: [(sym, vg_d, v2_d, v21_d, v2_lead, v21_lead), ...]}

    for year in sorted(vg_first_by_year.keys()):
        sym_list = vg_first_by_year[year]
        n_total = len(sym_list)
        n_v2_lead = 0
        n_v21_lead = 0
        n_any_lead = 0

        for sym, vg_d in sym_list:
            v2_d = v2_first.get(sym)
            v21_d = v21_first.get(sym)

            # Vanguard 首次上榜日后的 3 个交易日
            future_3d = find_future_trading_days(vg_d, vg_trading_days, max_days=3)

            v2_lead = None
            v21_lead = None

            if v2_d is not None and v2_d in future_3d:
                v2_lead = (v2_d - vg_d).days
                n_v2_lead += 1

            if v21_d is not None and v21_d in future_3d:
                v21_lead = (v21_d - vg_d).days
                n_v21_lead += 1

            if v2_lead is not None or v21_lead is not None:
                n_any_lead += 1
                examples_by_year[year].append((sym, vg_d, v2_d, v21_d, v2_lead, v21_lead))

        v2_pct = n_v2_lead / n_total * 100 if n_total > 0 else 0
        v21_pct = n_v21_lead / n_total * 100 if n_total > 0 else 0
        any_pct = n_any_lead / n_total * 100 if n_total > 0 else 0

        print(f"  {year:<6} {n_total:<10} {n_v2_lead:<10} {v2_pct:<8.1f} {n_v21_lead:<10} {v21_pct:<8.1f} {n_any_lead:<10} {any_pct:<8.1f}")

    # 打印具体例子 (每年最多 15 个)
    print("\n" + "=" * 70)
    print("具体例子: Vanguard 首次上榜 → v2/v2.1 在 1-3 交易日内首次上榜")
    print("=" * 70)

    # 加载股票名称
    try:
        sys.path.insert(0, "/home/falltree/zt-lab")
        from engines.universe.symbol_name_map import SymbolNameMap
        name_map = SymbolNameMap.get_name_map()
    except Exception:
        name_map = {}

    # 从 Vanguard 数据本身获取名称
    vg_name_map = {}
    if "name" in vg_df.columns and "symbol" in vg_df.columns:
        for row in vg_df.select(["symbol", "name"]).unique().iter_rows(named=True):
            vg_name_map[row["symbol"]] = row["name"]

    for year in sorted(examples_by_year.keys()):
        examples = examples_by_year[year]
        if not examples:
            print(f"\n  ▼ {year} 年: 无提前命中例子")
            continue

        # 按提前天数升序
        examples_sorted = sorted(examples, key=lambda x: (
            min([d for d in [x[4], x[5]] if d is not None] or [99])
        ))

        print(f"\n  ▼ {year} 年: 共 {len(examples)} 个提前命中例子 (显示前15个)")
        print(f"  {'股票':<10} {'名称':<12} {'VG首次':<12} {'v2首次':<12} {'v2提前':<8} {'v21首次':<12} {'v21提前':<8}")
        print(f"  {'─'*10} {'─'*12} {'─'*12} {'─'*12} {'─'*8} {'─'*12} {'─'*8}")

        for sym, vg_d, v2_d, v21_d, v2_lead, v21_lead in examples_sorted[:15]:
            name = vg_name_map.get(sym) or name_map.get(sym, "")
            vg_str = str(vg_d)
            v2_str = str(v2_d) if v2_d else "-"
            v21_str = str(v21_d) if v21_d else "-"
            v2_lead_str = f"{v2_lead}天" if v2_lead else "-"
            v21_lead_str = f"{v21_lead}天" if v21_lead else "-"
            print(f"  {sym:<10} {name[:10]:<12} {vg_str:<12} {v2_str:<12} {v2_lead_str:<8} {v21_str:<12} {v21_lead_str:<8}")

    # 总体统计
    print("\n" + "=" * 70)
    print("总体统计 (2022-2026 全期)")
    print("=" * 70)
    total_vg_first = sum(len(v) for v in vg_first_by_year.values())
    total_examples = sum(len(v) for v in examples_by_year.values())
    print(f"  Vanguard 首次上榜股票总数: {total_vg_first}")
    print(f"  其中 v2/v2.1 在 1-3 交易日内首次跟进: {total_examples} ({total_examples/total_vg_first*100:.1f}%)")

    # 提前天数分布
    print(f"\n  提前天数分布:")
    lead_dist = defaultdict(int)
    for examples in examples_by_year.values():
        for _, _, _, _, v2_lead, v21_lead in examples:
            for lead in [v2_lead, v21_lead]:
                if lead is not None:
                    lead_dist[lead] += 1
    for lead in sorted(lead_dist.keys()):
        print(f"    提前 {lead} 天: {lead_dist[lead]} 次")


if __name__ == "__main__":
    main()
