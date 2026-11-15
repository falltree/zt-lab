"""62号: 指定月份 各文明选股 盈亏分析 (T+3 / T+5 / T+10)

数据源:
  - 选股: sandbox/experiments/{species}_top20.parquet (web页面同源)
  - 价格: storage/raw/daily (前复权 close, 与web展示一致)

统计口径:
  - 只统计 rank<=20 的选股 (与 web add_listing_days 一致)
  - 指定月份的选股 (默认 2026-08, 支持 --month=2026-07)
  - 收益 = close[t+n]/close[t]-1 (按交易日shift, 不足n天则跳过该样本)
  - 基准: 全市场等权 (当日所有有成交股票 close 收益)
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from datetime import date, datetime
from pathlib import Path
from collections import defaultdict

import polars as pl

SANDBOX = Path("/home/falltree/zt-lab/sandbox/experiments")
RAW = Path("/home/falltree/zt-lab/storage/raw/daily")

# 默认 2026-08; 可用 --month=2026-07 指定
_month = "2026-08"
for i, a in enumerate(sys.argv):
    if a.startswith("--month="):
        _month = a.split("=")[1]
_y, _m = int(_month[:4]), int(_month[5:7])
START = date(_y, _m, 1)
_ym = 12 if _m == 1 else _m - 1
_yy = _y - 1 if _m == 1 else _y
PREV_MONTH = date(_yy, _ym, 1)
END = date(_y, _m, 31)

# 各文明数据文件 (与 web data_loader 一致)
SPECIES_FILES = {
    "vanguard": "vanguard_top20.parquet",
    "v4": "hunter_v4_top20.parquet",
    "v8": "hunter_v8_top20.parquet",
    "cross_mp": "cross_mp_top20.parquet",
    "reversal": "reversal_top20.parquet",
    "range_v11": "range_v11_top20.parquet",
    "vtype": "vtype_top20.parquet",
    "v21": "acos21_mp_top20.parquet",
    "v2": "v2_top20.parquet",
}

HORIZONS = [3, 5, 10]


def list_raw_files():
    files = []
    for p in sorted(RAW.glob("year=*/month=*/data.parquet")):
        files.append(str(p))
    return files


def load_raw():
    """加载 PREV_MONTH 以来所有股票日线 close, 用于计算前向收益和基准"""
    files = []
    # 从上一月开始加载 (保证 T+3/T+5/T+10 前向窗口有足够数据)
    y, m = PREV_MONTH.year, PREV_MONTH.month
    while (y, m) <= (END.year, END.month):
        p = RAW / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if p.exists():
            files.append(str(p))
        m += 1
        if m > 12:
            m = 1
            y += 1
    raw = pl.concat([pl.scan_parquet(f) for f in files]).select(
        ["symbol", "date", "close", "volume"]
    ).collect()
    raw = raw.filter(
        (pl.col("date") >= PREV_MONTH) &
        (pl.col("volume") > 0)
    ).unique(subset=["symbol", "date"]).sort(["symbol", "date"])
    return raw


def add_fwd(raw: pl.DataFrame):
    """为每只股票计算 T+3/T+5/T+10 前向收益 (按交易日)"""
    df = raw.sort(["symbol", "date"])
    exprs = []
    for n in HORIZONS:
        exprs.append(
            (pl.col("close").shift(-n).over("symbol") / pl.col("close") - 1.0)
            .cast(pl.Float32).alias(f"fwd_{n}")
        )
    return df.with_columns(exprs)


def main():
    raw = load_raw()
    print(f"raw: {raw.height:,} 行, {raw['symbol'].n_unique()} 只股票, "
          f"{raw['date'].n_unique()} 交易日 ({raw['date'].min()} ~ {raw['date'].max()})")

    raw = add_fwd(raw)

    # 全市场基准: 每日等权收益 (用 fwd 对应的次日... 基准=当日全市场等权前向收益)
    bench_raw = raw.select(["date", "symbol"] + [f"fwd_{n}" for n in HORIZONS])
    bench = bench_raw.group_by("date").agg(
        *[pl.col(f"fwd_{n}").mean().alias(f"bench_{n}") for n in HORIZONS]
    ).sort("date")

    # 目标月交易日列表 (用于选股统计)
    aug_days = sorted(raw.filter((pl.col("date") >= START) & (pl.col("date") <= END))["date"].unique().to_list())
    print(f"\n{_month} 交易日: {len(aug_days)} 天  ({aug_days[0]} ~ {aug_days[-1]})")

    # 目标月全市场 regime 概览 (用全市场中位数 close 趋势)
    mc = raw.group_by("date").agg(pl.col("close").median().alias("mc")).sort("date")
    mc = mc.with_columns(
        pl.col("mc").rolling_mean(20).alias("ma20"),
        pl.col("mc").rolling_mean(60).alias("ma60"),
        (pl.col("mc") / pl.col("mc").shift(5) - 1.0).alias("ret5"),
    )
    mc = mc.with_columns(
        pl.when(pl.col("ret5") < -0.03).then(pl.lit("panic"))
        .when((pl.col("ma20") > pl.col("ma60")) & (pl.col("ret5") > 0)).then(pl.lit("bull"))
        .when((pl.col("ma20") < pl.col("ma60")) & (pl.col("ret5") < -0.01)).then(pl.lit("bear"))
        .otherwise(pl.lit("sideways")).alias("regime")
    )
    aug_regime = mc.filter((pl.col("date") >= START) & (pl.col("date") <= END))
    from collections import Counter
    print(f"{_month} regime 分布:", dict(Counter(aug_regime["regime"].to_list())))

    # === 逐文明统计 ===
    rows = []
    for name, fname in SPECIES_FILES.items():
        f = SANDBOX / fname
        if not f.exists():
            print(f"[{name}] 文件不存在, 跳过")
            continue
        df = pl.read_parquet(str(f))
        if "rank" in df.columns:
            df = df.filter(pl.col("rank") <= 20)
        df = df.filter((pl.col("date") >= START) & (pl.col("date") <= END))
        if df.is_empty():
            print(f"[{name}] {_month} 无选股")
            continue
        picks = df.select(["date", "symbol"]).unique(subset=["date", "symbol"])

        # 合并前向收益
        j = picks.join(raw.select(["date", "symbol"] + [f"fwd_{n}" for n in HORIZONS]),
                       on=["date", "symbol"], how="left")

        stats = {"species": name, "days": picks["date"].n_unique(), "picks": picks.height}
        for n in HORIZONS:
            col = f"fwd_{n}"
            sub = j.filter(pl.col(col).is_not_null())
            if sub.is_empty():
                stats[f"n_{n}"] = 0
                stats[f"mean_{n}"] = None
                stats[f"win_{n}"] = None
                stats[f"med_{n}"] = None
            else:
                stats[f"n_{n}"] = sub.height
                stats[f"mean_{n}"] = round(float(sub[col].mean()), 4)
                stats[f"win_{n}"] = round(float((sub[col] > 0).mean()), 4)
                stats[f"med_{n}"] = round(float(sub[col].median()), 4)
        rows.append(stats)

        # 打印明细
        print(f"\n===== {name} ({_month} {stats['days']} 天, {stats['picks']} 次选股) =====")
        for n in HORIZONS:
            col = f"fwd_{n}"
            sub = j.filter(pl.col(col).is_not_null())
            if sub.is_empty():
                print(f"  T+{n}: 无足够样本 (数据不足)")
                continue
            print(f"  T+{n}: n={sub.height:5d}  mean={stats[f'mean_{n}']:+.2%}  "
                  f"win={stats[f'win_{n}']:.1%}  median={stats[f'med_{n}']:+.2%}")

    # === 基准对比表 ===
    print("\n\n========== 基准: 全市场等权 ==========")
    aug_bench = bench.filter((pl.col("date") >= START) & (pl.col("date") <= END))
    for n in HORIZONS:
        col = f"bench_{n}"
        sub = aug_bench.filter(pl.col(col).is_not_null())
        print(f"  T+{n}: mean={sub[col].mean():+.2%}  win={(sub[col]>0).mean():.1%}  "
              f"(天数 {sub.height})")

    # === 汇总表 (T+3/T+5/T+10 mean) ===
    print("\n\n========== 汇总: 各文明 8月 平均收益 (与基准对比) ==========")
    print(f"{'物种':<12} {'T+3':>10} {'T+5':>10} {'T+10':>10}")
    print("-" * 46)
    for r in rows:
        def fmt(v):
            return f"{v:+.2%}" if v is not None else "  N/A"
        print(f"{r['species']:<12} {fmt(r.get('mean_3')):>10} {fmt(r.get('mean_5')):>10} {fmt(r.get('mean_10')):>10}")

    # 输出报告
    lines = []
    lines.append(f"{_month} 各文明选股盈亏分析 (T+3/T+5/T+10)\n")
    lines.append(f"数据源: web同源 top20 parquet; 价格: 前复权close; {_month} 交易日 {len(aug_days)} 天")
    lines.append(f"{_month} regime: {dict(Counter(aug_regime['regime'].to_list()))}\n")
    for r in rows:
        lines.append(f"[{r['species']}] {_month} {r['days']}天/{r['picks']}次选股")
        for n in HORIZONS:
            v = r.get(f"mean_{n}")
            w = r.get(f"win_{n}")
            m = r.get(f"med_{n}")
            lines.append(f"  T+{n}: mean={v if v is None else f'{v:+.2%}':<10} "
                         f"win={w if w is None else f'{w:.1%}':<8} median={m if m is None else f'{m:+.2%}'}")
    lines.append("\n[基准] 全市场等权:")
    for n in HORIZONS:
        sub = aug_bench.filter(pl.col(f"bench_{n}").is_not_null())
        lines.append(f"  T+{n}: mean={sub[f'bench_{n}'].mean():+.2%} win={(sub[f'bench_{n}']>0).mean():.1%}")
    report = "\n".join(lines)
    out = SANDBOX / "july_reversal_v4" / f"62_{_month}_pnl_report.txt"
    with open(out, "w") as fp:
        fp.write(report + "\n")
    print(f"\n报告已保存: {out}")


if __name__ == "__main__":
    main()