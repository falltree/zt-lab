"""下跌时间段切片研究 — 寻找连续下跌中的正收益物种

任务1: 基于创业板指(399006)和中证1000(000852), 识别2022-2026符合条件的下跌时间段
  条件1: 10个交易日内累计下跌>=10%
  条件2: 10个交易日内日跌幅>=1%的天数>=6
  时间段T到T+N(N>=10), 直到出现>=1.5%涨幅日结束

任务2: 筛选逆势股票 (上涨或跌幅<5%)

任务3: 因子轨迹-股价轨迹探索, 发现正收益物种

用法:
  python3 sandbox/experiments/decline_period_research.py --task 1  # 仅Task1
  python3 sandbox/experiments/decline_period_research.py --task 12  # Task1+2
  python3 sandbox/experiments/decline_period_research.py --task all # 全部
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import argparse
import time
from pathlib import Path
from datetime import date, timedelta

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
TDX_INDEX_DIR = Path("/home/falltree/tdxraw/index_daily")
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "decline_research"

# ============== 条件参数 (简化版: 直接从指数轨迹寻找) ==============
MIN_DECLINE = -0.07       # 最高点到最低点跌幅 > 7%
CONFIRM_DAYS = 5          # 最低点后连续5个交易日收盘价不低于最低点
MIN_PERIOD_LEN = 5        # 最小周期长度 (5个交易日)
MAX_PERIOD_LEN = 33       # 最大周期长度 (33个交易日)

# 指数定义
INDICES = {
    "CYB": {"name": "创业板指", "code": "399006", "exchange": "SZ"},
    "ZZ1000": {"name": "中证1000", "code": "000852", "exchange": "SH"},
}


def load_index_data(code: str, exchange: str) -> pl.DataFrame:
    """从通达信加载指数日线数据"""
    filepath = TDX_INDEX_DIR / f"{exchange}#{code}.txt"
    if not filepath.exists():
        raise FileNotFoundError(f"指数文件不存在: {filepath}")

    # GBK编码, 逗号分隔, 跳过前2行(标题+表头)
    with open(filepath, "r", encoding="gbk", errors="ignore") as f:
        lines = f.readlines()

    rows = []
    for line in lines[2:]:  # 跳过前2行
        parts = line.strip().split(",")
        if len(parts) >= 7:
            try:
                d = parts[0].replace("/", "-")
                rows.append({
                    "date": date.fromisoformat(d),
                    "open": float(parts[1]),
                    "high": float(parts[2]),
                    "low": float(parts[3]),
                    "close": float(parts[4]),
                    "volume": float(parts[5]),
                    "amount": float(parts[6]),
                })
            except (ValueError, IndexError):
                continue

    df = pl.DataFrame(rows).sort("date")
    # 计算日收益率
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("daily_ret")
    )
    return df


def find_decline_periods_simple(cyb_df: pl.DataFrame, zz_df: pl.DataFrame) -> list:
    """从指数轨迹直接寻找连续下跌时间段 (简化版)

    条件:
      1. 5-33个交易日的时间段内, 最高点到最低点跌幅 > 7%
      2. 最低点之后连续5个交易日收盘价不低于最低点 (确认底部)

    算法:
      对每个指数(CYB, ZZ1000)分别执行:
        a. 遍历每个交易日t作为候选最低点
        b. 检查确认: t之后的连续5个交易日收盘价 >= close[t]
        c. 向前回看5-33个交易日, 找到最高收盘价(峰值p)
        d. 验证close[t]是[p, t]区间内的最低收盘价
        e. 若跌幅 close[t]/close[p]-1 <= -7%, 记录[p, t]为一个下跌时间段
      两个指数的结果取并集 (不做跨指数合并, 各自独立保留)
    """
    all_periods = []

    for idx_name, idx_df in [("CYB", cyb_df), ("ZZ1000", zz_df)]:
        df = idx_df.filter(pl.col("date") >= date(2022, 1, 1))
        closes = df["close"].to_numpy()
        dates_arr = df["date"].to_numpy()
        n = len(closes)

        used_end = -1  # 已使用区间的末尾, 避免同一指数内重叠

        for t in range(MIN_PERIOD_LEN, n - CONFIRM_DAYS):
            if t <= used_end:
                continue

            # 条件2: 确认最低点 — 之后连续5个交易日收盘价 >= close[t]
            trough_close = closes[t]
            confirmed = True
            for k in range(1, CONFIRM_DAYS + 1):
                if closes[t + k] < trough_close:
                    confirmed = False
                    break
            if not confirmed:
                continue

            # 条件1a: 向前回看5-33天, 找最高收盘价(峰值)
            best_peak_idx = None
            best_peak_close = -float("inf")
            for lookback in range(MIN_PERIOD_LEN, MAX_PERIOD_LEN + 1):
                p = t - lookback
                if p < 0:
                    break
                if closes[p] > best_peak_close:
                    best_peak_close = closes[p]
                    best_peak_idx = p

            if best_peak_idx is None:
                continue

            # 条件1b: 验证close[t]是[p, t]区间内的最低收盘价
            seg_min = float(np.min(closes[best_peak_idx: t + 1]))
            if seg_min < trough_close:
                continue  # 区间内有更低的点, t不是真正的最低点

            # 条件1c: 跌幅 > 7%
            decline = trough_close / best_peak_close - 1.0
            if decline > MIN_DECLINE:
                continue

            # 有效下跌时间段
            n_days = t - best_peak_idx
            start_d = pd_to_date(dates_arr[best_peak_idx])
            end_d = pd_to_date(dates_arr[t])

            all_periods.append({
                "index": idx_name,
                "start_date": start_d,
                "end_date": end_d,
                "n_trading_days": n_days,
                "peak_close": float(best_peak_close),
                "trough_close": float(trough_close),
                "decline": float(decline),
                "cum_decline": float(decline),
            })

            print(f"  [{idx_name}] {start_d} ~ {end_d} "
                  f"({n_days}天, 跌幅={decline:.2%}, "
                  f"峰值={best_peak_close:.1f} → 谷值={trough_close:.1f})")

            # 跳过确认窗口, 避免同一指数内重叠
            used_end = t + CONFIRM_DAYS

    return all_periods


def find_decline_periods(index_df: pl.DataFrame, index_name: str) -> list:
    """识别符合条件的下跌时间段 (单指数, 保留用于兼容)

    用户条件:
      1. 下跌时间段 T到T+N (N>=10个交易日), 累计下跌>=10%
      2. 该时间段内日跌幅>=1%的交易日>=6天
      3. 时间段在T+N+1日出现>=1.5%涨幅时结束

    算法 (最小10天锁定期 + 反转日终结):
      1. 从每个候选起点T开始, 先锁定至少MIN_PERIOD_LEN(10)个交易日
      2. 锁定期内的>=1.5%涨幅日不视为反转 (允许下跌中有个别反弹)
      3. 锁定期结束后, 寻找首个>=1.5%涨幅日作为反转日R
      4. 周期 = T 到 R-1 (若无R, 则到数据末尾)
      5. 检查整个周期: 累计跌幅>=10% 且 日跌幅>=1%天数>=6
      6. 找到有效周期后跳到R+1, 避免重叠
    """
    df = index_df.filter(pl.col("date") >= date(2022, 1, 1))

    dates_arr = df["date"].to_numpy()
    closes_arr = df["close"].to_numpy()
    rets_arr = df["daily_ret"].to_numpy()

    n = len(dates_arr)
    periods = []
    i = 0

    while i < n - MIN_PERIOD_LEN:
        # 需要 T-1 作为参考收盘
        if i == 0:
            i += 1
            continue

        ref_close = closes_arr[i - 1]  # T-1 收盘

        # 锁定期: T 到 T+MIN_PERIOD_LEN-1 (至少10个交易日)
        lock_end = i + MIN_PERIOD_LEN - 1
        if lock_end >= n:
            break

        # 从锁定期结束后寻找反转日
        j = lock_end + 1
        reversal_idx = None
        while j < n:
            if rets_arr[j] >= REVERSAL_GAIN:
                reversal_idx = j
                break
            j += 1

        # 周期结束: 反转日前一天 或 数据末尾
        if reversal_idx is not None:
            period_end = reversal_idx - 1
        else:
            period_end = n - 1

        period_len = period_end - i + 1

        # 条件0: 周期长度必须在 [10, 33] 之间
        if period_len > MAX_PERIOD_LEN:
            # 周期太长, 跳到反转日后 (不在同一长下跌段中找子段)
            i = (reversal_idx + 1) if reversal_idx is not None else n
            continue

        # 条件1: 累计下跌 >= 10%
        end_close = closes_arr[period_end]
        cum_decline = end_close / ref_close - 1.0

        if cum_decline > MIN_CUM_DECLINE:
            i += 1
            continue

        # 条件2: 日跌幅>=1%的天数 >= 6
        seg_rets = rets_arr[i: period_end + 1]
        down_days = int(np.sum(seg_rets <= MIN_DAILY_DECLINE))

        if down_days < MIN_DOWN_DAYS:
            i += 1
            continue

        # 计算最大跌幅
        seg_closes = closes_arr[i: period_end + 1]
        max_decline = float(np.min(seg_closes / ref_close - 1.0))

        start_d = pd_to_date(dates_arr[i])
        end_d = pd_to_date(dates_arr[period_end])
        rev_d = pd_to_date(dates_arr[reversal_idx]) if reversal_idx is not None else None

        periods.append({
            "index": index_name,
            "start_date": start_d,
            "end_date": end_d,
            "reversal_date": rev_d,
            "n_trading_days": period_len,
            "start_close": float(ref_close),
            "end_close": float(end_close),
            "cum_decline": float(cum_decline),
            "max_decline": max_decline,
            "n_down_days_1pct": down_days,
        })

        print(f"  [{index_name}] {start_d} ~ {end_d} "
              f"({period_len}天, 跌幅={cum_decline:.2%}, "
              f"下跌日={down_days}, 反转={rev_d})")

        # 跳到反转日后 (避免重叠)
        i = (reversal_idx + 1) if reversal_idx is not None else n

    return periods


def pd_to_date(dt_val):
    """将 numpy datetime64 或 pandas Timestamp 转为 date 对象"""
    if hasattr(dt_val, 'date'):
        return dt_val.date()
    if hasattr(dt_val, 'year'):
        return date(dt_val.year, dt_val.month, dt_val.day)
    import pandas as pd
    return pd.Timestamp(dt_val).date()


def task1_find_decline_periods():
    """Task 1: 识别下跌时间段 (从指数轨迹直接寻找)"""
    print("=" * 70)
    print(" Task 1: 识别 2022-2026 下跌时间段 (指数轨迹峰值→谷值, 跌幅>7%)")
    print("=" * 70)

    # 加载两个指数
    cyb_info = INDICES["CYB"]
    zz_info = INDICES["ZZ1000"]
    cyb_df = load_index_data(cyb_info["code"], cyb_info["exchange"])
    zz_df = load_index_data(zz_info["code"], zz_info["exchange"])
    print(f"\n  创业板指: {cyb_df['date'].min()} ~ {cyb_df['date'].max()}, {len(cyb_df)} 条")
    print(f"  中证1000: {zz_df['date'].min()} ~ {zz_df['date'].max()}, {len(zz_df)} 条")

    # 从指数轨迹直接寻找
    print(f"\n--- 识别下跌时间段 (5-33天, 峰值→谷值跌幅>7%, 谷值后5日确认) ---")
    all_periods = find_decline_periods_simple(cyb_df, zz_df)

    # 输出汇总
    if not all_periods:
        print("无符合条件的下跌时间段")
        return pl.DataFrame()

    periods_df = pl.DataFrame(all_periods)
    total_days = periods_df["n_trading_days"].sum()
    print(f"\n{'='*70}")
    print(f" 共识别 {len(periods_df)} 个下跌时间段, 总计 {total_days} 个交易日")
    print(f"  平均长度: {total_days / len(periods_df):.1f} 天")
    print(f"  平均跌幅: {periods_df['decline'].mean():.2%}")
    print(f"{'='*70}")
    print(periods_df.select([
        "index", "start_date", "end_date", "n_trading_days",
        "decline", "peak_close", "trough_close"
    ]))

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "decline_periods.parquet"
    periods_df.write_parquet(str(output_path))
    print(f"\n保存: {output_path}")

    return periods_df


def task2_find_counter_trend_stocks(periods_df: pl.DataFrame):
    """Task 2: 筛选逆势股票"""
    print("\n" + "=" * 70)
    print(" Task 2: 筛选下跌时间段的逆势股票")
    print("=" * 70)

    raw_daily_dir = PROJECT_ROOT / "storage" / "raw" / "daily"

    all_results = []

    for period in periods_df.iter_rows(named=True):
        start_date = period["start_date"]
        end_date = period["end_date"]
        index_name = period["index"]
        cum_decline = period["cum_decline"]

        print(f"\n--- {index_name}: {start_date} ~ {end_date} ({period['n_trading_days']}天, 跌幅{cum_decline:.2%}) ---")

        # 加载该时间段的股票日线数据
        # 需要加载 start_date 到 end_date 的数据
        start_year = start_date.year if isinstance(start_date, date) else int(str(start_date)[:4])
        end_year = end_date.year if isinstance(end_date, date) else int(str(str(end_date)[:4]))

        files = []
        for y in range(start_year, end_year + 1):
            year_dir = raw_daily_dir / f"year={y}"
            if year_dir.exists():
                for month_dir in sorted(year_dir.iterdir()):
                    files.append(str(month_dir / "data.parquet"))

        if not files:
            print(f"  无数据文件")
            continue

        # 读取并过滤日期范围
        df = pl.read_parquet(files, columns=["date", "symbol", "close"])
        df = df.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))

        if df.is_empty():
            print(f"  无数据")
            continue

        # 计算每只股票在该时间段的收益率
        # 需要: 每只股票的第一天close和最后一天close
        stock_returns = (
            df.sort(["symbol", "date"])
            .group_by("symbol")
            .agg([
                pl.col("close").first().alias("start_close"),
                pl.col("close").last().alias("end_close"),
                pl.len().alias("n_days"),
            ])
            .with_columns(
                (pl.col("end_close") / pl.col("start_close") - 1.0).alias("period_ret")
            )
            .filter(pl.col("n_days") >= 5)  # 至少5个交易日
        )

        # 筛选逆势股票: 上涨 或 跌幅 < 5%
        counter_trend = stock_returns.filter(
            pl.col("period_ret") > -0.05
        ).sort("period_ret", descending=True)

        n_up = counter_trend.filter(pl.col("period_ret") > 0).height
        n_flat = counter_trend.filter(
            (pl.col("period_ret") <= 0) & (pl.col("period_ret") > -0.05)
        ).height

        print(f"  总股票数: {stock_returns.height}")
        print(f"  逆势股票: {counter_trend.height} (上涨={n_up}, 跌幅<5%={n_flat})")
        print(f"  逆势比例: {counter_trend.height / stock_returns.height:.2%}")

        # 添加周期信息
        counter_trend = counter_trend.with_columns([
            pl.lit(period["index"]).alias("index"),
            pl.lit(start_date).alias("period_start"),
            pl.lit(end_date).alias("period_end"),
            pl.lit(cum_decline).alias("index_decline"),
            pl.lit(period["n_trading_days"]).alias("n_trading_days"),
        ])

        all_results.append(counter_trend)

    if not all_results:
        print("\n无逆势股票结果")
        return pl.DataFrame()

    result_df = pl.concat(all_results, how="diagonal_relaxed")
    print(f"\n{'='*70}")
    print(f" 共 {len(result_df)} 条逆势股票记录 (跨 {result_df['period_start'].n_unique()} 个周期)")
    print(f"{'='*70}")

    # 按周期汇总
    summary = (
        result_df.group_by(["index", "period_start", "period_end", "index_decline"])
        .agg([
            pl.len().alias("n_counter_trend"),
            pl.col("period_ret").mean().alias("avg_ret"),
            pl.col("period_ret").max().alias("max_ret"),
            pl.col("period_ret").quantile(0.5).alias("median_ret"),
        ])
        .sort("period_start")
    )
    print(summary)

    output_path = OUTPUT_DIR / "counter_trend_stocks.parquet"
    result_df.write_parquet(str(output_path))
    print(f"\n保存: {output_path}")

    return result_df


# ============== Task 3: 因子轨迹-股价轨迹探索 ==============

def task3_factor_trajectory_analysis(periods_df: pl.DataFrame, counter_trend_df: pl.DataFrame):
    """Task 3: 因子轨迹分析, 发现下跌周期中的正收益物种

    分析方法:
      1. 对每个下跌周期, 在信号日T(下跌起始日)计算全部股票的日线+60min因子状态
      2. 计算每个因子组合(combo)在下跌周期内的平均收益和逆势率
      3. 跨周期聚合, 找出在多个下跌周期中持续有效的正收益combo
      4. 分析因子状态变化轨迹 (T日 → T+5日 → T+N日)
    """
    import importlib.util

    # 动态导入 mp_native 框架
    mp_native = Path("/home/falltree/zt-lab/sandbox/experiments/mp_native")
    spec6 = importlib.util.spec_from_file_location("phase6", str(mp_native / "06_cross_period_combo.py"))
    phase6 = importlib.util.module_from_spec(spec6)
    spec6.loader.exec_module(phase6)

    PILOT_FACTORS = phase6.PILOT_FACTORS  # ['rsi1', 'macd', 'k', 'vol', 'cci']
    STATE_TYPES = phase6.STATE_TYPES  # ['extreme_low', 'extreme_high', 'break_up_p30', 'break_down_p70', 'trend_up', 'trend_dn']

    print("\n" + "=" * 70)
    print(" Task 3: 因子轨迹-股价轨迹探索 (下跌周期正收益物种)")
    print("=" * 70)
    print(f"  试点因子: {PILOT_FACTORS}")
    print(f"  状态类型: {STATE_TYPES}")

    WARMUP_DAYS = 200  # 日线 rolling 120 + 缓冲

    # 去重: 同一时间段(起始日相同)只处理一次
    unique_periods = (
        periods_df
        .unique(subset=["start_date", "end_date"])
        .sort("start_date")
    )
    print(f"  去重后周期数: {len(unique_periods)} (原 {len(periods_df)})")

    all_combo_stats = []  # 每个周期的 combo 统计
    all_single_stats = []  # 每个周期的单因子状态统计

    for i, period in enumerate(unique_periods.iter_rows(named=True)):
        start_d = period["start_date"]
        end_d = period["end_date"]
        n_days = period["n_trading_days"]

        print(f"\n--- [{i+1}/{len(unique_periods)}] {start_d} ~ {end_d} ({n_days}天, "
              f"跌幅={period['cum_decline']:.2%}) ---")

        # 加载日线 CS (含 warmup)
        warmup_start = start_d - timedelta(days=WARMUP_DAYS)
        try:
            daily_cs = phase6.load_daily_cs(warmup_start, end_d, PILOT_FACTORS, warmup_days=WARMUP_DAYS)
            min60_eod = phase6.load_min60_eod(start_d, end_d, PILOT_FACTORS, warmup_days=30)
        except Exception as e:
            print(f"  数据加载失败: {e}")
            continue

        if daily_cs.is_empty() or min60_eod.is_empty():
            print(f"  无 CS 数据")
            continue

        # 先在完整历史上添加 rolling 分位列 (rolling 需要 history)
        # 排序确保 rolling.over("symbol") 正确
        daily_cs = daily_cs.sort(["symbol", "date"])
        min60_eod = min60_eod.sort(["symbol", "date"])
        for factor in PILOT_FACTORS:
            daily_cs = phase6.add_daily_quantiles(daily_cs, factor)
            min60_eod = phase6.add_min60_quantiles(min60_eod, factor)

        # 只保留信号日 T 的数据 (下跌起始日)
        # 注意: break_up_p30/break_down_p70 状态使用 val.shift(1) 比较前一日, 所以必须
        # 在完整序列上计算后再过滤
        signal_daily = daily_cs.filter(pl.col("date") == start_d)
        signal_min60 = min60_eod.filter(pl.col("date") == start_d)

        if signal_daily.is_empty() or signal_min60.is_empty():
            print(f"  信号日 {start_d} 无数据")
            continue

        # join 日线 + 60min
        df = signal_daily.join(signal_min60, on=["date", "symbol"], how="inner", suffix="_min60")
        print(f"  信号日股票数: {len(df)}")

        # 加载该周期的股票收益率 (从 Task 2 结果)
        period_returns = counter_trend_df.filter(
            (pl.col("period_start") == start_d) & (pl.col("period_end") == end_d)
        ).select(["symbol", "period_ret"])

        # 也需要全部股票的收益率 (包括非逆势的, 用于对比)
        # 从 raw/daily 加载
        raw_daily_dir = PROJECT_ROOT / "storage" / "raw" / "daily"
        start_year = start_d.year
        end_year = end_d.year
        files = []
        for y in range(start_year, end_year + 1):
            year_dir = raw_daily_dir / f"year={y}"
            if year_dir.exists():
                for month_dir in sorted(year_dir.iterdir()):
                    files.append(str(month_dir / "data.parquet"))

        if files:
            raw_df = pl.read_parquet(files, columns=["date", "symbol", "close"])
            raw_df = raw_df.filter((pl.col("date") >= start_d) & (pl.col("date") <= end_d))
            all_returns = (
                raw_df.sort(["symbol", "date"])
                .group_by("symbol")
                .agg([
                    pl.col("close").first().alias("start_close"),
                    pl.col("close").last().alias("end_close"),
                ])
                .with_columns(
                    (pl.col("end_close") / pl.col("start_close") - 1.0).alias("period_ret")
                )
                .select(["symbol", "period_ret"])
            )
        else:
            all_returns = period_returns

        # join 因子状态 + 收益率
        df = df.join(all_returns, on="symbol", how="inner")
        print(f"  有收益率数据的股票: {len(df)}")

        if df.is_empty():
            continue

        # ==== 1. 单因子状态分析 ===
        for factor in PILOT_FACTORS:
            d_col = f"d_{factor}"
            m_col = f"m_{factor}"
            # phase6 实际列名: _d_p10_{factor}, _d_p30_{factor}, _d_p70_{factor}, _d_p90_{factor}, _d_delta_{factor}
            d_p10_col = f"_d_p10_{factor}"
            m_p10_col = f"_m_p10_{factor}"

            if d_p10_col not in df.columns or m_p10_col not in df.columns:
                continue

            # 日线各状态的收益统计
            for state in STATE_TYPES:
                mask = phase6.daily_state_mask(factor, state)
                subset = df.filter(mask)
                if len(subset) < 10:
                    continue
                ct = subset.filter(pl.col("period_ret") > -0.05)
                all_single_stats.append({
                    "period_start": start_d,
                    "period_end": end_d,
                    "factor": factor,
                    "timeframe": "daily",
                    "state": state,
                    "n_stocks": len(subset),
                    "mean_ret": float(subset["period_ret"].mean()),
                    "ct_rate": len(ct) / len(subset),
                    "n_ct": len(ct),
                })

            # 60min 各状态的收益统计
            for state in STATE_TYPES:
                mask = phase6.min60_state_mask(factor, state)
                subset = df.filter(mask)
                if len(subset) < 10:
                    continue
                ct = subset.filter(pl.col("period_ret") > -0.05)
                all_single_stats.append({
                    "period_start": start_d,
                    "period_end": end_d,
                    "factor": factor,
                    "timeframe": "min60",
                    "state": state,
                    "n_stocks": len(subset),
                    "mean_ret": float(subset["period_ret"].mean()),
                    "ct_rate": len(ct) / len(subset),
                    "n_ct": len(ct),
                })

        # ==== 2. 跨周期 combo 分析 (daily × min60) ===
        for fa in PILOT_FACTORS:
            for fb in PILOT_FACTORS:
                for sa in STATE_TYPES:
                    mask_a = phase6.daily_state_mask(fa, sa)
                    for sb in STATE_TYPES:
                        mask_b = phase6.min60_state_mask(fb, sb)
                        subset = df.filter(mask_a & mask_b)
                        if len(subset) < 5:
                            continue
                        ct = subset.filter(pl.col("period_ret") > -0.05)
                        all_combo_stats.append({
                            "period_start": start_d,
                            "period_end": end_d,
                            "factor_a": fa,
                            "state_a": sa,
                            "factor_b": fb,
                            "state_b": sb,
                            "n_stocks": len(subset),
                            "mean_ret": float(subset["period_ret"].mean()),
                            "ct_rate": len(ct) / len(subset),
                            "n_ct": len(ct),
                        })

        # 清理
        del df, signal_daily, signal_min60
        import gc; gc.collect()

    # ==== 聚合结果 ===
    if not all_single_stats:
        print("\n无有效分析结果")
        return

    print(f"\n{'='*70}")
    print(" 因子状态分析汇总 (跨所有下跌周期)")
    print(f"{'='*70}")

    # 单因子状态聚合
    single_df = pl.DataFrame(all_single_stats)
    single_agg = (
        single_df.group_by(["factor", "timeframe", "state"])
        .agg([
            pl.len().alias("n_periods"),
            pl.col("n_stocks").sum().alias("total_stocks"),
            pl.col("mean_ret").mean().alias("avg_mean_ret"),
            pl.col("ct_rate").mean().alias("avg_ct_rate"),
            pl.col("mean_ret").std().alias("std_mean_ret"),
            (pl.col("mean_ret") > 0).sum().alias("n_positive_periods"),
        ])
        .filter(pl.col("n_periods") >= 3)  # 至少出现在3个周期中
        .sort("avg_ct_rate", descending=True)
    )

    print(f"\n--- 单因子状态 Top 20 (按逆势率排序) ---")
    print(single_agg.head(20))

    # combo 聚合
    combo_df = pl.DataFrame(all_combo_stats)
    combo_agg = (
        combo_df.group_by(["factor_a", "state_a", "factor_b", "state_b"])
        .agg([
            pl.len().alias("n_periods"),
            pl.col("n_stocks").sum().alias("total_stocks"),
            pl.col("mean_ret").mean().alias("avg_mean_ret"),
            pl.col("ct_rate").mean().alias("avg_ct_rate"),
            pl.col("mean_ret").std().alias("std_mean_ret"),
            (pl.col("mean_ret") > 0).sum().alias("n_positive_periods"),
        ])
        .filter((pl.col("n_periods") >= 3) & (pl.col("total_stocks") >= 50))
        .sort("avg_ct_rate", descending=True)
    )

    print(f"\n--- 跨周期 combo Top 30 (按逆势率排序) ---")
    print(combo_agg.head(30))

    # 保存结果
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    single_path = OUTPUT_DIR / "single_factor_stats.parquet"
    combo_path = OUTPUT_DIR / "combo_factor_stats.parquet"
    single_agg.write_parquet(str(single_path))
    combo_agg.write_parquet(str(combo_path))
    print(f"\n保存: {single_path}")
    print(f"保存: {combo_path}")

    # ==== 输出正收益物种 ===
    print(f"\n{'='*70}")
    print(" 下跌周期正收益物种候选 (逆势率>60%, 平均收益>0, 出现>=3个周期)")
    print(f"{'='*70}")

    positive_species = combo_agg.filter(
        (pl.col("avg_ct_rate") > 0.6) &
        (pl.col("avg_mean_ret") > 0) &
        (pl.col("n_periods") >= 3)
    ).sort("avg_mean_ret", descending=True)

    if len(positive_species) > 0:
        for r in positive_species.iter_rows(named=True):
            print(f"  D_{r['factor_a']}_{r['state_a']} × M_{r['factor_b']}_{r['state_b']}: "
                  f"逆势率={r['avg_ct_rate']:.1%}, 平均收益={r['avg_mean_ret']:.2%}, "
                  f"周期数={r['n_periods']}, 总股票={r['total_stocks']}")
    else:
        print("  (未找到严格符合条件的combo, 放宽到逆势率>50%)")
        relaxed = combo_agg.filter(
            (pl.col("avg_ct_rate") > 0.5) &
            (pl.col("avg_mean_ret") > 0) &
            (pl.col("n_periods") >= 3)
        ).sort("avg_mean_ret", descending=True)
        for r in relaxed.head(20).iter_rows(named=True):
            print(f"  D_{r['factor_a']}_{r['state_a']} × M_{r['factor_b']}_{r['state_b']}: "
                  f"逆势率={r['avg_ct_rate']:.1%}, 平均收益={r['avg_mean_ret']:.2%}, "
                  f"周期数={r['n_periods']}, 总股票={r['total_stocks']}")

    return single_agg, combo_agg


# ============== Task 3 V2: 因子轨迹-股价轨迹增强分析 ==============

def task3_trajectory_analysis(periods_df: pl.DataFrame, counter_trend_df: pl.DataFrame):
    """Task 3 V2: 因子轨迹分析 — 聚焦逆势股票的状态变化轨迹

    分析方法:
      1. 对每个下跌周期, 分逆势组(return > -5%) 和 弱势组(return < -10%)
      2. 计算每只股票在关键时间点 (T, T+5, 周期末) 的因子状态
      3. 构建状态变化事件: T日状态 -> T+5日状态 (或 T->末)
      4. 对比逆势组 vs 弱势组的状态变化分布
      5. 跨周期聚合, 找出逆势股票的特征轨迹

    输出:
      - 逆势股票的特征状态变化事件
      - 逆势 vs 弱势 的状态分布差异 (enrichment ratio)
      - 正收益物种候选 (跨周期稳定的逆势特征)
    """
    import importlib.util

    mp_native = Path("/home/falltree/zt-lab/sandbox/experiments/mp_native")
    spec6 = importlib.util.spec_from_file_location("phase6", str(mp_native / "06_cross_period_combo.py"))
    phase6 = importlib.util.module_from_spec(spec6)
    spec6.loader.exec_module(phase6)

    PILOT_FACTORS = phase6.PILOT_FACTORS
    STATE_TYPES = phase6.STATE_TYPES

    print("\n" + "=" * 70)
    print(" Task 3 V2: 因子轨迹-股价轨迹探索 (逆势股票特征轨迹)")
    print("=" * 70)
    print(f"  试点因子: {PILOT_FACTORS}")
    print(f"  状态类型: {STATE_TYPES}")
    print(f"  分析方法: T日→T+5日状态变化事件, 逆势组 vs 弱势组对比")

    WARMUP_DAYS = 200

    unique_periods = (
        periods_df
        .unique(subset=["start_date", "end_date"])
        .sort("start_date")
    )
    print(f"  去重后周期数: {len(unique_periods)}")

    raw_daily_dir = PROJECT_ROOT / "storage" / "raw" / "daily"
    all_trajectory_stats = []  # 状态变化事件统计
    all_state_contrast = []    # 逆势 vs 弱势 状态分布对比

    for i, period in enumerate(unique_periods.iter_rows(named=True)):
        start_d = period["start_date"]
        end_d = period["end_date"]
        n_days = period["n_trading_days"]

        print(f"\n--- [{i+1}/{len(unique_periods)}] {start_d} ~ {end_d} ({n_days}天) ---")

        # 加载完整周期 CS 数据 (含 warmup)
        warmup_start = start_d - timedelta(days=WARMUP_DAYS)
        try:
            daily_cs = phase6.load_daily_cs(warmup_start, end_d, PILOT_FACTORS, warmup_days=WARMUP_DAYS)
            min60_eod = phase6.load_min60_eod(start_d, end_d, PILOT_FACTORS, warmup_days=30)
        except Exception as e:
            print(f"  数据加载失败: {e}")
            continue

        if daily_cs.is_empty() or min60_eod.is_empty():
            continue

        # 添加 rolling 分位列 (在完整历史上)
        daily_cs = daily_cs.sort(["symbol", "date"])
        min60_eod = min60_eod.sort(["symbol", "date"])
        for factor in PILOT_FACTORS:
            daily_cs = phase6.add_daily_quantiles(daily_cs, factor)
            min60_eod = phase6.add_min60_quantiles(min60_eod, factor)

        # 加载收益率
        start_year = start_d.year
        end_year = end_d.year
        files = []
        for y in range(start_year, end_year + 1):
            year_dir = raw_daily_dir / f"year={y}"
            if year_dir.exists():
                for month_dir in sorted(year_dir.iterdir()):
                    files.append(str(month_dir / "data.parquet"))

        if not files:
            continue

        raw_df = pl.read_parquet(files, columns=["date", "symbol", "close"])
        raw_df = raw_df.filter((pl.col("date") >= start_d) & (pl.col("date") <= end_d))
        all_returns = (
            raw_df.sort(["symbol", "date"])
            .group_by("symbol")
            .agg([
                pl.col("close").first().alias("start_close"),
                pl.col("close").last().alias("end_close"),
            ])
            .with_columns(
                (pl.col("end_close") / pl.col("start_close") - 1.0).alias("period_ret")
            )
            .select(["symbol", "period_ret"])
        )

        # 定义逆势组和弱势组
        # 逆势: return > -5% (上涨或跌幅<5%)
        # 弱势: return < -10% (跌幅大于10%, 跟随或超过指数跌幅)
        counter_trend_stocks = all_returns.filter(pl.col("period_ret") > -0.05)["symbol"].to_list()
        weak_stocks = all_returns.filter(pl.col("period_ret") < -0.10)["symbol"].to_list()

        print(f"  逆势股票(return>-5%): {len(counter_trend_stocks)}, "
              f"弱势股票(return<-10%): {len(weak_stocks)}")

        if len(counter_trend_stocks) < 20 or len(weak_stocks) < 20:
            print(f"  样本不足, 跳过")
            continue

        # 找 T+5 日 (信号日后第5个交易日)
        dates_in_period = sorted(daily_cs.filter(pl.col("date") >= start_d)["date"].unique().to_list())
        if len(dates_in_period) < 6:
            continue
        t5_date = dates_in_period[5] if len(dates_in_period) > 5 else dates_in_period[-1]

        # 计算每个时间点的因子状态
        for factor in PILOT_FACTORS:
            for timeframe, cs_df, mask_fn, prefix in [
                ("daily", daily_cs, phase6.daily_state_mask, "d"),
                ("min60", min60_eod, phase6.min60_state_mask, "m"),
            ]:
                # T日状态
                t_data = cs_df.filter(pl.col("date") == start_d)
                # T+5日状态
                t5_data = cs_df.filter(pl.col("date") == t5_date)

                if t_data.is_empty() or t5_data.is_empty():
                    continue

                # 计算每个状态在T日和T+5日的mask
                for state_t in STATE_TYPES:
                    mask_t = mask_fn(factor, state_t)
                    t_in_state = t_data.filter(mask_t)["symbol"].to_list()

                    if len(t_in_state) < 5:
                        continue

                    # 看这些股票在T+5日的状态分布
                    t5_of_t = t5_data.filter(pl.col("symbol").is_in(t_in_state))
                    if t5_of_t.is_empty():
                        continue

                    for state_t5 in STATE_TYPES:
                        mask_t5 = mask_fn(factor, state_t5)
                        transition = t5_of_t.filter(mask_t5)["symbol"].to_list()
                        n_trans = len(transition)
                        if n_trans < 3:
                            continue

                        # 逆势/弱势占比
                        n_ct = len([s for s in transition if s in counter_trend_stocks])
                        n_wk = len([s for s in transition if s in weak_stocks])

                        all_trajectory_stats.append({
                            "period_start": start_d,
                            "period_end": end_d,
                            "factor": factor,
                            "timeframe": timeframe,
                            "state_t": state_t,
                            "state_t5": state_t5,
                            "n_stocks": n_trans,
                            "n_counter_trend": n_ct,
                            "n_weak": n_wk,
                            "ct_rate": n_ct / n_trans if n_trans > 0 else 0,
                            "wk_rate": n_wk / n_trans if n_trans > 0 else 0,
                        })

                # T日状态分布对比: 逆势 vs 弱势
                for state in STATE_TYPES:
                    mask = mask_fn(factor, state)
                    ct_in_state = t_data.filter(mask & pl.col("symbol").is_in(counter_trend_stocks))
                    wk_in_state = t_data.filter(mask & pl.col("symbol").is_in(weak_stocks))

                    n_ct_state = len(ct_in_state)
                    n_wk_state = len(wk_in_state)
                    n_ct_total = len(counter_trend_stocks)
                    n_wk_total = len(weak_stocks)

                    if n_ct_state < 3 or n_wk_state < 3:
                        continue

                    ct_pct = n_ct_state / n_ct_total
                    wk_pct = n_wk_state / n_wk_total
                    enrichment = ct_pct / wk_pct if wk_pct > 0 else 0

                    all_state_contrast.append({
                        "period_start": start_d,
                        "factor": factor,
                        "timeframe": timeframe,
                        "state": state,
                        "n_ct": n_ct_state,
                        "n_wk": n_wk_state,
                        "ct_pct": ct_pct,
                        "wk_pct": wk_pct,
                        "enrichment": enrichment,
                    })

        del daily_cs, min60_eod
        import gc; gc.collect()

    # ==== 聚合 ====
    if not all_trajectory_stats:
        print("\n无有效轨迹分析结果")
        return

    print(f"\n{'='*70}")
    print(" 因子状态变化轨迹分析汇总")
    print(f"{'='*70}")

    # 1. 状态变化事件聚合 (T -> T+5)
    traj_df = pl.DataFrame(all_trajectory_stats)
    traj_agg = (
        traj_df.group_by(["factor", "timeframe", "state_t", "state_t5"])
        .agg([
            pl.len().alias("n_periods"),
            pl.col("n_stocks").sum().alias("total_stocks"),
            pl.col("n_counter_trend").sum().alias("total_ct"),
            pl.col("n_weak").sum().alias("total_wk"),
            pl.col("ct_rate").mean().alias("avg_ct_rate"),
            pl.col("wk_rate").mean().alias("avg_wk_rate"),
        ])
        .filter(pl.col("n_periods") >= 3)
        .with_columns(
            (pl.col("total_ct") / pl.col("total_stocks")).alias("overall_ct_rate"),
            (pl.col("total_ct") / pl.col("total_stocks") - pl.col("total_wk") / pl.col("total_stocks")).alias("ct_wk_spread"),
        )
        .sort("overall_ct_rate", descending=True)
    )

    print(f"\n--- 状态变化事件 Top 25 (T日→T+5日, 按逆势率排序) ---")
    print(traj_agg.head(25))

    # 2. 逆势 vs 弱势 状态分布对比
    contrast_df = pl.DataFrame(all_state_contrast)
    contrast_agg = (
        contrast_df.group_by(["factor", "timeframe", "state"])
        .agg([
            pl.len().alias("n_periods"),
            pl.col("ct_pct").mean().alias("avg_ct_pct"),
            pl.col("wk_pct").mean().alias("avg_wk_pct"),
            pl.col("enrichment").mean().alias("avg_enrichment"),
            (pl.col("enrichment") > 1.0).sum().alias("n_enriched"),
        ])
        .filter(pl.col("n_periods") >= 3)
        .sort("avg_enrichment", descending=True)
    )

    print(f"\n--- 逆势股票特征状态 (逆势/弱势占比 enrichment) Top 20 ---")
    print(contrast_agg.head(20))

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    traj_path = OUTPUT_DIR / "trajectory_stats.parquet"
    contrast_path = OUTPUT_DIR / "state_contrast.parquet"
    traj_agg.write_parquet(str(traj_path))
    contrast_agg.write_parquet(str(contrast_path))
    print(f"\n保存: {traj_path}")
    print(f"保存: {contrast_path}")

    # ==== 输出正收益物种候选 ====
    print(f"\n{'='*70}")
    print(" 下跌周期正收益物种候选 (基于状态变化轨迹)")
    print(f"{'='*70}")

    # 逆势率 > 50% 的状态变化事件
    positive_traj = traj_agg.filter(
        (pl.col("overall_ct_rate") > 0.5) &
        (pl.col("total_stocks") >= 50) &
        (pl.col("n_periods") >= 3)
    ).sort("overall_ct_rate", descending=True)

    if len(positive_traj) > 0:
        print(f"\n--- 逆势率>50%的状态变化事件 (T日→T+5日) ---")
        for r in positive_traj.head(20).iter_rows(named=True):
            print(f"  {r['timeframe'][:1].upper()}_{r['factor']} {r['state_t']} → {r['state_t5']}: "
                  f"逆势率={r['overall_ct_rate']:.1%}, 逆势-弱势差={r['ct_wk_spread']:.1%}, "
                  f"周期数={r['n_periods']}, 总股票={r['total_stocks']}")
    else:
        print("  (无逆势率>50%的状态变化事件, 展示逆势率>40%的)")
        relaxed = traj_agg.filter(
            (pl.col("overall_ct_rate") > 0.4) &
            (pl.col("total_stocks") >= 50) &
            (pl.col("n_periods") >= 3)
        ).sort("overall_ct_rate", descending=True)
        for r in relaxed.head(20).iter_rows(named=True):
            print(f"  {r['timeframe'][:1].upper()}_{r['factor']} {r['state_t']} → {r['state_t5']}: "
                  f"逆势率={r['overall_ct_rate']:.1%}, 逆势-弱势差={r['ct_wk_spread']:.1%}, "
                  f"周期数={r['n_periods']}, 总股票={r['total_stocks']}")

    # enrichment > 1.5 的状态 (逆势股票显著聚集)
    print(f"\n--- 逆势股票显著聚集的因子状态 (enrichment > 1.3) ---")
    enriched = contrast_agg.filter(
        (pl.col("avg_enrichment") > 1.3) &
        (pl.col("n_periods") >= 3)
    ).sort("avg_enrichment", descending=True)

    if len(enriched) > 0:
        for r in enriched.head(20).iter_rows(named=True):
            print(f"  {r['timeframe'][:1].upper()}_{r['factor']} {r['state']}: "
                  f"enrichment={r['avg_enrichment']:.2f}x "
                  f"(逆势占比={r['avg_ct_pct']:.1%} vs 弱势占比={r['avg_wk_pct']:.1%}, "
                  f"周期数={r['n_periods']}, enriched={r['n_enriched']}/{r['n_periods']})")
    else:
        print("  (无 enrichment > 1.3 的状态)")

    return traj_agg, contrast_agg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下跌时间段研究")
    parser.add_argument("--task", type=str, default="1",
                        help="任务: 1, 12, 2, 3, 3v2, all (3=信号日状态分析, 3v2=因子轨迹分析)")
    args = parser.parse_args()

    t0 = time.time()

    if args.task in ("1", "all"):
        periods_df = task1_find_decline_periods()
    else:
        # 从文件加载
        periods_path = OUTPUT_DIR / "decline_periods.parquet"
        if not periods_path.exists():
            print("请先运行 Task 1: --task 1")
            sys.exit(1)
        periods_df = pl.read_parquet(str(periods_path))

    need_ct = args.task in ("12", "2", "3", "3v2", "all")
    if need_ct:
        if args.task in ("12", "2", "all"):
            counter_trend_df = task2_find_counter_trend_stocks(periods_df)
        else:
            ct_path = OUTPUT_DIR / "counter_trend_stocks.parquet"
            if not ct_path.exists():
                print("请先运行 Task 2: --task 12")
                sys.exit(1)
            counter_trend_df = pl.read_parquet(str(ct_path))
    else:
        counter_trend_df = None

    if args.task in ("3", "all"):
        task3_factor_trajectory_analysis(periods_df, counter_trend_df)

    if args.task in ("3v2", "all"):
        if counter_trend_df is None:
            ct_path = OUTPUT_DIR / "counter_trend_stocks.parquet"
            if not ct_path.exists():
                print("请先运行 Task 2: --task 12")
                sys.exit(1)
            counter_trend_df = pl.read_parquet(str(ct_path))
        task3_trajectory_analysis(periods_df, counter_trend_df)

    print(f"\n总耗时: {time.time() - t0:.1f}s")
