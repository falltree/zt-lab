"""37 熊市强势股启动前因子状态分析 — 真正的"启动前"信号

36 号失败原因:
  35 号发现的 21 个"显著因子"全部是动量/超买特征 (KDJ/RSI/MACD/BOLL上轨/量能放大)
  → 这些是"启动中段"特征, 不是"启动前"特征
  → 评分越高选到超买股, T+5d必然下跌 (mean -1.84%, big_dn 38%)

本脚本核心思路 (真正的反向工程):
  1. 事后强势股 = bear regime 中 T+5d >= 8% 的股票 (同 35 号)
  2. 但不是分析 T 日 (5天大涨起点) 的因子, 而是分析 T-1, T-3, T-5, T-10 的因子
  3. 在那些"启动前"时间点, 强势股应该处于"蓄势/未启动"状态
  4. 对比强势股 vs 一般股票的"启动前"因子差异
  5. 找出真正"启动前"的显著信号 (可能是底部反转/资金潜伏/量价背离等)

关键观察:
  - T+5d大涨的"起点"T日: 强势股已经动量偏高 (35号发现)
  - 这意味着强势股在 T-1, T-3 已经有所动作, T-5, T-10 应该处于蓄势
  - 真正的"启动前信号"应该出现在 T-3 ~ T-10 (蓄势期)

输出: 37_bear_strong_pre_start_multi_horizon.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import date, timedelta

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"
OUTPUT_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "july_reversal_v4"
REPORT_PATH = OUTPUT_DIR / "37_bear_strong_pre_start_multi_horizon.txt"

# 33 个 CS 因子
ALL_FACTORS = [
    "pdi", "mdi", "adx",
    "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3",
    "k", "d", "j",
    "cci", "adtm",
    "vol", "mavol5", "mavol35",
    "ub", "lb", "mb", "band_width", "bb",
    "dif", "dea", "macd",
]

# 启动前时间点 (相对于 T 日)
PRE_START_OFFSETS = [-1, -3, -5, -10, -15]

# 事后强势股定义
STRONG_THRESHOLD = 0.08  # T+5d >= 8%
GENERAL_UPPER = 0.0      # 一般股票: T+5d < 0
DOWN_THRESHOLD = -0.05   # 下跌股: T+5d <= -5%

WARMUP_DAYS = 200
FORWARD_DAYS = 5


def log(msg):
    print(msg)


def _list_parquet_files(start, end, base_dir):
    files = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        f = base_dir / f"year={y}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return files


def load_raw_close(start_date, end_date):
    files = _list_parquet_files(start_date, end_date, RAW_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    raw = pl.read_parquet(files, columns=["symbol", "date", "close", "volume"])
    raw = raw.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
    raw = raw.sort(["symbol", "date"]).unique(subset=["symbol", "date"])
    return raw


def load_cs_factors(start_date, end_date, factors):
    warmup_start = start_date - timedelta(days=WARMUP_DAYS * 2)
    files = _list_parquet_files(warmup_start, end_date, CS_DAILY_DIR)
    if not files:
        return pl.DataFrame()
    cs = pl.read_parquet(files, columns=["symbol", "date"] + factors)
    cs = cs.filter((pl.col("date") >= warmup_start) & (pl.col("date") <= end_date))
    cs = cs.rename({f: f"d_{f}" for f in factors})
    return cs


def compute_market_features(raw):
    daily = raw.group_by("date", maintain_order=True).agg(
        pl.col("close").median().alias("market_close"),
    )
    daily = daily.sort("date")
    daily = daily.with_columns([
        pl.col("market_close").rolling_mean(20).alias("market_ma20"),
        pl.col("market_close").rolling_mean(60).alias("market_ma60"),
    ])
    daily = daily.with_columns(
        (pl.col("market_close") / pl.col("market_close").shift(5) - 1.0)
        .cast(pl.Float32).alias("market_ret_5d")
    )

    def _classify(ma20, ma60, ret5d):
        if ma60 is None or ma20 is None or ret5d is None:
            return None
        if isinstance(ret5d, float) and np.isnan(ret5d):
            return None
        if ret5d < -0.03:
            return "panic"
        if ma20 < ma60 and ret5d < -0.01:
            return "bear"
        if ma20 > ma60 and ret5d > 0:
            return "bull"
        return "sideways"

    ma20_arr = daily["market_ma20"].to_list()
    ma60_arr = daily["market_ma60"].to_list()
    ret5d_arr = daily["market_ret_5d"].to_list()
    regime_arr = [_classify(m20, m60, r) for m20, m60, r in zip(ma20_arr, ma60_arr, ret5d_arr)]
    daily = daily.with_columns(pl.Series("regime", regime_arr, dtype=pl.Utf8))
    daily = daily.filter(pl.col("regime").is_not_null())
    return daily.select(["date", "market_close", "market_ma20", "market_ma60",
                          "market_ret_5d", "regime"])


def compute_forward_returns(raw, forward_days=FORWARD_DAYS):
    raw = raw.sort(["symbol", "date"])
    raw = raw.with_columns(
        pl.col("close").shift(-forward_days).over("symbol").alias("close_t5")
    )
    raw = raw.with_columns(
        ((pl.col("close_t5") / pl.col("close")) - 1.0).cast(pl.Float32).alias("fwd_ret_5d")
    )
    raw = raw.filter(pl.col("close_t5").is_not_null())
    return raw.select(["date", "symbol", "close", "fwd_ret_5d"])


def build_offset_table(raw_with_cs, factors):
    """构建每个 (symbol, date) 在 T-1, T-3, T-5, T-10, T-15 的因子表

    返回: 每行包含 symbol, date (T日), 以及 d_x_Tm1, d_x_Tm3, d_x_Tm5, d_x_Tm10, d_x_Tm15
    """
    log(f"  构建 offset 因子表 ...")
    df = raw_with_cs.sort(["symbol", "date"])

    # 为每个 offset 创建带偏移的因子表
    offset_dfs = []
    for offset in PRE_START_OFFSETS:
        shift_n = -offset  # T-1 → shift(1) 取前一日
        # 偏移: T-1 表示"取 T 日之前 1 天的因子"
        cols = ["symbol", "date"] + [f"d_{f}" for f in factors]
        shifted = df.select(cols).with_columns(
            pl.col("date").shift(shift_n).over("symbol").alias("_join_date")
        )
        # 删除原 date, 用 _join_date 作为 T 日
        shifted = shifted.drop("date").rename({"_join_date": "date"})
        # 重命名因子列为 d_x_TmN
        rename_map = {f"d_{f}": f"d_{f}_Tm{abs(offset)}" for f in factors}
        shifted = shifted.rename(rename_map)
        # 过滤无效行 (前 N 天无数据)
        shifted = shifted.filter(pl.col("date").is_not_null())
        offset_dfs.append(shifted)

    # 用 join 合并所有 offset
    base = df.select(["symbol", "date"])
    for od in offset_dfs:
        base = base.join(od, on=["symbol", "date"], how="left")

    return base


def analyze_horizon(strong_df, general_df, factors, horizon_label):
    """分析某个时间点 (T-1/T-3/T-5/T-10) 的因子差异

    返回: list of dict, 每个因子一行
    """
    suffix = f"_Tm{horizon_label}"
    results = []

    for f in factors:
        col = f"d_{f}{suffix}"
        if col not in strong_df.columns:
            continue
        s_vals = strong_df[col].drop_nulls().to_numpy()
        g_vals = general_df[col].drop_nulls().to_numpy()
        if len(s_vals) == 0 or len(g_vals) == 0:
            continue
        s_vals = s_vals[np.isfinite(s_vals)]
        g_vals = g_vals[np.isfinite(g_vals)]
        if len(s_vals) == 0 or len(g_vals) == 0:
            continue
        s_mean = float(np.mean(s_vals))
        g_mean = float(np.mean(g_vals))
        # 标准化差异 (按一般股票的std)
        g_std = float(np.std(g_vals))
        if g_std == 0:
            diff_std = 0.0
        else:
            diff_std = (s_mean - g_mean) / g_std

        results.append({
            "factor": f,
            "strong_mean": s_mean,
            "general_mean": g_mean,
            "diff": s_mean - g_mean,
            "diff_std": diff_std,
            "abs_diff_std": abs(diff_std),
        })

    results.sort(key=lambda x: x["abs_diff_std"], reverse=True)
    return results


def fmt_val(x, w=12):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'N/A':>{w}}"
    if abs(x) > 1000:
        return f"{x:>{w}.2f}"
    return f"{x:>{w}.4f}"


def main():
    log("=" * 100)
    log(" 37 熊市强势股启动前因子状态分析 — 真正的'启动前'信号")
    log("=" * 100)
    log("")
    log("36 号失败原因:")
    log("  35 号发现的 21 个'显著因子'全是动量/超买特征 → '启动中段'信号")
    log("  本脚本分析 T-1, T-3, T-5, T-10, T-15 的因子状态 (真正的'启动前')")
    log("")
    log("研究目标:")
    log("  - 找出强势股在'启动前'(尚未大涨)的因子状态特征")
    log("  - 这些特征应该是'蓄势/底部反转/资金潜伏'类, 而非'动量/超买'类")
    log("")
    log(f"事后强势股定义: bear regime 中 T+5d >= {STRONG_THRESHOLD*100:.0f}%")
    log(f"一般股票: T+5d < {GENERAL_UPPER*100:.0f}%")
    log(f"下跌股: T+5d <= {DOWN_THRESHOLD*100:.0f}%")
    log(f"启动前时间点: T{PRE_START_OFFSETS}")
    log("")

    # Step 1: 加载数据
    log("[Step 1] 加载 raw close + CS 因子 ...")
    min_date = date(2022, 1, 1)
    max_date = date(2026, 7, 17)
    raw_start = min_date - timedelta(days=400)
    raw_end = max_date + timedelta(days=15)

    raw = load_raw_close(raw_start, raw_end)
    cs = load_cs_factors(min_date, max_date, ALL_FACTORS)
    log(f"  raw: {len(raw):,} 行")
    log(f"  cs: {len(cs):,} 行")

    # Step 2: forward return + regime
    log(f"\n[Step 2] 计算 forward return + market regime ...")
    fwd = compute_forward_returns(raw, FORWARD_DAYS)
    regime_df = compute_market_features(raw)

    # Step 3: 合并 CS + regime
    log(f"\n[Step 3] 合并数据 + regime ...")
    df = raw.select(["symbol", "date", "close", "volume"]).join(
        cs, on=["symbol", "date"], how="inner"
    )
    df = df.join(regime_df.select(["date", "market_ret_5d", "regime"]),
                 on="date", how="left")
    df = df.filter((pl.col("date") >= min_date) & (pl.col("date") <= max_date))
    df = df.sort(["symbol", "date"])
    log(f"  合并后: {len(df):,} 行")

    # Step 4: 关联 T+5d 收益 (按 symbol, date)
    log(f"\n[Step 4] 关联 T+5d 收益, 识别强势/一般/下跌股 ...")
    df = df.join(fwd.select(["date", "symbol", "fwd_ret_5d"]),
                 on=["date", "symbol"], how="left")

    # 仅保留 bear regime
    bear_df = df.filter(pl.col("regime") == "bear").filter(
        pl.col("fwd_ret_5d").is_not_null()
    )
    log(f"  Bear regime (有 T+5d): {len(bear_df):,} 行")

    strong_df = bear_df.filter(pl.col("fwd_ret_5d") >= STRONG_THRESHOLD)
    general_df = bear_df.filter(pl.col("fwd_ret_5d") < GENERAL_UPPER)
    down_df = bear_df.filter(pl.col("fwd_ret_5d") <= DOWN_THRESHOLD)
    log(f"  强势股 (T+5d >= {STRONG_THRESHOLD*100:.0f}%): {len(strong_df):,} 行 ({len(strong_df)/len(bear_df)*100:.2f}%)")
    log(f"  一般股票 (T+5d < 0): {len(general_df):,} 行 ({len(general_df)/len(bear_df)*100:.2f}%)")
    log(f"  下跌股 (T+5d <= {DOWN_THRESHOLD*100:.0f}%): {len(down_df):,} 行 ({len(down_df)/len(bear_df)*100:.2f}%)")

    # Step 5: 构建 offset 因子表 (T-1, T-3, T-5, T-10, T-15)
    log(f"\n[Step 5] 构建 offset 因子表 (T-1, T-3, T-5, T-10, T-15) ...")
    # 把 strong_df, general_df, down_df 的 (symbol, date) 作为基础
    # 然后为每个 (symbol, date) 关联前 N 天的因子

    # 用全量 df 构建 offset 表
    full_with_cs = df  # 已包含 d_x
    offset_table = build_offset_table(full_with_cs, ALL_FACTORS)
    log(f"  offset 表: {len(offset_table):,} 行")

    # 关联到 strong_df / general_df / down_df
    def _join_offsets(base_df):
        return base_df.select(["symbol", "date", "fwd_ret_5d"]).join(
            offset_table, on=["symbol", "date"], how="left"
        )

    strong_off = _join_offsets(strong_df)
    general_off = _join_offsets(general_df)
    down_off = _join_offsets(down_df)
    log(f"  强势股 + offset: {len(strong_off):,} 行")
    log(f"  一般股 + offset: {len(general_off):,} 行")
    log(f"  下跌股 + offset: {len(down_off):,} 行")

    # Step 6: 分析每个 horizon
    log(f"\n[Step 6] 分析各启动前时间点的因子差异 ...")

    lines = []
    lines.append("=" * 100)
    lines.append(" 37 熊市强势股启动前因子状态分析 — 真正的'启动前'信号")
    lines.append("=" * 100)
    lines.append(f"分析范围: {min_date} ~ {max_date}")
    lines.append(f"Forward horizon: T+{FORWARD_DAYS}d")
    lines.append("")
    lines.append("36 号失败原因:")
    lines.append("  35 号发现的 21 个'显著因子'全是动量/超买特征 → '启动中段'信号")
    lines.append("  本脚本分析 T-1, T-3, T-5, T-10, T-15 的因子状态 (真正的'启动前')")
    lines.append("")
    lines.append("研究目标:")
    lines.append("  - 找出强势股在'启动前'(尚未大涨)的因子状态特征")
    lines.append("  - 这些特征应该是'蓄势/底部反转/资金潜伏'类, 而非'动量/超买'类")
    lines.append("")
    lines.append(f"事后强势股定义: bear regime 中 T+5d >= {STRONG_THRESHOLD*100:.0f}%")
    lines.append(f"一般股票: T+5d < {GENERAL_UPPER*100:.0f}%")
    lines.append(f"下跌股: T+5d <= {DOWN_THRESHOLD*100:.0f}%")
    lines.append(f"启动前时间点: T{PRE_START_OFFSETS}")
    lines.append("")
    lines.append("=" * 100)
    lines.append(" 一、样本统计")
    lines.append("=" * 100)
    lines.append(f"\n  Bear regime 总样本 (有 T+5d 数据): {len(bear_df):,} 行")
    lines.append(f"  事后强势股 (T+5d >= {STRONG_THRESHOLD*100:.0f}%): {len(strong_df):,} 行 ({len(strong_df)/len(bear_df)*100:.2f}%)")
    lines.append(f"  一般股票 (T+5d < 0): {len(general_df):,} 行 ({len(general_df)/len(bear_df)*100:.2f}%)")
    lines.append(f"  下跌股 (T+5d <= {DOWN_THRESHOLD*100:.0f}%): {len(down_df):,} 行 ({len(down_df)/len(bear_df)*100:.2f}%)")
    lines.append("")

    # 各 horizon 的 top 10 显著因子
    horizon_results = {}
    for offset in PRE_START_OFFSETS:
        horizon_label = abs(offset)
        results = analyze_horizon(strong_off, general_off, ALL_FACTORS, horizon_label)
        horizon_results[horizon_label] = results

        lines.append("=" * 100)
        lines.append(f" 二、T-{horizon_label} 因子状态差异 (按 |强势 vs 一般| 标准化差异排序, Top 15)")
        lines.append("=" * 100)
        lines.append(f"\n  {'因子':<14}{'强势均值':>14}{'一般均值':>14}{'下跌均值':>14}{'差异(强-般)':>14}{'差异(强-跌)':>14}{'|强-般|std':>12}")
        lines.append("-" * 100)

        # 同时计算强势 vs 下跌的差异
        for r in results[:15]:
            f = r["factor"]
            # 找下跌股的均值
            col = f"d_{f}_Tm{horizon_label}"
            d_vals = down_off[col].drop_nulls().to_numpy()
            d_vals = d_vals[np.isfinite(d_vals)] if len(d_vals) > 0 else d_vals
            d_mean = float(np.mean(d_vals)) if len(d_vals) > 0 else np.nan
            diff_s_d = r["strong_mean"] - d_mean if not np.isnan(d_mean) else np.nan
            lines.append(
                f"  d_{f:<12}{fmt_val(r['strong_mean'], 12):>14}"
                f"{fmt_val(r['general_mean'], 12):>14}"
                f"{fmt_val(d_mean, 12):>14}"
                f"{fmt_val(r['diff'], 12):>14}"
                f"{fmt_val(diff_s_d, 12):>14}"
                f"{r['abs_diff_std']:>12.4f}"
            )
        lines.append("")

    # Step 7: 跨 horizon 对比 — 同一因子在不同时间点的差异
    lines.append("=" * 100)
    lines.append(" 三、跨 horizon 对比 — 35号发现的 21 因子在 T-1/T-3/T-5/T-10/T-15 的差异演变")
    lines.append("=" * 100)
    lines.append("  (验证这些'启动中段'因子在更早时间点是否仍然显著)")
    lines.append("")

    # 35 号发现的 21 个因子
    factors_35 = [
        "adtm", "band_width", "zd", "rsi3", "sd", "dea", "pdi", "rsi2", "d", "dif",
        "mdi", "ub", "mb", "mavol5", "vol", "lb", "mavol35", "k", "bb",
        "jqd", "jsd"
    ]

    lines.append(f"\n  {'因子':<14}{'T-1':>10}{'T-3':>10}{'T-5':>10}{'T-10':>10}{'T-15':>10}   {'T日(35号)':>10}")
    lines.append("-" * 90)
    for f in factors_35:
        row_str = f"  d_{f:<12}"
        for offset in PRE_START_OFFSETS:
            horizon_label = abs(offset)
            # 找这个因子在这个 horizon 的结果
            res = next((r for r in horizon_results[horizon_label] if r["factor"] == f), None)
            if res:
                row_str += f"{res['diff_std']:>10.3f}"
            else:
                row_str += f"{'N/A':>10}"
        # T 日 (35 号发现) 的差异 — 从 35 号报告硬编码
        t_day_diff = {
            "adtm": 0.3204, "band_width": 0.2983, "zd": 0.2811, "rsi3": 0.2704,
            "sd": 0.2700, "dea": 0.2006, "pdi": 0.1999, "rsi2": 0.1987,
            "d": 0.1823, "dif": 0.1766, "mdi": -0.1739, "ub": 0.1730,
            "mb": 0.1567, "mavol5": 0.1449, "vol": 0.1382, "lb": 0.1352,
            "mavol35": 0.1325, "k": 0.1239, "bb": 0.1225,
            "jqd": -0.1351, "jsd": -0.1019,
        }
        row_str += f"   {t_day_diff.get(f, 0):>10.3f}"
        lines.append(row_str)
    lines.append("")

    # Step 8: 关键发现 — 找出在 T-5/T-10 显著但在 T 日不显著的因子 (真正的"启动前"信号)
    lines.append("=" * 100)
    lines.append(" 四、关键发现 — '启动前'显著但'T日'不显著的因子 (真正的启动前信号候选)")
    lines.append("=" * 100)
    lines.append("  (差异方向: + 表示强势股偏高, - 表示强势股偏低)")
    lines.append("")

    # T-5 和 T-10 显著 (|diff_std| > 0.05) 但 T 日较弱 (|diff_std| < 0.1) 的因子
    t_day_diff = {
        "adtm": 0.3204, "band_width": 0.2983, "zd": 0.2811, "rsi3": 0.2704,
        "sd": 0.2700, "dea": 0.2006, "pdi": 0.1999, "rsi2": 0.1987,
        "d": 0.1823, "dif": 0.1766, "mdi": -0.1739, "ub": 0.1730,
        "mb": 0.1567, "mavol5": 0.1449, "vol": 0.1382, "lb": 0.1352,
        "mavol35": 0.1325, "k": 0.1239, "bb": 0.1225,
        "jqd": -0.1351, "jsd": -0.1019,
    }
    t_day_others = {  # 35号未列出的因子 (差异<0.05), 用 0 占位
        "pdi": 0.1999, "cci": 0.0855, "rsi1": 0.0790, "zl1": -0.0514,
        "qd": 0.0350, "zl6": -0.0270, "zl3": -0.0260, "j": 0.0237,
        "zl2": -0.0220, "macd": -0.0149, "adx": 0.0132, "zl12": 0.0022,
        "jzd": 0.0011, "lb": 0.1352,
    }

    # 收集所有因子的 T-1, T-3, T-5, T-10, T-15 差异
    all_factor_evolutions = []
    for f in ALL_FACTORS:
        evo = {"factor": f, "T_day": t_day_diff.get(f, 0.0)}
        for offset in PRE_START_OFFSETS:
            horizon_label = abs(offset)
            res = next((r for r in horizon_results[horizon_label] if r["factor"] == f), None)
            evo[f"Tm{horizon_label}"] = res["diff_std"] if res else 0.0
            evo[f"Tm{horizon_label}_abs"] = res["abs_diff_std"] if res else 0.0
        all_factor_evolutions.append(evo)

    # 排序: 按 T-5 + T-10 的 abs 之和降序
    all_factor_evolutions.sort(
        key=lambda x: x.get("Tm5_abs", 0) + x.get("Tm10_abs", 0),
        reverse=True
    )

    lines.append(f"  {'因子':<14}{'T-1':>10}{'T-3':>10}{'T-5':>10}{'T-10':>10}{'T-15':>10}{'T日':>10}   {'评价':<30}")
    lines.append("-" * 100)
    for evo in all_factor_evolutions[:30]:
        # 评价: 是否"启动前显著 + T日不显著"
        tm5 = evo.get("Tm5", 0)
        tm10 = evo.get("Tm10", 0)
        tm15 = evo.get("Tm15", 0)
        tday = evo.get("T_day", 0)
        pre_max = max(abs(tm5), abs(tm10), abs(tm15))
        if pre_max > 0.08 and abs(tday) < 0.05:
            comment = "✓ 启动前信号候选 (T日不显著)"
        elif pre_max > 0.08 and abs(tday) > 0.1:
            comment = "全程显著 (启动前+启动日)"
        elif pre_max > 0.05 and abs(tday) > 0.1:
            comment = "中段信号 (启动前中等, T日强)"
        elif pre_max < 0.03:
            comment = "无信号 (全程不显著)"
        else:
            comment = "弱信号"
        lines.append(
            f"  d_{evo['factor']:<12}"
            f"{evo.get('Tm1', 0):>10.3f}"
            f"{evo.get('Tm3', 0):>10.3f}"
            f"{evo.get('Tm5', 0):>10.3f}"
            f"{evo.get('Tm10', 0):>10.3f}"
            f"{evo.get('Tm15', 0):>10.3f}"
            f"{tday:>10.3f}   {comment}"
        )
    lines.append("")

    # Step 9: 总结
    lines.append("=" * 100)
    lines.append(" 五、总结")
    lines.append("=" * 100)
    lines.append("")
    lines.append("  1. 35号发现的21个'显著因子'是T日(5天大涨起点)的特征, 实为'启动中段'信号")
    lines.append("  2. 本脚本分析T-1/T-3/T-5/T-10/T-15的因子状态, 寻找真正的'启动前'信号")
    lines.append("  3. 关键发现: 哪些因子在 T-5/T-10 显著但 T 日不显著 → 这些是真正的'启动前'信号")
    lines.append("  4. 下一步: 用这些'启动前'因子构建评分, 在 T-5/T-3 时点选股, 验证 T+5d 收益")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    log(f"\n  报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()
