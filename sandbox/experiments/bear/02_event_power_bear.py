"""阶段2: 事件预测力分析

在熊市段在线计算3类事件, 分析事件触发股 T+1~T+5 超额收益:
  - critical: compression_setup / decel_bear_* / div_build_bear_* / sync_bear
  - enhanced: Transition 事件 (超卖反弹/超买回落等)
  - propagation: propagation_follower (量价孕育跟随)
输出 bear_event_power_report.txt, 找出熊市正催化剂事件.
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import glob
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import numpy as np

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"
CS_DAILY_DIR = PROJECT_ROOT / "storage" / "cs" / "daily"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

HOLD_DAYS = [1, 3, 5]

# 主熊段 (全年段, 含预热期)
BEAR_SEGS = [
    ("bear_2018", 2018, date(2018, 1, 1), date(2018, 12, 31)),
    ("bear_2022", 2022, date(2022, 1, 1), date(2022, 12, 31)),
    ("bear_2023", 2023, date(2023, 1, 1), date(2023, 12, 31)),
]


def load_cs_with_warmup(year: int, seg_start: date, seg_end: date) -> pl.DataFrame:
    """加载熊段CS数据 + 前60天预热(跨年)"""
    # 预热: 前一年最后2个月
    warmup_year = year - 1
    files = []
    for m in [11, 12]:
        f = CS_DAILY_DIR / f"year={warmup_year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    # 熊段全年
    for m in range(1, 13):
        f = CS_DAILY_DIR / f"year={year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))

    if not files:
        return pl.DataFrame()
    cols = ["symbol", "date"] + FACTOR_COLS
    df = pl.read_parquet(files, columns=cols)
    return df


def load_close_matrix() -> pl.DataFrame:
    return pl.read_parquet(str(BEAR_DIR / "bear_close_matrix.parquet"))


def compute_forward_returns(df: pl.DataFrame, close_df: pl.DataFrame, hold_days: list) -> pl.DataFrame:
    """计算T+N收益并join到df"""
    trading_dates = sorted(close_df["date"].unique().to_list())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    close_idx = close_df.with_columns(
        pl.col("date").map_elements(lambda d: date_to_idx.get(d), return_dtype=pl.Int64).alias("didx")
    )

    df = df.join(close_idx.select(["symbol", "date", "close", "didx"]), on=["symbol", "date"], how="inner")

    for n in hold_days:
        target_map = pl.DataFrame([
            {"didx": idx, "tdidx": idx + n, "tdate": trading_dates[idx + n]}
            for idx in range(len(trading_dates) - n)
        ])
        df = df.join(target_map, on="didx", how="left")
        df = df.join(
            close_idx.select(["symbol", "date", "close"]).rename({"date": "tdate", "close": f"cl_t{n}"}),
            left_on=["symbol", "tdate"], right_on=["symbol", "tdate"], how="left",
        )
        df = df.with_columns(((pl.col(f"cl_t{n}") - pl.col("close")) / pl.col("close") * 100).alias(f"ret_t+{n}"))
        df = df.drop(["tdidx", "tdate", f"cl_t{n}"])

    return df.drop(["close", "didx"])


def analyze_long_events(events_df: pl.DataFrame, ret_df: pl.DataFrame, seg_id: str, seg_start: date, seg_end: date) -> list:
    """分析长格式事件(critical/propagation)的超额收益"""
    if events_df is None or len(events_df) == 0:
        return []

    # 重命名 code -> symbol
    if "code" in events_df.columns:
        events_df = events_df.rename({"code": "symbol"})

    # 过滤到熊段内
    events_df = events_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    if len(events_df) == 0:
        return []

    # join收益
    events_with_ret = events_df.join(
        ret_df.select(["symbol", "date"] + [f"ret_t+{n}" for n in HOLD_DAYS]),
        on=["symbol", "date"], how="inner",
    )

    results = []
    for event_name in events_with_ret["event_name"].unique().to_list():
        sub = events_with_ret.filter(pl.col("event_name") == event_name)
        if len(sub) < 30:  # 样本太少跳过
            continue
        row = {"seg": seg_id, "event": event_name, "n_events": len(sub)}
        for n in HOLD_DAYS:
            col = f"ret_t+{n}"
            valid = sub.filter(pl.col(col).is_not_null())
            if len(valid) == 0:
                row[f"t+{n}_ret"] = None
            else:
                row[f"t+{n}_ret"] = valid[col].mean()
        results.append(row)
    return results


def analyze_wide_events(enh_df: pl.DataFrame, ret_df: pl.DataFrame, seg_id: str, seg_start: date, seg_end: date) -> list:
    """分析宽格式事件(enhanced)的超额收益"""
    if enh_df is None or len(enh_df) == 0:
        return []

    if "code" in enh_df.columns:
        enh_df = enh_df.rename({"code": "symbol"})

    enh_df = enh_df.filter(
        (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
    )
    if len(enh_df) == 0:
        return []

    # 找事件列(非date/symbol列, 且有触发)
    event_cols = [c for c in enh_df.columns if c not in ("date", "symbol")]
    # 只取Transition事件(状态转换, 熊市关注超卖反弹)
    trans_cols = [c for c in event_cols if "_to_" in c]
    if not trans_cols:
        return []

    # join收益
    enh_with_ret = enh_df.join(
        ret_df.select(["symbol", "date"] + [f"ret_t+{n}" for n in HOLD_DAYS]),
        on=["symbol", "date"], how="inner",
    )

    results = []
    for col in trans_cols:
        # 只统计触发的事件(intensity > 0)
        sub = enh_with_ret.filter(pl.col(col) > 0)
        if len(sub) < 30:
            continue
        row = {"seg": seg_id, "event": col, "n_events": len(sub)}
        for n in HOLD_DAYS:
            rcol = f"ret_t+{n}"
            valid = sub.filter(pl.col(rcol).is_not_null())
            row[f"t+{n}_ret"] = valid[rcol].mean() if len(valid) > 0 else None
        results.append(row)
    return results


def main():
    print("=" * 70)
    print(" 阶段2: 事件预测力分析 (熊市段)")
    print("=" * 70)

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    # 计算全市场基准收益(每日全市场均值)
    print("\n计算全市场基准收益...")

    all_results = []

    for seg_id, year, seg_start, seg_end in BEAR_SEGS:
        print(f"\n{'='*60}")
        print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        print(f"{'='*60}")

        # 1. 加载CS数据(含预热)
        print(f"  加载CS数据(含前2月预热)...")
        cs_df = load_cs_with_warmup(year, seg_start, seg_end)
        if cs_df.is_empty():
            print(f"  无CS数据, 跳过")
            continue
        print(f"  CS数据: {len(cs_df)} 行, {cs_df['date'].n_unique()} 天")

        # 2. join close
        print(f"  join close...")
        cs_with_close = cs_df.join(
            close_df.select(["symbol", "date", "close"]),
            on=["symbol", "date"], how="inner",
        )
        print(f"  带close: {len(cs_with_close)} 行")

        # 3. 计算前向收益(用于后续事件分析)
        print(f"  计算前向收益 T+{HOLD_DAYS}...")
        ret_df = compute_forward_returns(cs_with_close, close_df, HOLD_DAYS)

        # 熊段内的收益数据
        seg_ret = ret_df.filter(
            (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
        )
        print(f"  熊段收益数据: {len(seg_ret)} 行")

        # 计算每日全市场基准
        baseline = {}
        for n in HOLD_DAYS:
            col = f"ret_t+{n}"
            daily_mean = seg_ret.filter(pl.col(col).is_not_null()).group_by("date").agg(pl.col(col).mean().alias("avg"))
            baseline[n] = daily_mean["avg"].mean()
        print(f"  基准收益: " + " ".join(f"T+{n}={baseline[n]:.3f}%" for n in HOLD_DAYS))

        # 4. 计算critical事件
        print(f"  计算critical事件...")
        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine
            crit_ev = CriticalEventEngine.compute_events(cs_with_close)
            print(f"  critical事件: {len(crit_ev)} 行")
            # 只取bear类事件
            if len(crit_ev) > 0:
                crit_bear = crit_ev.filter(
                    pl.col("event_name").str.starts_with("decel_bear_")
                    | pl.col("event_name").str.starts_with("div_build_bear_")
                    | (pl.col("event_name") == "sync_bear")
                    | (pl.col("event_name") == "compression_setup")
                )
                print(f"  bear类critical事件: {len(crit_bear)} 行")
                crit_results = analyze_long_events(crit_bear, ret_df, seg_id, seg_start, seg_end)
                # 加基准超额
                for r in crit_results:
                    for n in HOLD_DAYS:
                        if r.get(f"t+{n}_ret") is not None:
                            r[f"t+{n}_excess"] = r[f"t+{n}_ret"] - baseline[n]
                        else:
                            r[f"t+{n}_excess"] = None
                    r["type"] = "critical"
                all_results.extend(crit_results)
        except Exception as e:
            print(f"  critical事件计算失败: {e}")

        # 5. 计算enhanced事件(Transition类)
        print(f"  计算enhanced事件...")
        try:
            from trainer.genome.enhanced_event_engine import EnhancedEventEngine
            enh_ev = EnhancedEventEngine.compute_events(cs_with_close)
            print(f"  enhanced事件: {len(enh_ev)} 行, {len(enh_ev.columns)} 列")
            enh_results = analyze_wide_events(enh_ev, ret_df, seg_id, seg_start, seg_end)
            for r in enh_results:
                for n in HOLD_DAYS:
                    if r.get(f"t+{n}_ret") is not None:
                        r[f"t+{n}_excess"] = r[f"t+{n}_ret"] - baseline[n]
                    else:
                        r[f"t+{n}_excess"] = None
                r["type"] = "enhanced"
            all_results.extend(enh_results)
        except Exception as e:
            print(f"  enhanced事件计算失败: {e}")

        # 6. 计算propagation事件
        print(f"  计算propagation事件...")
        try:
            from trainer.genome.propagation_event_engine import PropagationEventEngine
            prop_ev = PropagationEventEngine.compute_events(cs_with_close)
            print(f"  propagation事件: {len(prop_ev)} 行")
            if len(prop_ev) > 0:
                prop_follow = prop_ev.filter(pl.col("event_name") == "propagation_follower")
                print(f"  follower事件: {len(prop_follow)} 行")
                prop_results = analyze_long_events(prop_follow, ret_df, seg_id, seg_start, seg_end)
                for r in prop_results:
                    for n in HOLD_DAYS:
                        if r.get(f"t+{n}_ret") is not None:
                            r[f"t+{n}_excess"] = r[f"t+{n}_ret"] - baseline[n]
                        else:
                            r[f"t+{n}_excess"] = None
                    r["type"] = "propagation"
                all_results.extend(prop_results)
        except Exception as e:
            print(f"  propagation事件计算失败: {e}")

    # 生成报告
    print("\n\n" + "=" * 70)
    print(" 生成事件预测力报告")
    print("=" * 70)

    report = []
    report.append("=" * 80)
    report.append(" 熊市事件预测力分析报告")
    report.append("=" * 80)
    report.append("")
    report.append(f"熊市段: {[s[0] for s in BEAR_SEGS]}")
    report.append(f"事件类型: critical(bear类) + enhanced(Transition) + propagation(follower)")
    report.append(f"持仓周期: T+{HOLD_DAYS}")
    report.append("")

    if not all_results:
        report.append("无事件分析结果")
    else:
        results_df = pl.DataFrame(all_results)

        # 跨段汇总: 按事件名聚合
        report.append("【跨熊段事件 T+5 平均超额收益 排序 (TOP 20)】")
        report.append("-" * 80)
        report.append(f"{'事件':<35} {'类型':<12} {'T+5超额%':>10} {'T+5收益%':>10} {'样本':>8}")
        report.append("-" * 80)

        # 按事件名聚合
        agg = (
            results_df.filter(pl.col("t+5_excess").is_not_null())
            .group_by(["event", "type"])
            .agg([
                pl.col("t+5_excess").mean().alias("avg_excess"),
                pl.col("t+5_ret").mean().alias("avg_ret"),
                pl.col("n_events").sum().alias("total_n"),
            ])
            .sort("avg_excess", descending=True)
        )

        for row in agg.head(20).iter_rows(named=True):
            report.append(
                f"{row['event'][:34]:<35} {row['type']:<12} "
                f"{row['avg_excess']:>10.3f} {row['avg_ret']:>10.3f} {row['total_n']:>8}"
            )

        report.append("")
        report.append("【跨熊段事件 T+1 平均超额收益 排序 (TOP 15)】")
        report.append("-" * 80)
        report.append(f"{'事件':<35} {'类型':<12} {'T+1超额%':>10} {'T+1收益%':>10} {'样本':>8}")
        report.append("-" * 80)

        agg1 = (
            results_df.filter(pl.col("t+1_excess").is_not_null())
            .group_by(["event", "type"])
            .agg([
                pl.col("t+1_excess").mean().alias("avg_excess"),
                pl.col("t+1_ret").mean().alias("avg_ret"),
                pl.col("n_events").sum().alias("total_n"),
            ])
            .sort("avg_excess", descending=True)
        )
        for row in agg1.head(15).iter_rows(named=True):
            report.append(
                f"{row['event'][:34]:<35} {row['type']:<12} "
                f"{row['avg_excess']:>10.3f} {row['avg_ret']:>10.3f} {row['total_n']:>8}"
            )

        # 各熊段TOP事件
        report.append("")
        report.append("【各熊段 T+5 超额 TOP 5 事件】")
        report.append("-" * 80)
        for seg_id, _, _, _ in BEAR_SEGS:
            seg_data = results_df.filter((pl.col("seg") == seg_id) & pl.col("t+5_excess").is_not_null())
            if len(seg_data) == 0:
                continue
            report.append(f"  {seg_id}:")
            top5 = seg_data.sort("t+5_excess", descending=True).head(5)
            for row in top5.iter_rows(named=True):
                report.append(
                    f"    {row['event'][:34]:<35} {row['type']:<10} "
                    f"excess={row['t+5_excess']:.3f}% ret={row['t+5_ret']:.3f}% n={row['n_events']}"
                )

        # 结论
        report.append("")
        report.append("=" * 80)
        report.append("【结论】")
        report.append("=" * 80)
        pos_events = agg.filter(pl.col("avg_excess") > 0)
        if len(pos_events) > 0:
            report.append(f"T+5 正超额事件 ({len(pos_events)} 个):")
            for row in pos_events.head(10).iter_rows(named=True):
                report.append(f"  {row['event']} ({row['type']}): 超额={row['avg_excess']:.3f}% 收益={row['avg_ret']:.3f}% 样本={row['total_n']}")
        else:
            report.append("无T+5正超额事件")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "bear_event_power_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
