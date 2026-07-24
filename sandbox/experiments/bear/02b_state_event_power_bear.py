"""阶段2b: Layer 1 状态事件预测力分析

SingleEventEngine 将 33 因子转为离散状态事件(如 rsi1_OVERSOLD, mdi_TRENDING, vol_DRY).
分析每个状态事件在熊市段的 T+1/T+3/T+5 超额收益(触发股 vs 全市场基准).

输出 bear_state_event_power_report.txt
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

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

BEAR_SEGS = [
    ("bear_2018", 2018, date(2018, 1, 1), date(2018, 12, 31)),
    ("bear_2022", 2022, date(2022, 1, 1), date(2022, 12, 31)),
    ("bear_2023", 2023, date(2023, 1, 1), date(2023, 12, 31)),
]


def load_cs_with_warmup(year: int) -> pl.DataFrame:
    """加载熊段CS数据 + 前60天预热(跨年)"""
    warmup_year = year - 1
    files = []
    for m in [11, 12]:
        f = CS_DAILY_DIR / f"year={warmup_year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    for m in range(1, 13):
        f = CS_DAILY_DIR / f"year={year}" / f"month={m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
    if not files:
        return pl.DataFrame()
    cols = ["symbol", "date"] + FACTOR_COLS
    return pl.read_parquet(files, columns=cols)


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


def build_state_decoder() -> dict:
    """构建 state_id -> event_name 映射"""
    from trainer.genome.single_event_engine import FACTOR_STATES, _ORDERED_FACTORS
    decoder = {}
    for factor_id, factor_name in enumerate(_ORDERED_FACTORS):
        states = FACTOR_STATES[factor_name]
        for state_idx, state_name in enumerate(states):
            state_id = factor_id * 16 + state_idx
            decoder[int(state_id)] = f"{factor_name}_{state_name}"
    return decoder


def main():
    print("=" * 70)
    print(" 阶段2b: Layer 1 状态事件预测力分析 (熊市段)")
    print("=" * 70)

    from trainer.genome.single_event_engine import SingleEventEngine

    close_df = load_close_matrix()
    print(f"close矩阵: {len(close_df)} 行")

    decoder = build_state_decoder()
    print(f"状态事件映射: {len(decoder)} 种")

    all_results = []

    for seg_id, year, seg_start, seg_end in BEAR_SEGS:
        print(f"\n{'='*60}")
        print(f"  熊段: {seg_id} ({seg_start} ~ {seg_end})")
        print(f"{'='*60}")

        # 1. 加载CS数据(含预热)
        print(f"  加载CS数据(含前2月预热)...")
        cs_df = load_cs_with_warmup(year)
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

        # 3. 计算前向收益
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

        # 4. 计算 SingleEventEngine 状态事件
        print(f"  计算Layer 1状态事件...")
        try:
            single_events = SingleEventEngine.compute_events(cs_with_close)
            print(f"  状态事件: {len(single_events)} 行")
        except Exception as e:
            print(f"  状态事件计算失败: {e}")
            continue

        if single_events.is_empty():
            continue

        # 5. 解码 state_id -> event_name
        decoder_df = pl.DataFrame([
            {"state_id": k, "event_name": v} for k, v in decoder.items()
        ])
        single_events = single_events.join(decoder_df, on="state_id", how="left")

        # 过滤到熊段内
        single_events = single_events.filter(
            (pl.col("date") >= seg_start) & (pl.col("date") <= seg_end)
        )
        print(f"  熊段内状态事件: {len(single_events)} 行")

        if single_events.is_empty():
            continue

        # 6. join收益
        events_with_ret = single_events.join(
            seg_ret.select(["symbol", "date"] + [f"ret_t+{n}" for n in HOLD_DAYS]),
            left_on=["code", "date"], right_on=["symbol", "date"], how="inner",
        )
        print(f"  带收益状态事件: {len(events_with_ret)} 行")

        # 7. 按事件名分组统计
        for event_name in events_with_ret["event_name"].unique().to_list():
            sub = events_with_ret.filter(pl.col("event_name") == event_name)
            if len(sub) < 50:  # 样本太少跳过
                continue
            row = {"seg": seg_id, "event": event_name, "n_events": len(sub), "type": "state"}
            for n in HOLD_DAYS:
                col = f"ret_t+{n}"
                valid = sub.filter(pl.col(col).is_not_null())
                if len(valid) == 0:
                    row[f"t+{n}_ret"] = None
                    row[f"t+{n}_excess"] = None
                else:
                    mean_ret = valid[col].mean()
                    row[f"t+{n}_ret"] = mean_ret
                    row[f"t+{n}_excess"] = mean_ret - baseline[n]
            all_results.append(row)

    # 生成报告
    print("\n\n" + "=" * 70)
    print(" 生成状态事件预测力报告")
    print("=" * 70)

    report = []
    report.append("=" * 80)
    report.append(" 熊市 Layer 1 状态事件预测力分析报告")
    report.append("=" * 80)
    report.append("")
    report.append(f"熊市段: {[s[0] for s in BEAR_SEGS]}")
    report.append(f"事件类型: SingleEventEngine 状态事件 (Layer 1)")
    report.append(f"持仓周期: T+{HOLD_DAYS}")
    report.append("")

    if not all_results:
        report.append("无状态事件分析结果")
    else:
        results_df = pl.DataFrame(all_results)

        # 跨段汇总: 按事件名聚合 T+5 超额
        report.append("【跨熊段状态事件 T+5 平均超额收益 排序 (TOP 30)】")
        report.append("-" * 80)
        report.append(f"{'事件':<30} {'T+5超额%':>10} {'T+5收益%':>10} {'样本':>10}")
        report.append("-" * 80)

        agg = (
            results_df.filter(pl.col("t+5_excess").is_not_null())
            .group_by("event")
            .agg([
                pl.col("t+5_excess").mean().alias("avg_excess"),
                pl.col("t+5_ret").mean().alias("avg_ret"),
                pl.col("n_events").sum().alias("total_n"),
            ])
            .sort("avg_excess", descending=True)
        )

        for row in agg.head(30).iter_rows(named=True):
            report.append(
                f"{row['event'][:29]:<30} {row['avg_excess']:>10.3f} {row['avg_ret']:>10.3f} {row['total_n']:>10}"
            )

        # T+1 超额
        report.append("")
        report.append("【跨熊段状态事件 T+1 平均超额收益 排序 (TOP 20)】")
        report.append("-" * 80)
        report.append(f"{'事件':<30} {'T+1超额%':>10} {'T+1收益%':>10} {'样本':>10}")
        report.append("-" * 80)

        agg1 = (
            results_df.filter(pl.col("t+1_excess").is_not_null())
            .group_by("event")
            .agg([
                pl.col("t+1_excess").mean().alias("avg_excess"),
                pl.col("t+1_ret").mean().alias("avg_ret"),
                pl.col("n_events").sum().alias("total_n"),
            ])
            .sort("avg_excess", descending=True)
        )
        for row in agg1.head(20).iter_rows(named=True):
            report.append(
                f"{row['event'][:29]:<30} {row['avg_excess']:>10.3f} {row['avg_ret']:>10.3f} {row['total_n']:>10}"
            )

        # 各熊段 TOP 5
        report.append("")
        report.append("【各熊段 T+5 超额 TOP 5 状态事件】")
        report.append("-" * 80)
        for seg_id, _, _, _ in BEAR_SEGS:
            seg_data = results_df.filter((pl.col("seg") == seg_id) & pl.col("t+5_excess").is_not_null())
            if len(seg_data) == 0:
                continue
            report.append(f"  {seg_id}:")
            top5 = seg_data.sort("t+5_excess", descending=True).head(5)
            for row in top5.iter_rows(named=True):
                report.append(
                    f"    {row['event'][:29]:<30} excess={row['t+5_excess']:.3f}% ret={row['t+5_ret']:.3f}% n={row['n_events']}"
                )

        # 结论
        report.append("")
        report.append("=" * 80)
        report.append("【结论】")
        report.append("=" * 80)
        pos_events = agg.filter(pl.col("avg_excess") > 0)
        if len(pos_events) > 0:
            report.append(f"T+5 正超额状态事件 ({len(pos_events)} 个):")
            for row in pos_events.head(15).iter_rows(named=True):
                report.append(f"  {row['event']}: 超额={row['avg_excess']:.3f}% 收益={row['avg_ret']:.3f}% 样本={row['total_n']}")
        else:
            report.append("无T+5正超额状态事件")

    report_text = "\n".join(report)
    print("\n" + report_text)

    report_path = BEAR_DIR / "bear_state_event_power_report.txt"
    with open(str(report_path), "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
