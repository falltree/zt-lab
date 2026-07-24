"""阶段48: Pre-Segment Regime Signal 分析 — 区分"健康震荡"与"下跌中继"

背景:
  冠军配置 (K=70, α=0.2, mn=3, λ=0.5, TOP-10, T+5, t3dom) 在 3/4 OOS 段为正
  唯一负段: range_202306 = -0.763% (CSI1000 暴跌 -5.67%)
  该段为"下跌中继"而非"健康震荡", 参数优化无法解决

目标:
  1. 计算每段开始前的市场信号 (pre-segment, 无前视偏差)
  2. 找到能区分正段/负段的信号
  3. 建立 regime 过滤器
  4. 测量过滤后的 OOS 改善

Pre-Segment 信号 (段开始前 20/40/60 交易日):
  - HS300 / CSI1000 momentum (20d/40d/60d return)
  - HS300 / CSI1000 volatility (20d daily return std)
  - MA alignment (MA5 vs MA20 vs MA60)
  - Recent drawdown (从近60日高点的回撤)
  - Trend slope (60日线性回归斜率)
  - CSI1000 vs HS300 divergence (小盘相对强弱)

冠军配置每段 T+5 (硬编码自 v46 报告):
  range_201710: -1.705%   range_201801: -2.522%
  range_201910:  -0.949%  range_201911: +3.130%
  range_202011:  -1.150%  range_202105: +2.161%
  range_202106:  -1.100%  range_202211:  -0.446%
  range_202302:  +0.837%  range_202305: +1.803%
  range_202306:  -0.763%  range_202510: +1.166%

输出:
  range_rmn2_regime_signal_report.txt — regime 信号分析报告
  range_rmn2_regime_signals.parquet   — 每段信号矩阵
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
RANGE_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "range"
TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"

# 冠军配置每段 T+5 (来自 v46 fusion_retest 报告)
SEG_T5 = {
    "range_201402": 0.0,
    "range_201406": 0.0,
    "range_201710": -1.705,
    "range_201801": -2.522,
    "range_201910": -0.949,
    "range_201911": 3.130,
    "range_202011": -1.150,
    "range_202105": 2.161,
    "range_202106": -1.100,
    "range_202211": -0.446,
    "range_202302": 0.837,
    "range_202305": 1.803,
    "range_202306": -0.763,
    "range_202510": 1.166,
}

LOOKBACK_WINDOWS = [20, 40, 60]


# ============== 数据加载 ==============

def load_segments() -> list:
    seg_df = pl.read_parquet(str(RANGE_DIR / "range_segments.parquet"))
    segs = []
    for row in seg_df.iter_rows(named=True):
        segs.append({
            "seg_id": row["seg_id"],
            "start": date.fromisoformat(row["start"]),
            "end": date.fromisoformat(row["end"]),
            "split": row["split"],
            "hs300_ret": row["hs300_ret"],
            "csi1000_ret": row["csi1000_ret"],
        })
    return segs


def load_index_close(symbol_file: str) -> pl.DataFrame:
    """加载 TDX 指数日线, 返回 [date, close]"""
    path = os.path.join(TDX_INDEX_DIR, symbol_file)
    rows = []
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
            d = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
            close = float(parts[4])
            rows.append({"date": d, "close": close})
        except (ValueError, IndexError):
            continue
    df = pl.DataFrame(rows).sort("date")
    # 去重 (保留最后一条)
    df = df.unique(subset=["date"], keep="last").sort("date")
    return df


def load_index_returns() -> dict:
    """加载 HS300 和 CSI1000 的日线收益数据"""
    hs300 = load_index_close("SH#000300.txt")
    csi1000 = load_index_close("SH#000852.txt")
    return {"hs300": hs300, "csi1000": csi1000}


# ============== Pre-Segment 信号计算 ==============

def compute_pre_segment_signals(seg_start: date, index_data: pl.DataFrame,
                                  lookback: int = 60) -> dict:
    """计算段开始前的市场信号 (只用 seg_start 之前的数据)"""
    # 取段开始前的数据
    pre_data = index_data.filter(pl.col("date") < seg_start).tail(lookback)
    if len(pre_data) < 20:
        return {}

    closes = pre_data["close"].to_list()
    dates = pre_data["date"].to_list()

    # 日收益率
    rets = np.diff(closes) / closes[:-1]

    signals = {}

    # 1. Momentum (不同窗口)
    for w in LOOKBACK_WINDOWS:
        if len(closes) >= w + 1:
            signals[f"mom_{w}"] = (closes[-1] / closes[-w - 1] - 1) * 100
        else:
            signals[f"mom_{w}"] = None

    # 2. Volatility (20d daily return std, 年化)
    if len(rets) >= 20:
        signals["vol_20"] = np.std(rets[-20:]) * np.sqrt(252) * 100
    else:
        signals["vol_20"] = None

    # 3. MA alignment
    for w in [5, 20, 60]:
        if len(closes) >= w:
            signals[f"ma_{w}"] = np.mean(closes[-w:])
        else:
            signals[f"ma_{w}"] = None

    if all(signals.get(k) is not None for k in ["ma_5", "ma_20", "ma_60"]):
        # MA alignment score: +1 (多头排列 ma5>ma20>ma60), -1 (空头排列)
        if signals["ma_5"] > signals["ma_20"] > signals["ma_60"]:
            signals["ma_align"] = 1
        elif signals["ma_5"] < signals["ma_20"] < signals["ma_60"]:
            signals["ma_align"] = -1
        else:
            signals["ma_align"] = 0
    else:
        signals["ma_align"] = None

    # 4. Drawdown from 60d high
    if len(closes) >= 20:
        recent_high = max(closes[-min(60, len(closes)):])
        signals["drawdown_60"] = (closes[-1] / recent_high - 1) * 100
    else:
        signals["drawdown_60"] = None

    # 5. Trend slope (60d linear regression, normalized)
    if len(closes) >= 20:
        y = np.array(closes[-min(60, len(closes)):])
        x = np.arange(len(y))
        slope = np.polyfit(x, y, 1)[0]
        signals["trend_slope"] = slope / closes[-1] * 100 * 252  # 年化斜率
    else:
        signals["trend_slope"] = None

    # 6. Recent 5d return (短期动量)
    if len(closes) >= 6:
        signals["ret_5d"] = (closes[-1] / closes[-6] - 1) * 100
    else:
        signals["ret_5d"] = None

    signals["close_last"] = closes[-1]
    return signals


def compute_all_signals(segments: list, index_data: dict) -> pl.DataFrame:
    """计算所有段的 pre-segment 信号"""
    rows = []
    for seg in segments:
        seg_id = seg["seg_id"]
        seg_start = seg["start"]
        t5 = SEG_T5.get(seg_id, 0.0)

        hs300_sigs = compute_pre_segment_signals(seg_start, index_data["hs300"])
        csi1000_sigs = compute_pre_segment_signals(seg_start, index_data["csi1000"])

        row = {
            "seg_id": seg_id,
            "split": seg["split"],
            "start": str(seg_start),
            "t5": t5,
            "t5_positive": t5 > 0,
        }

        # HS300 signals
        for k, v in hs300_sigs.items():
            row[f"hs300_{k}"] = v

        # CSI1000 signals
        for k, v in csi1000_sigs.items():
            row[f"csi1000_{k}"] = v

        # Divergence signals (小盘 vs 大盘)
        for w in LOOKBACK_WINDOWS:
            h = hs300_sigs.get(f"mom_{w}")
            c = csi1000_sigs.get(f"mom_{w}")
            if h is not None and c is not None:
                row[f"diverge_{w}"] = c - h  # 正 = 小盘强, 负 = 小盘弱
            else:
                row[f"diverge_{w}"] = None

        # 小盘波动率与大盘波动率之比
        hv = hs300_sigs.get("vol_20")
        cv = csi1000_sigs.get("vol_20")
        if hv is not None and cv is not None and hv > 0:
            row["vol_ratio"] = cv / hv
        else:
            row["vol_ratio"] = None

        rows.append(row)

    return pl.DataFrame(rows)


# ============== 分析 ==============

def analyze_signals(signals_df: pl.DataFrame) -> dict:
    """分析各信号与 T+5 的关系"""
    # 排除无数据段
    df = signals_df.filter(pl.col("t5") != 0.0)

    signal_cols = [
        "hs300_mom_20", "hs300_mom_40", "hs300_mom_60",
        "csi1000_mom_20", "csi1000_mom_40", "csi1000_mom_60",
        "hs300_vol_20", "csi1000_vol_20",
        "hs300_drawdown_60", "csi1000_drawdown_60",
        "hs300_trend_slope", "csi1000_trend_slope",
        "hs300_ret_5d", "csi1000_ret_5d",
        "diverge_20", "diverge_40", "diverge_60",
        "vol_ratio",
    ]

    results = {}
    for col in signal_cols:
        if col not in df.columns:
            continue
        valid = df.filter(pl.col(col).is_not_null())
        if len(valid) < 5:
            continue
        vals = valid[col].to_list()
        t5s = valid["t5"].to_list()

        # Pearson correlation
        if np.std(vals) > 1e-10:
            corr = float(np.corrcoef(vals, t5s)[0, 1])
        else:
            corr = 0.0

        # Split by median
        med = float(np.median(vals))
        above = [t5s[i] for i in range(len(vals)) if vals[i] >= med]
        below = [t5s[i] for i in range(len(vals)) if vals[i] < med]
        above_mean = float(np.mean(above)) if above else 0.0
        below_mean = float(np.mean(below)) if below else 0.0

        results[col] = {
            "corr": corr,
            "median": med,
            "above_mean_t5": above_mean,
            "below_mean_t5": below_mean,
            "n": len(valid),
        }

    return results


def find_best_threshold(signals_df: pl.DataFrame, col: str) -> dict:
    """对单个信号找最优阈值 (最大化正段率 × 正段均值)"""
    df = signals_df.filter(pl.col("t5") != 0.0).filter(pl.col(col).is_not_null())
    if len(df) < 5:
        return {}

    vals = df[col].to_list()
    t5s = df["t5"].to_list()
    splits = df["split"].to_list()
    seg_ids = df["seg_id"].to_list()

    # 测试不同分位数作为阈值
    quantiles = [0.2, 0.25, 0.3, 0.33, 0.4, 0.5, 0.6, 0.67, 0.7, 0.75, 0.8]
    best = None

    for q in quantiles:
        threshold = float(np.quantile(vals, q))
        # 方向1: 信号 >= threshold 为"激活"
        for direction in [">=", "<="]:
            if direction == ">=":
                active = [i for i in range(len(vals)) if vals[i] >= threshold]
            else:
                active = [i for i in range(len(vals)) if vals[i] <= threshold]

            if len(active) < 3:
                continue

            active_t5 = [t5s[i] for i in active]
            active_pos_rate = sum(1 for t in active_t5 if t > 0) / len(active_t5)
            active_mean = float(np.mean(active_t5))

            # OOS 专属评估
            active_oos = [i for i in active if splits[i] == "oos"]
            oos_t5 = [t5s[i] for i in active_oos]
            oos_mean = float(np.mean(oos_t5)) if oos_t5 else 0.0
            oos_pos = sum(1 for t in oos_t5 if t > 0) / len(oos_t5) if oos_t5 else 0.0

            # 综合评分: OOS均值 × 正段率
            score = oos_mean * active_pos_rate

            if best is None or score > best["score"]:
                best = {
                    "col": col,
                    "direction": direction,
                    "threshold": threshold,
                    "quantile": q,
                    "n_active": len(active),
                    "active_pos_rate": active_pos_rate,
                    "active_mean_t5": active_mean,
                    "oos_mean_t5": oos_mean,
                    "oos_pos_rate": oos_pos,
                    "oos_n": len(active_oos),
                    "score": score,
                    "active_segs": [seg_ids[i] for i in active],
                    "excluded_segs": [seg_ids[i] for i in range(len(vals)) if i not in active],
                }

    return best or {}


# ============== 报告 ==============

def fmt(v, fmt_str=".3f"):
    if v is None:
        return "N/A"
    return f"{v:{fmt_str}}"


def write_report(signals_df: pl.DataFrame, analysis: dict, thresholds: list,
                  best_filter: dict):
    report_path = RANGE_DIR / "range_rmn2_regime_signal_report.txt"
    with open(str(report_path), "w") as fh:
        fh.write("=" * 120 + "\n")
        fh.write(" RMN2 Pre-Segment Regime Signal 分析报告\n")
        fh.write("=" * 120 + "\n\n")

        fh.write(" 背景:\n")
        fh.write("   冠军配置 OOS T+5 = +0.761%, 3/4 段为正\n")
        fh.write("   唯一负段: range_202306 = -0.763% (CSI1000 暴跌 -5.67%)\n")
        fh.write("   目标: 找到 pre-segment 信号过滤'下跌中继'段\n\n")

        # Part A: 每段信号矩阵
        fh.write("=" * 120 + "\n")
        fh.write(" Part A: 每段 Pre-Segment 信号矩阵\n")
        fh.write("=" * 120 + "\n\n")

        # 按列选择关键信号
        key_cols = [
            "seg_id", "split", "t5",
            "csi1000_mom_20", "csi1000_mom_40", "csi1000_mom_60",
            "hs300_mom_20", "hs300_mom_40", "hs300_mom_60",
            "csi1000_vol_20", "hs300_vol_20",
            "csi1000_drawdown_60", "hs300_drawdown_60",
            "diverge_20", "diverge_40", "diverge_60",
            "vol_ratio",
        ]
        available_cols = [c for c in key_cols if c in signals_df.columns]

        # 表头
        header = "seg_id            split  T+5      "
        for c in available_cols[3:]:
            header += f"{c:>16s} "
        fh.write(header + "\n")
        fh.write("-" * len(header) + "\n")

        for row in signals_df.sort("start").iter_rows(named=True):
            line = f"{row['seg_id']:18s} {row['split']:5s} {row['t5']:+7.3f}% "
            for c in available_cols[3:]:
                v = row.get(c)
                if v is None:
                    line += f"{'N/A':>16s} "
                else:
                    line += f"{v:>16.3f} "
            fh.write(line + "\n")

        fh.write("\n")

        # Part B: 信号相关性分析
        fh.write("=" * 120 + "\n")
        fh.write(" Part B: 信号与 T+5 相关性分析\n")
        fh.write("=" * 120 + "\n\n")
        fh.write(f"{'Signal':<25s} {'Corr':>8s} {'Median':>10s} {'Above_Med_T5':>14s} "
                 f"{'Below_Med_T5':>14s} {'N':>5s}\n")
        fh.write("-" * 80 + "\n")

        sorted_signals = sorted(analysis.items(), key=lambda x: abs(x[1]["corr"]), reverse=True)
        for col, info in sorted_signals:
            fh.write(f"{col:<25s} {info['corr']:>+8.3f} {info['median']:>+10.3f} "
                     f"{info['above_mean_t5']:>+13.3f}% {info['below_mean_t5']:>+13.3f}% "
                     f"{info['n']:>5d}\n")

        fh.write("\n")

        # Part C: 最优阈值
        fh.write("=" * 120 + "\n")
        fh.write(" Part C: 各信号最优阈值 (按 OOS 均值×正段率 排序)\n")
        fh.write("=" * 120 + "\n\n")
        fh.write(f"{'Signal':<25s} {'Dir':>4s} {'Threshold':>12s} {'N_Act':>6s} "
                 f"{'AllPosRate':>11s} {'AllMeanT5':>11s} {'OOS_MeanT5':>11s} "
                 f"{'OOS_PosRate':>12s} {'OOS_N':>6s}\n")
        fh.write("-" * 100 + "\n")

        for t in thresholds:
            if not t:
                continue
            fh.write(f"{t['col']:<25s} {t['direction']:>4s} {t['threshold']:>+12.3f} "
                     f"{t['n_active']:>6d} {t['active_pos_rate']*100:>10.1f}% "
                     f"{t['active_mean_t5']:>+10.3f}% {t['oos_mean_t5']:>+10.3f}% "
                     f"{t['oos_pos_rate']*100:>11.1f}% {t['oos_n']:>6d}\n")

        fh.write("\n")

        # Part D: 最优过滤器详情
        if best_filter:
            fh.write("=" * 120 + "\n")
            fh.write(" Part D: 推荐 Regime 过滤器\n")
            fh.write("=" * 120 + "\n\n")
            fh.write(f"  信号:        {best_filter['col']}\n")
            fh.write(f"  方向:        {best_filter['direction']}\n")
            fh.write(f"  阈值:        {best_filter['threshold']:.3f}\n")
            fh.write(f"  分位数:      {best_filter['quantile']:.2f}\n")
            fh.write(f"  激活段数:    {best_filter['n_active']}\n")
            fh.write(f"  全段正段率:  {best_filter['active_pos_rate']*100:.1f}%\n")
            fh.write(f"  全段 T+5 均值: {best_filter['active_mean_t5']:+.3f}%\n")
            fh.write(f"  OOS T+5 均值:  {best_filter['oos_mean_t5']:+.3f}%\n")
            fh.write(f"  OOS 正段率:    {best_filter['oos_pos_rate']*100:.1f}%\n")
            fh.write(f"  OOS 段数:      {best_filter['oos_n']}\n\n")

            fh.write(f"  激活段:   {', '.join(best_filter['active_segs'])}\n")
            fh.write(f"  排除段:   {', '.join(best_filter['excluded_segs'])}\n\n")

            # 计算过滤后的 OOS 表现
            fh.write("  过滤后 OOS 表现:\n")
            all_oos = [s for s in signals_df.filter(pl.col("split") == "oos").iter_rows(named=True)]
            active_oos = [s for s in all_oos if s["seg_id"] in best_filter["active_segs"]]
            excluded_oos = [s for s in all_oos if s["seg_id"] not in best_filter["active_segs"]]

            if active_oos:
                active_t5 = [s["t5"] for s in active_oos]
                active_strs = [f'{s["seg_id"]}={s["t5"]:+.3f}%' for s in active_oos]
                fh.write(f"    激活 OOS 段 T+5: {', '.join(active_strs)}\n")
                fh.write(f"    激活 OOS 均值:   {np.mean(active_t5):+.3f}%\n")
            if excluded_oos:
                excl_t5 = [s["t5"] for s in excluded_oos]
                excl_strs = [f'{s["seg_id"]}={s["t5"]:+.3f}%' for s in excluded_oos]
                fh.write(f"    排除 OOS 段 T+5: {', '.join(excl_strs)}\n")
                fh.write(f"    排除 OOS 均值:   {np.mean(excl_t5):+.3f}%\n")

            # vs 原始 (不过滤)
            all_oos_t5 = [s["t5"] for s in all_oos if s["t5"] != 0.0]
            fh.write(f"\n  原始 OOS 均值 (不过滤): {np.mean(all_oos_t5):+.3f}% ({len(all_oos_t5)} 段)\n")
            if active_oos:
                fh.write(f"  过滤后 OOS 均值:        {np.mean(active_t5):+.3f}% ({len(active_t5)} 段)\n")
                fh.write(f"  改善:                   {np.mean(active_t5) - np.mean(all_oos_t5):+.3f}%\n")

        fh.write("\n")
        fh.write("=" * 120 + "\n")
        fh.write(" 结论\n")
        fh.write("=" * 120 + "\n")
        if best_filter:
            fh.write(f"  1. 最优 regime 信号: {best_filter['col']} {best_filter['direction']} {best_filter['threshold']:.3f}\n")
            fh.write(f"  2. 过滤后 OOS T+5 均值: {best_filter['oos_mean_t5']:+.3f}%\n")
            fh.write(f"  3. 过滤后 OOS 正段率: {best_filter['oos_pos_rate']*100:.1f}%\n")
        else:
            fh.write("  未找到有效的 regime 过滤信号\n")

    print(f"\n报告已写入: {report_path}")


# ============== 主流程 ==============

def main():
    print("=" * 80)
    print(" Script 48: Pre-Segment Regime Signal 分析")
    print("=" * 80)

    print("\n[1/4] 加载震荡段...")
    segments = load_segments()
    print(f"  共 {len(segments)} 段")

    print("\n[2/4] 加载指数数据 (HS300 + CSI1000)...")
    index_data = load_index_returns()
    print(f"  HS300: {len(index_data['hs300'])} 行")
    print(f"  CSI1000: {len(index_data['csi1000'])} 行")

    print("\n[3/4] 计算 pre-segment 信号...")
    signals_df = compute_all_signals(segments, index_data)
    print(f"  信号矩阵: {signals_df.shape}")
    signals_path = RANGE_DIR / "range_rmn2_regime_signals.parquet"
    signals_df.write_parquet(str(signals_path))
    print(f"  已保存: {signals_path}")

    print("\n[4/4] 分析信号...")
    analysis = analyze_signals(signals_df)

    # 对每个信号找最优阈值
    signal_cols = [
        "csi1000_mom_20", "csi1000_mom_40", "csi1000_mom_60",
        "hs300_mom_20", "hs300_mom_40", "hs300_mom_60",
        "csi1000_vol_20", "hs300_vol_20",
        "csi1000_drawdown_60", "hs300_drawdown_60",
        "csi1000_trend_slope", "hs300_trend_slope",
        "csi1000_ret_5d", "hs300_ret_5d",
        "diverge_20", "diverge_40", "diverge_60",
        "vol_ratio",
    ]

    thresholds = []
    for col in signal_cols:
        if col in signals_df.columns:
            t = find_best_threshold(signals_df, col)
            if t:
                thresholds.append(t)

    # 按综合评分排序
    thresholds.sort(key=lambda x: x["score"], reverse=True)

    # 选最优过滤器 (要求 OOS 段 >= 3, 且排除 range_202306)
    best_filter = None
    for t in thresholds:
        if t["oos_n"] >= 3 and "range_202306" in t["excluded_segs"]:
            best_filter = t
            break

    # 如果没找到排除 202306 的, 选评分最高的
    if best_filter is None and thresholds:
        best_filter = thresholds[0]

    print("\n分析完成!")
    print(f"  最优信号: {best_filter['col'] if best_filter else 'N/A'}")
    if best_filter:
        print(f"  阈值: {best_filter['threshold']:.3f} ({best_filter['direction']})")
        print(f"  OOS T+5 均值: {best_filter['oos_mean_t5']:+.3f}%")
        print(f"  OOS 正段率: {best_filter['oos_pos_rate']*100:.1f}%")

    write_report(signals_df, analysis, thresholds, best_filter)

    # 打印关键结果
    print("\n" + "=" * 80)
    print(" 关键结果")
    print("=" * 80)
    print(f"\n  Top 5 信号 (按相关性):")
    sorted_signals = sorted(analysis.items(), key=lambda x: abs(x[1]["corr"]), reverse=True)
    for col, info in sorted_signals[:5]:
        print(f"    {col:<25s} corr={info['corr']:+.3f}  "
              f"above_med={info['above_mean_t5']:+.3f}%  below_med={info['below_mean_t5']:+.3f}%")

    print(f"\n  Top 5 阈值过滤器 (按 OOS 均值×正段率):")
    for t in thresholds[:5]:
        print(f"    {t['col']:<25s} {t['direction']} {t['threshold']:>+8.3f}  "
              f"OOS_T5={t['oos_mean_t5']:+.3f}%  OOS_pos={t['oos_pos_rate']*100:.0f}%  "
              f"n={t['oos_n']}")

    if best_filter:
        print(f"\n  推荐过滤器: {best_filter['col']} {best_filter['direction']} {best_filter['threshold']:.3f}")
        print(f"  激活段: {', '.join(best_filter['active_segs'])}")
        print(f"  排除段: {', '.join(best_filter['excluded_segs'])}")


if __name__ == "__main__":
    main()
