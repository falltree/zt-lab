"""共享市场 Regime 检测器 — 基于 ZZ1000 (中证1000, 反映全市场中小盘)

为什么用 ZZ1000 而非 HS300:
  P9/Range V1.1 从全 universe 选股, 其中中小盘占多数.
  HS300 (大盘股) 无法反映中小盘的下跌, 如 2026-05-30:
    HS300 vol=15.46%, vs_ma20=+0.16% (看似震荡)
    ZZ1000 vol=25.31%, vs_ma20=-3.06% (实际暴跌)

分类 (range 为默认, 只有明确趋势/恐慌才排除):
  - range      (震荡): 无明确趋势, 占约78%. A股大多数时间属此状态.
                       包括高波动震荡 (vol 20-30% 但无趋势).
  - up_trend   (上升): 5日涨>4% + close>MA20 4% + MA20斜率>1%, 占约5%
  - down_trend (下跌): 5日跌>3% 或 均线空头(close<MA20 4% 且 close<MA60 2%), 占约17%
  - panic      (恐慌): vol>=30% 且 5日跌>5%, 极端恐慌, 占约2%

使用:
  from sandbox.experiments.regime_detector import RegimeDetector
  regime = RegimeDetector.classify(target_date)
  RegimeDetector.is_safe_for_reversal(target_date)       # P9: 始终True
  RegimeDetector.is_safe_for_range_strategy(target_date) # Range V1.1: range only
"""
import os
import numpy as np
import polars as pl
from datetime import date
from functools import lru_cache

TDX_INDEX_DIR = "/home/falltree/tdxraw/index_daily"
ZZ1000_PATH = os.path.join(TDX_INDEX_DIR, "SH#000852.txt")
HS300_PATH = os.path.join(TDX_INDEX_DIR, "SH#000300.txt")

# Regime 阈值 (基于 ZZ1000 2024-2026 历史数据校准)
# 设计理念: range (震荡) 是默认分类, 只有"明确趋势"或"极端恐慌"才排除.
# A 股 ZZ1000 波动率均值 24.7%, 中位数 22.5%, 不应用低波动作为 range 的硬门槛.
VOL_PANIC_MIN = 30.0         # 恐慌: ZZ1000 波动率 >= 30% (极端高波动, 仅2%天数)
PANIC_RET_THRESHOLD = -0.05  # 恐慌: 5日收益 < -5%
SHORT_TERM_DECLINE = -0.03   # 下跌: 5日收益 < -3% (明确短期下跌)
DOWN_MA20_THRESHOLD = -0.04  # 下跌: close_vs_ma20 < -4%
DOWN_MA60_THRESHOLD = -0.02  # 下跌: close_vs_ma60 < -2% (均线空头确认)
UP_RET_THRESHOLD = 0.04      # 上升: 5日收益 > 4%
UP_MA20_THRESHOLD = 0.04     # 上升: close_vs_ma20 > 4%
MA20_SLOPE_THRESHOLD = 0.01  # 上升: MA20 20日斜率 > 1% (确认上升趋势)


@lru_cache(maxsize=1)
def _load_zz1000() -> pl.DataFrame:
    """加载 ZZ1000 日线数据 (缓存)"""
    rows = []
    with open(ZZ1000_PATH, "r", encoding="gbk", errors="ignore") as f:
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
    df = df.unique(subset=["date"], keep="last").sort("date")
    return df


@lru_cache(maxsize=8192)
def _compute_regime_features(target_date: date) -> dict:
    """计算 target_date 的 regime 特征 (基于 target_date 及之前的数据)

    Returns:
        {vol_20, close, ma20, ma60, ma20_slope, close_vs_ma20, close_vs_ma60,
         ret_5d, ret_10d, n_days}
    """
    zz = _load_zz1000()
    pre_data = zz.filter(pl.col("date") <= target_date).tail(80)
    n = len(pre_data)
    if n < 25:
        return {"vol_20": 0.0, "close": 0.0, "ma20": 0.0, "ma60": 0.0,
                "ma20_slope": 0.0, "close_vs_ma20": 0.0, "close_vs_ma60": 0.0,
                "ret_5d": 0.0, "ret_10d": 0.0, "n_days": n}

    closes = pre_data["close"].to_list()
    close = closes[-1]

    # 20日年化波动率
    if n >= 21:
        rets = np.diff(closes[-21:]) / closes[-21:-1]
        vol_20 = float(np.std(rets) * np.sqrt(252) * 100)
    else:
        vol_20 = 0.0

    # MA20, MA60
    ma20 = float(np.mean(closes[-20:])) if n >= 20 else close
    ma60 = float(np.mean(closes[-60:])) if n >= 60 else ma20

    # MA20 斜率 (20日前的 MA20 vs 当前 MA20)
    if n >= 40:
        ma20_20d_ago = float(np.mean(closes[-40:-20]))
        ma20_slope = (ma20 - ma20_20d_ago) / ma20_20d_ago if ma20_20d_ago > 0 else 0.0
    else:
        ma20_slope = 0.0

    # close 相对 MA 位置
    close_vs_ma20 = (close - ma20) / ma20 if ma20 > 0 else 0.0
    close_vs_ma60 = (close - ma60) / ma60 if ma60 > 0 else 0.0

    # 短期收益 (5日, 10日)
    ret_5d = (close - closes[-6]) / closes[-6] if n >= 6 and closes[-6] > 0 else 0.0
    ret_10d = (close - closes[-11]) / closes[-11] if n >= 11 and closes[-11] > 0 else 0.0

    return {
        "vol_20": vol_20,
        "close": close,
        "ma20": ma20,
        "ma60": ma60,
        "ma20_slope": ma20_slope,
        "close_vs_ma20": close_vs_ma20,
        "close_vs_ma60": close_vs_ma60,
        "ret_5d": ret_5d,
        "ret_10d": ret_10d,
        "n_days": n,
    }


class RegimeDetector:
    """市场 Regime 检测器 (基于 ZZ1000)"""

    @staticmethod
    def get_features(target_date: date) -> dict:
        """获取 regime 特征 (调试用)"""
        return _compute_regime_features(target_date)

    @staticmethod
    def classify(target_date: date) -> str:
        """分类市场 regime

        Returns:
            "range" / "up_trend" / "down_trend" / "panic"

        分类逻辑 (优先级从高到低, range 为默认分类):
          1. panic:      vol_20 >= 30% 且 ret_5d < -5% (极端恐慌, 仅2%天数)
          2. down_trend: ret_5d < -3% 或 (close_vs_ma20 < -4% 且 close_vs_ma60 < -2%)
          3. up_trend:   ret_5d > 4% 且 close_vs_ma20 > 4% 且 ma20_slope > 1%
          4. range:      其他所有情况 (无明确趋势 = 震荡, 占约78%)

        设计理念:
          A 股 ZZ1000 波动率均值 24.7%, 不应用低波动作为 range 门槛.
          range 的本质是"无明确趋势", 高波动 + 无趋势 = 高波动震荡, 仍属 range.
          只有明确上涨/下跌趋势 或 极端恐慌 才排除出 range.
        """
        feat = _compute_regime_features(target_date)
        vol_20 = feat["vol_20"]
        close_vs_ma20 = feat["close_vs_ma20"]
        close_vs_ma60 = feat["close_vs_ma60"]
        ma20_slope = feat["ma20_slope"]
        ret_5d = feat["ret_5d"]

        # 1. 恐慌: 极端高波动 + 大跌
        if vol_20 >= VOL_PANIC_MIN and ret_5d < PANIC_RET_THRESHOLD:
            return "panic"

        # 2. 下跌: 短期明确下跌 或 均线空头排列
        if ret_5d < SHORT_TERM_DECLINE:
            return "down_trend"
        if close_vs_ma20 < DOWN_MA20_THRESHOLD and close_vs_ma60 < DOWN_MA60_THRESHOLD:
            return "down_trend"

        # 3. 上升: 强势上涨 + 多头排列 + 正斜率
        if (ret_5d > UP_RET_THRESHOLD and close_vs_ma20 > UP_MA20_THRESHOLD
                and ma20_slope > MA20_SLOPE_THRESHOLD):
            return "up_trend"

        # 4. 震荡: 默认分类 (无明确趋势, 包括高波动震荡)
        return "range"

    @staticmethod
    def classify_batch(target_dates: list) -> dict:
        """批量分类

        Returns:
            {date: regime_str}
        """
        return {d: RegimeDetector.classify(d) for d in target_dates}

    @staticmethod
    def is_safe_for_range_strategy(target_date: date) -> bool:
        """Range V1.1 震荡物种是否安全预测 (仅 range)

        震荡物种的 IC 用低波动震荡段数据训练, 仅在严格 range 市场有效.
        high_vol / down_trend / panic / up_trend 均不预测.
        """
        return RegimeDetector.classify(target_date) == "range"

    @staticmethod
    def is_safe_for_reversal(target_date: date) -> bool:
        """P9 跨周期反转物种是否安全预测

        数据分析证明: P9 反转信号在 panic/down_trend 市场表现更好
        (oversold 股票在急跌后反弹). 因此 P9 不做 regime 过滤,
        所有市场环境均可预测.

        此函数保留用于未来扩展, 当前始终返回 True.
        """
        return True

    @staticmethod
    def regime_label_cn(regime: str) -> str:
        """中文标签"""
        return {
            "range": "震荡",
            "up_trend": "上升",
            "down_trend": "下跌",
            "panic": "恐慌",
        }.get(regime, regime)


if __name__ == "__main__":
    # 测试: 检查 P9 各失败月份的 regime
    test_dates = [
        date(2025, 10, 15), date(2025, 11, 15), date(2025, 12, 15),
        date(2026, 1, 15), date(2026, 2, 15), date(2026, 3, 15),
        date(2026, 4, 15), date(2026, 5, 15), date(2026, 5, 30),
        date(2026, 6, 15), date(2026, 6, 30),
        date(2026, 7, 1), date(2026, 7, 3), date(2026, 7, 7),
    ]
    p9_wr = {
        "2025-10": 57.1, "2025-11": 46.8, "2025-12": 50.1,
        "2026-01": 48.2, "2026-02": 46.8, "2026-03": 35.7,
        "2026-04": 53.1, "2026-05": 25.0, "2026-06": 40.0,
    }
    print("=== Regime 检测测试 (ZZ1000) ===")
    print(f"{'日期':<12} {'regime':<12} {'标签':<6} {'vol_20':>8} {'ret_5d':>8} {'vs_ma20':>9} {'P9胜率':>8}")
    print("-" * 72)
    for d in test_dates:
        feat = RegimeDetector.get_features(d)
        regime = RegimeDetector.classify(d)
        label = RegimeDetector.regime_label_cn(regime)
        ym = str(d)[:7]
        wr = p9_wr.get(ym, "")
        wr_str = f"{wr}%" if wr != "" else ""
        print(f"{str(d):<12} {regime:<12} {label:<6} {feat['vol_20']:>7.2f}% "
              f"{feat['ret_5d']:>7.2%} {feat['close_vs_ma20']:>8.2%} {wr_str:>8}")
