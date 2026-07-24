"""
ACOS 2.1 事件驱动选股引擎 - 核心原型
====================================
逻辑：
  1. 从4层事件流中筛选正IC事件
  2. 事件触发 → 事件评分（IC加权）
  3. 事件combo → 组合评分（IC提升加权）
  4. 事件驱动alpha_score = Σ(事件IC × 事件intensity)
  5. Top20选股

与旧系统的根本区别：
  旧：因子绝对值排名 → alpha_score（确认信号，滞后）
  新：事件触发信号 → alpha_score（临界信号，提前）
"""
import polars as pl
import numpy as np
from pathlib import Path
from scipy import stats as sp_stats
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# 1. 事件IC计算引擎
# ============================================================
def compute_event_ic(event_df, labels_df, event_name_col="event_name",
                     date_col="date", code_col="code", label_col="excess_return_5d"):
    """
    计算每种事件的IC：
    - 将事件转为宽表（每行=股票×日期，每列=一种事件的intensity）
    - 对每种事件列，计算与label的Spearman IC
    - 返回每种事件的IC统计
    """
    # pivot: date×code → 每种event的intensity
    pivoted = event_df.pivot(
        index=[date_col, code_col],
        columns=event_name_col,
        values="intensity",
        aggregate_function="sum",  # 同一天同一股票同一事件类型取sum
    ).fill_null(0)

    # 合并label
    merged = pivoted.join(
        labels_df.select([date_col, "symbol", label_col]),
        left_on=[date_col, code_col],
        right_on=[date_col, "symbol"],
        how="inner"
    )

    # 计算每种事件的IC
    event_cols = [c for c in pivoted.columns if c not in [date_col, code_col]]
    results = []

    for ec in event_cols:
        # 按日计算IC
        dates = merged[date_col].unique().sort()
        daily_ics = []
        for date in dates:
            day = merged.filter(pl.col(date_col) == date).drop_nulls(subset=[label_col])
            if day.height < 100:
                continue
            sub = day.select([ec, label_col]).drop_nulls()
            if sub.height < 50 or sub[ec].std() < 1e-10:
                continue
            ic = sp_stats.spearmanr(sub[ec].to_numpy(), sub[label_col].to_numpy()).statistic
            if np.isfinite(ic):
                daily_ics.append(ic)

        if len(daily_ics) < 10:
            continue

        ics = np.array(daily_ics)
        results.append({
            "event_name": ec,
            "mean_ic": ics.mean(),
            "std_ic": ics.std(),
            "icir": ics.mean() / ics.std() if ics.std() > 0 else 0,
            "pos_rate": np.mean(ics > 0),
            "t_stat": ics.mean() / (ics.std() / np.sqrt(len(ics))) if ics.std() > 0 else 0,
            "n_days": len(daily_ics),
        })

    return pl.DataFrame(results).sort("mean_ic", descending=True)


def compute_combo_event_ic(critical_df, propagation_df, labels_df,
                           label_col="excess_return_5d"):
    """
    计算Critical+Propagation事件的IC
    """
    # 合并critical和propagation
    all_events = pl.concat([
        critical_df.select(["date", "code", "event_name", "intensity"]),
        propagation_df.select(["date", "code", "event_name", "intensity"]),
    ], how="diagonal_relaxed")

    return compute_event_ic(all_events, labels_df, label_col=label_col)


def compute_single_event_ic(single_df, labels_df, label_col="excess_return_5d"):
    """
    计算Single事件（State/Transition）的IC
    single_df的列: date, code, factor_id, state_id, transition_id, intensity
    需要将transition_id映射为有意义的事件名
    """
    # 只看有transition的行（状态变化事件）
    transitions = single_df.filter(pl.col("transition_id") > 0)

    # transition_id作为事件标识
    # 将transition_id转为字符串事件名
    trans = transitions.with_columns(
        pl.col("transition_id").cast(pl.Utf8).alias("event_name")
    )

    return compute_event_ic(trans, labels_df, event_name_col="event_name",
                           label_col=label_col)


# ============================================================
# 2. 事件驱动Alpha评分
# ============================================================
class EventDrivenAlpha:
    """事件驱动选股引擎"""

    def __init__(self, ic_lookback=60, min_ic=0.01, min_pos_rate=0.55):
        self.ic_lookback = ic_lookback
        self.min_ic = min_ic
        self.min_pos_rate = min_pos_rate
        self.event_ic_cache = {}  # event_name → {mean_ic, pos_rate, ...}

    def _load_events_for_date(self, date, event_types=("critical", "propagation")):
        """加载指定日期的事件数据"""
        frames = []
        for et in event_types:
            d = Path(f"storage/events/{et}")
            if not d.exists():
                continue
            # 按年/月分区
            year = date.year
            month = date.month
            f = d / f"year={year}/month={month:02d}/data.parquet"
            if f.exists():
                df = pl.read_parquet(str(f))
                day_df = df.filter(pl.col("date") == date)
                if day_df.height > 0:
                    frames.append(day_df.select(["date", "code", "event_name", "intensity"]))
        if frames:
            return pl.concat(frames, how="diagonal_relaxed")
        return None

    def _load_labels_for_ic(self, end_date, n_days=60):
        """加载IC计算所需的label数据"""
        # 加载最近n_days的label
        frames = []
        for year in range(end_date.year - 1, end_date.year + 1):
            label_dir = Path(f"storage/labels/daily/year={year}")
            if not label_dir.exists():
                continue
            for month_dir in sorted(label_dir.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    frames.append(pl.read_parquet(str(f)))
        if not frames:
            return None
        labels = pl.concat(frames, how="diagonal_relaxed")
        # 只保留最近n_days
        dates = sorted(labels["date"].unique().to_list())
        cutoff = dates[-n_days] if len(dates) >= n_days else dates[0]
        return labels.filter(pl.col("date") >= cutoff)

    def compute_rolling_event_ic(self, end_date):
        """计算滚动事件IC"""
        labels = self._load_labels_for_ic(end_date, self.ic_lookback)
        if labels is None:
            return {}

        # 加载对应时间段的事件
        dates = sorted(labels["date"].unique().to_list())

        crit_frames = []
        prop_frames = []
        for date in dates:
            for et, frame_list in [("critical", crit_frames), ("propagation", prop_frames)]:
                d = Path(f"storage/events/{et}")
                year, month = date.year, date.month
                f = d / f"year={year}/month={month:02d}/data.parquet"
                if f.exists():
                    df = pl.read_parquet(str(f))
                    day_df = df.filter(pl.col("date") == date)
                    if day_df.height > 0:
                        frame_list.append(day_df.select(["date", "code", "event_name", "intensity"]))

        all_event_frames = crit_frames + prop_frames
        if not all_event_frames:
            return {}

        all_events = pl.concat(all_event_frames, how="diagonal_relaxed")
        ic_df = compute_event_ic(all_events, labels)

        # 筛选正IC事件
        positive_events = ic_df.filter(
            (pl.col("mean_ic") > self.min_ic) & (pl.col("pos_rate") > self.min_pos_rate)
        )

        # 缓存
        self.event_ic_cache = {}
        for row in positive_events.iter_rows(named=True):
            self.event_ic_cache[row["event_name"]] = {
                "mean_ic": row["mean_ic"],
                "pos_rate": row["pos_rate"],
                "icir": row["icir"],
            }

        return self.event_ic_cache

    def score_stocks(self, date, cs_df=None):
        """
        事件驱动评分：基于当天触发的事件给股票打分
        alpha_score = Σ(事件IC × 事件intensity)
        """
        events = self._load_events_for_date(date)
        if events is None or events.height == 0:
            return None

        if not self.event_ic_cache:
            return None

        # 只保留正IC事件
        positive_event_names = list(self.event_ic_cache.keys())
        filtered = events.filter(pl.col("event_name").is_in(positive_event_names))

        if filtered.height == 0:
            return None

        # 计算每只股票的事件评分
        scored = filtered.with_columns(
            pl.when(pl.col("event_name").is_in(positive_event_names))
            .then(
                pl.col("intensity") * pl.col("event_name").map_elements(
                    lambda x: self.event_ic_cache.get(x, {}).get("mean_ic", 0),
                    return_dtype=pl.Float64
                )
            )
            .otherwise(0)
            .alias("event_score")
        )

        # 按股票聚合
        stock_scores = scored.group_by("code").agg(
            pl.col("event_score").sum().alias("event_alpha"),
            pl.col("event_name").n_unique().alias("n_events"),
            pl.col("intensity").max().alias("max_intensity"),
        )

        return stock_scores.sort("event_alpha", descending=True)

    def build_top20(self, date, cs_df=None, n=20):
        """
        构建Top20：事件驱动 + 因子辅助
        """
        event_scores = self.score_stocks(date, cs_df)
        if event_scores is None or event_scores.height < n:
            return None

        # 纯事件驱动Top20
        top20 = event_scores.head(n)
        return top20


# ============================================================
# 3. 验证：事件驱动 vs 随机
# ============================================================
def validate_event_driven(start_date="2025-01-01", end_date="2026-06-12",
                          n_top=20, ic_lookback=60):
    """Walk-forward验证事件驱动选股"""
    from datetime import date as date_type

    # 加载labels
    label_frames = []
    for year in range(2024, 2027):
        label_dir = Path(f"storage/labels/daily/year={year}")
        if label_dir.exists():
            for month_dir in sorted(label_dir.iterdir()):
                f = month_dir / "data.parquet"
                if f.exists():
                    label_frames.append(pl.read_parquet(str(f)))
    labels = pl.concat(label_frames, how="diagonal_relaxed")

    # 加载所有事件（一次性）
    print("加载事件数据...")
    crit_frames = []
    prop_frames = []
    for year in range(2024, 2027):
        for et, frame_list in [("critical", crit_frames), ("propagation", prop_frames)]:
            d = Path(f"storage/events/{et}/year={year}")
            if d.exists():
                for month_dir in sorted(d.iterdir()):
                    f = month_dir / "data.parquet"
                    if f.exists():
                        frame_list.append(pl.read_parquet(str(f)))

    crit_all = pl.concat(crit_frames, how="diagonal_relaxed") if crit_frames else None
    prop_all = pl.concat(prop_frames, how="diagonal_relaxed") if prop_frames else None

    # 合并所有事件
    all_event_frames = []
    if crit_all is not None:
        all_event_frames.append(crit_all.select(["date", "code", "event_name", "intensity"]))
    if prop_all is not None:
        all_event_frames.append(prop_all.select(["date", "code", "event_name", "intensity"]))
    all_events = pl.concat(all_event_frames, how="diagonal_relaxed") if all_event_frames else None

    if all_events is None:
        print("无事件数据！")
        return

    print(f"事件数据: {all_events.height} 条")
    print(f"事件类型: {all_events['event_name'].n_unique()} 种")

    # 获取所有日期
    start_dt = date_type.fromisoformat(start_date)
    end_dt = date_type.fromisoformat(end_date)
    all_dates = sorted([d for d in labels["date"].unique().to_list()
                        if start_dt <= d <= end_dt])

    print(f"测试日期: {len(all_dates)} 天")

    # Walk-forward: 每天用过去ic_lookback天计算事件IC
    rng = np.random.default_rng(42)
    alpha_rets = []
    random_rets = []
    event_ic_history = []

    for i, date in enumerate(all_dates):
        if i < ic_lookback:
            continue

        # 过去ic_lookback天的数据
        past_dates = all_dates[max(0, i - ic_lookback):i]
        past_labels = labels.filter(pl.col("date").is_in(past_dates))
        past_events = all_events.filter(pl.col("date").is_in(past_dates))

        if past_events.height < 1000 or past_labels.height < 5000:
            continue

        # 计算事件IC
        ic_df = compute_event_ic(past_events, past_labels)
        positive_events = ic_df.filter(
            (pl.col("mean_ic") > 0.01) & (pl.col("pos_rate") > 0.55)
        )

        if positive_events.height == 0:
            continue

        # 当天的事件
        day_events = all_events.filter(pl.col("date") == date)
        day_labels = labels.filter(pl.col("date") == date)

        if day_events.height == 0 or day_labels.height < 200:
            continue

        # 正IC事件名
        pos_event_names = positive_events["event_name"].to_list()
        pos_event_ics = dict(zip(
            positive_events["event_name"].to_list(),
            positive_events["mean_ic"].to_list()
        ))

        # 事件驱动评分
        day_pos_events = day_events.filter(pl.col("event_name").is_in(pos_event_names))

        if day_pos_events.height == 0:
            continue

        # 计算每只股票的事件alpha
        # 用Python计算IC权重，避免map_elements问题
        ic_weights = [pos_event_ics.get(name, 0) for name in day_pos_events["event_name"].to_list()]
        scored = day_pos_events.with_columns(
            pl.Series("ic_weight", ic_weights)
        ).with_columns(
            (pl.col("intensity") * pl.col("ic_weight")).alias("event_score")
        )

        stock_scores = scored.group_by("code").agg(
            pl.col("event_score").sum().alias("event_alpha"),
            pl.col("event_name").n_unique().alias("n_events"),
        ).sort("event_alpha", descending=True)

        # Alpha Top N
        top_alpha_codes = stock_scores.head(n_top)["code"].to_list()

        # 获取Top N的收益
        alpha_rets_df = day_labels.filter(pl.col("symbol").is_in(top_alpha_codes))
        if alpha_rets_df.height == 0:
            continue
        alpha_ret = alpha_rets_df["excess_return_5d"].mean()
        alpha_rets.append(alpha_ret)

        # Random Top N
        all_codes = day_labels["symbol"].unique().to_list()
        if len(all_codes) < n_top:
            continue
        rand_codes = rng.choice(all_codes, size=n_top, replace=False).tolist()
        rand_rets_df = day_labels.filter(pl.col("symbol").is_in(rand_codes))
        random_ret = rand_rets_df["excess_return_5d"].mean()
        random_rets.append(random_ret)

        # 记录事件IC
        event_ic_history.append({
            "date": date,
            "n_positive_events": positive_events.height,
            "best_ic": positive_events["mean_ic"].max(),
            "avg_ic": positive_events["mean_ic"].mean(),
        })

    # 汇总结果
    alpha_arr = np.array(alpha_rets)
    random_arr = np.array(random_rets)
    diff = alpha_arr - random_arr

    print(f"\n{'='*80}")
    print(f"事件驱动选股 Walk-Forward 验证")
    print(f"{'='*80}")
    print(f"测试期: {all_dates[ic_lookback]} ~ {all_dates[-1]} ({len(alpha_rets)}天)")
    print(f"IC lookback: {ic_lookback}天")
    print(f"\n事件IC统计:")
    if event_ic_history:
        avg_pos = np.mean([h["n_positive_events"] for h in event_ic_history])
        avg_best = np.mean([h["best_ic"] for h in event_ic_history])
        print(f"  平均正IC事件数: {avg_pos:.1f}")
        print(f"  平均最强IC: {avg_best:.4f}")

    print(f"\nAlpha vs Random:")
    print(f"  Alpha:   均值={alpha_arr.mean():.4f}%, 胜率={np.mean(alpha_arr>0):.1%}")
    print(f"  Random:  均值={random_arr.mean():.4f}%, 胜率={np.mean(random_arr>0):.1%}")
    print(f"  差异:    均值={diff.mean():.4f}%, Alpha胜={np.mean(diff>0):.1%}")

    if len(alpha_arr) > 2:
        t, p = sp_stats.ttest_rel(alpha_arr, random_arr)
        print(f"  配对t检验: t={t:.3f}, p={p:.4f}")
        if p < 0.05:
            print(f"  结论: Alpha {'显著优于' if diff.mean() > 0 else '显著劣于'} Random (p<0.05)")
        else:
            print(f"  结论: Alpha与Random无显著差异 (p>0.05)")

    # 月度分析
    print(f"\n月度表现:")
    monthly = {}
    for i, date in enumerate(all_dates[ic_lookback:ic_lookback + len(alpha_rets)]):
        month = str(date)[:7]
        if month not in monthly:
            monthly[month] = {"alpha": [], "random": []}
        monthly[month]["alpha"].append(alpha_rets[i])
        monthly[month]["random"].append(random_rets[i])

    for month, data in sorted(monthly.items()):
        a = np.array(data["alpha"])
        r = np.array(data["random"])
        d = a - r
        print(f"  {month}: Alpha={a.mean():.4f}%, Random={r.mean():.4f}%, "
              f"差={d.mean():.4f}%, Alpha胜={np.mean(d>0):.1%}")

    return alpha_arr, random_arr


if __name__ == "__main__":
    print("=" * 80)
    print("ACOS 2.1 事件驱动选股引擎 - 原型验证")
    print("=" * 80)

    # Walk-forward验证
    validate_event_driven(
        start_date="2025-01-01",
        end_date="2026-06-12",
        n_top=20,
        ic_lookback=60,
    )
