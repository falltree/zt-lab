"""阶段16: 真实状态改变事件发现 (V2)

从真实因子+股价轨迹发现 5 类状态改变事件 (boolean), 完全绕开 V1 的 Q25/Q75 离散化路径:
  Type 1: 趋势反转 (slope 符号反转)        - 198 候选 (33 因子 × 3 窗口 × 2 方向)
  Type 2: 加速度穿越零点 (curv 零点穿越)    - 198 候选
  Type 3: N 日极值突破 (pos 接近 0/1)       - 132 候选 (33 因子 × 2 窗口 × 2 方向)
  Type 4: 因子-价格背离 (slope 符号相反)    - 66 候选 (33 因子 × 2 方向)
  Type 5: 跨因子共振 (同日同步反转)         - 12 候选 (6 pair × 2 方向)

对每个 boolean 事件计算 T+2/T+3/T+4 的 daily spearman IC, 筛选:
  |ic|>0.005, stability>0.45, support>=15, direction=="bull"

输出: state_change_events_T2.parquet, state_change_events_T3.parquet, state_change_events_T4.parquet
schema: [event_name, event_type, factor, window, direction, ic, stability, support, lift, horizon]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
BEAR_DIR = PROJECT_ROOT / "sandbox" / "experiments" / "bear"

FACTOR_COLS = [
    "pdi", "mdi", "adx", "qd", "sd", "zd", "jqd", "jsd", "jzd",
    "zl1", "zl2", "zl3", "zl6", "zl12",
    "rsi1", "rsi2", "rsi3", "k", "d", "j",
    "vol", "mavol5", "mavol35", "adtm",
    "mb", "ub", "lb", "bb", "band_width",
    "dif", "dea", "macd", "cci",
]

WINDOWS = [3, 5, 10]
BREAK_WINDOWS = [5, 10]
CROSS_PAIRS = [
    ("pdi", "mdi"), ("qd", "sd"), ("k", "d"),
    ("dif", "dea"), ("vol", "mavol5"), ("mavol5", "mavol35"),
]
HORIZONS = [2, 3, 4]

IC_THRESHOLD = 0.005
STABILITY_THRESHOLD = 0.45
MIN_SUPPORT = 15
EPS = 1e-6


def compute_state_change_events(traj_df: pl.DataFrame) -> pl.DataFrame:
    """生成 5 类 boolean 事件列, 返回 [date, code, ...event_cols]"""
    df = traj_df.sort(["code", "date"])
    exprs = []
    event_meta = []

    for f in FACTOR_COLS:
        for w in WINDOWS:
            slope_col = f"trj_{f}_slope_{w}d"
            curv_col = f"trj_{f}_curv_{w}d"
            if slope_col not in df.columns:
                continue

            # Type 1: slope 符号反转
            flip_up_name = f"trj_{f}_slope_{w}d_flip_up"
            flip_dn_name = f"trj_{f}_slope_{w}d_flip_dn"
            exprs.append(
                ((pl.col(slope_col).shift(1).over("code") < 0)
                 & (pl.col(slope_col) >= 0))
                .cast(pl.Boolean).alias(flip_up_name)
            )
            exprs.append(
                ((pl.col(slope_col).shift(1).over("code") >= 0)
                 & (pl.col(slope_col) < 0))
                .cast(pl.Boolean).alias(flip_dn_name)
            )
            event_meta.append((flip_up_name, "slope_flip", f, w, "bull"))
            event_meta.append((flip_dn_name, "slope_flip", f, w, "bear"))

            # Type 2: curv 零点穿越
            if curv_col in df.columns:
                cross0_up_name = f"trj_{f}_curv_{w}d_cross0_up"
                cross0_dn_name = f"trj_{f}_curv_{w}d_cross0_dn"
                exprs.append(
                    ((pl.col(curv_col).shift(1).over("code") < 0)
                     & (pl.col(curv_col) >= 0))
                    .cast(pl.Boolean).alias(cross0_up_name)
                )
                exprs.append(
                    ((pl.col(curv_col).shift(1).over("code") >= 0)
                     & (pl.col(curv_col) < 0))
                    .cast(pl.Boolean).alias(cross0_dn_name)
                )
                event_meta.append((cross0_up_name, "curv_cross0", f, w, "bull"))
                event_meta.append((cross0_dn_name, "curv_cross0", f, w, "bear"))

        # Type 3: N 日极值突破 (用 pos 代理, pos>0.99=创新高, pos<0.01=创新低)
        for n in BREAK_WINDOWS:
            pos_col = f"trj_{f}_pos_{n}d"
            if pos_col not in df.columns:
                continue
            break_max_name = f"trj_{f}_break_max_{n}d"
            break_min_name = f"trj_{f}_break_min_{n}d"
            exprs.append(
                (pl.col(pos_col) > 0.99).cast(pl.Boolean).alias(break_max_name)
            )
            exprs.append(
                (pl.col(pos_col) < 0.01).cast(pl.Boolean).alias(break_min_name)
            )
            event_meta.append((break_max_name, "break_extremum", f, n, "bull"))
            event_meta.append((break_min_name, "break_extremum", f, n, "bear"))

    # Type 4: 因子-价格背离 (用 slope_3d 符号相反)
    price_slope_col = "trj_price_slope_3d"
    if price_slope_col in df.columns:
        for f in FACTOR_COLS:
            slope_col = f"trj_{f}_slope_3d"
            if slope_col not in df.columns:
                continue
            div_bull_name = f"trj_{f}_price_div_bull"
            div_bear_name = f"trj_{f}_price_div_bear"
            # bull divergence: 因子上升 (slope>=0) 但价格下降 (slope<0) → 看涨背离
            exprs.append(
                ((pl.col(slope_col) >= 0) & (pl.col(price_slope_col) < 0))
                .cast(pl.Boolean).alias(div_bull_name)
            )
            # bear divergence: 因子下降 但价格上升 → 看跌背离
            exprs.append(
                ((pl.col(slope_col) < 0) & (pl.col(price_slope_col) >= 0))
                .cast(pl.Boolean).alias(div_bear_name)
            )
            event_meta.append((div_bull_name, "price_div", f, 3, "bull"))
            event_meta.append((div_bear_name, "price_div", f, 3, "bear"))

    # Type 5: 跨因子共振 (同日同步反转, 用 slope_3d)
    for a, b in CROSS_PAIRS:
        slope_a = f"trj_{a}_slope_3d"
        slope_b = f"trj_{b}_slope_3d"
        if slope_a not in df.columns or slope_b not in df.columns:
            continue
        sync_up_name = f"trj_{a}_{b}_sync_flip_up"
        sync_dn_name = f"trj_{a}_{b}_sync_flip_dn"
        exprs.append(
            ((pl.col(slope_a).shift(1).over("code") < 0)
             & (pl.col(slope_a) >= 0)
             & (pl.col(slope_b).shift(1).over("code") < 0)
             & (pl.col(slope_b) >= 0))
            .cast(pl.Boolean).alias(sync_up_name)
        )
        exprs.append(
            ((pl.col(slope_a).shift(1).over("code") >= 0)
             & (pl.col(slope_a) < 0)
             & (pl.col(slope_b).shift(1).over("code") >= 0)
             & (pl.col(slope_b) < 0))
            .cast(pl.Boolean).alias(sync_dn_name)
        )
        event_meta.append((sync_up_name, "sync_flip", f"{a}_{b}", 3, "bull"))
        event_meta.append((sync_dn_name, "sync_flip", f"{a}_{b}", 3, "bear"))

    print(f"  生成 {len(exprs)} 个 boolean 事件列...")
    df = df.with_columns(exprs)

    event_cols = [m[0] for m in event_meta]
    keep_cols = ["date", "code"] + event_cols
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df.select(keep_cols)

    print(f"  实际生成: {len(event_cols)} 事件列 (过滤后保留 {len(keep_cols)-2})")
    type_counts = {}
    for _, t, _, _, _ in event_meta:
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"  类型分布: {type_counts}")

    return df, event_meta


def compute_event_ic(events_df: pl.DataFrame, event_meta: list,
                     fwd_ret_col: str) -> pl.DataFrame:
    """对每个 boolean 事件列计算 daily spearman IC vs fwd_ret_col"""
    if fwd_ret_col not in events_df.columns:
        return pl.DataFrame()

    # 过滤有效 fwd_ret
    valid = events_df.filter(pl.col(fwd_ret_col).is_not_null())
    if valid.is_empty():
        return pl.DataFrame()

    results = []
    meta_dict = {m[0]: m for m in event_meta}

    event_cols = [c for c in events_df.columns
                  if c not in ("date", "code", fwd_ret_col)]

    print(f"  计算 {len(event_cols)} 事件的 IC vs {fwd_ret_col}...")
    for i, event_name in enumerate(event_cols):
        if i % 100 == 0:
            print(f"    {i}/{len(event_cols)}...")
        ev_type, factor, window, default_dir = meta_dict[event_name][1:5]

        ic, stability, support, lift = _compute_boolean_ic(
            valid, event_name, fwd_ret_col
        )

        if abs(ic) < IC_THRESHOLD:
            continue
        if stability < STABILITY_THRESHOLD:
            continue
        if support < MIN_SUPPORT:
            continue

        direction = "bull" if ic > 0 else "bear"
        results.append({
            "event_name": event_name,
            "event_type": ev_type,
            "factor": factor,
            "window": window,
            "direction": direction,
            "ic": round(ic, 6),
            "stability": round(stability, 4),
            "support": support,
            "lift": round(lift, 4),
        })

    if not results:
        return pl.DataFrame()

    ic_df = pl.DataFrame(results)
    ic_df = ic_df.sort("ic", descending=True)
    return ic_df


def _compute_boolean_ic(df: pl.DataFrame, event_col: str,
                        ret_col: str) -> tuple:
    """计算 boolean 事件 (True/False) 与 ret 的 daily spearman IC
    对于 boolean, 转为 0/1 后计算 spearman
    """
    valid = df.filter(
        pl.col(event_col).is_not_null()
        & pl.col(ret_col).is_not_null()
        & pl.col(ret_col).is_finite()
    )

    if valid.height == 0:
        return 0.0, 0.0, 0, 0.0

    daily = (
        valid.group_by("date")
        .agg([
            pl.corr(
                pl.col(event_col).cast(pl.Float64),
                pl.col(ret_col).cast(pl.Float64),
                method="spearman",
            ).alias("_ic"),
            pl.len().alias("_n_total"),
            pl.col(event_col).sum().alias("_n_triggered"),
        ])
        .filter(
            (pl.col("_n_total") >= 30)
            & (pl.col("_n_triggered") >= 5)
            & pl.col("_ic").is_not_null()
            & pl.col("_ic").is_finite()
        )
    )

    support = daily.height
    if support < 5:
        return 0.0, 0.0, 0, 0.0

    mean_ic = float(daily.select(pl.col("_ic").mean()).item() or 0)
    stability = float(daily.select((pl.col("_ic") > 0).mean()).item() or 0)

    # lift: 事件触发率
    total_n = float(daily.select(pl.col("_n_total").sum()).item() or 1)
    triggered_n = float(daily.select(pl.col("_n_triggered").sum()).item() or 0)
    lift = triggered_n / total_n if total_n > 0 else 0.0

    return mean_ic, stability, support, lift


def main():
    print("=" * 70)
    print(" 阶段16: 真实状态改变事件发现 (V2)")
    print("=" * 70)

    print(f"\n加载 traj_features_train.parquet...")
    traj_df = pl.read_parquet(str(BEAR_DIR / "traj_features_train.parquet"))
    print(f"  行数: {len(traj_df):,}, 列数: {len(traj_df.columns)}")
    print(f"  日期: {traj_df['date'].min()} ~ {traj_df['date'].max()}")

    print(f"\n计算 5 类状态改变事件...")
    events_df, event_meta = compute_state_change_events(traj_df)

    del traj_df
    gc.collect()

    print(f"\n事件 DataFrame: {len(events_df):,} 行 × {len(events_df.columns)} 列")

    # 预加载所有 fwd_ret 列 (避免重复扫描 2.3GB parquet)
    print(f"\n加载 fwd_ret 列...")
    fwd_ret_df = pl.read_parquet(
        str(BEAR_DIR / "traj_features_train.parquet"),
        columns=["date", "code"] + [f"fwd_ret_{h}d" for h in HORIZONS],
    )
    print(f"  fwd_ret: {len(fwd_ret_df):,} 行")

    for horizon in HORIZONS:
        print(f"\n{'='*60}")
        print(f"  Horizon T+{horizon}")
        print(f"{'='*60}")

        fwd_col = f"fwd_ret_{horizon}d"

        # 加入 fwd_ret 列 (用于 IC 计算)
        events_with_ret = events_df.join(
            fwd_ret_df.select(["date", "code", fwd_col]),
            on=["date", "code"], how="inner",
        )
        print(f"  join 后: {len(events_with_ret):,} 行 (含 {fwd_col})")

        if fwd_col not in events_with_ret.columns:
            print(f"  {fwd_col} 不存在, 跳过")
            continue

        ic_df = compute_event_ic(events_with_ret, event_meta, fwd_col)
        del events_with_ret
        gc.collect()

        if ic_df.is_empty():
            print(f"  无事件通过筛选")
            continue

        ic_df = ic_df.with_columns(pl.lit(horizon).alias("horizon"))

        # 仅保留 direction=="bull" (熊市短线以预测正收益事件为主)
        bull_events = ic_df.filter(pl.col("direction") == "bull")
        print(f"  通过筛选事件: {len(ic_df)} (bull: {len(bull_events)}, bear: {len(ic_df) - len(bull_events)})")

        print(f"\n  TOP 15 bull 事件:")
        for row in bull_events.head(15).iter_rows(named=True):
            print(f"    {row['event_name']:50s} type={row['event_type']:15s} "
                  f"IC={row['ic']:+.4f} stab={row['stability']:.2f} "
                  f"sup={row['support']:4d} lift={row['lift']:.3f}")

        # 按类型分布
        type_dist = bull_events.group_by("event_type").agg(
            pl.len().alias("count"),
            pl.col("ic").mean().alias("avg_ic"),
        ).sort("count", descending=True)
        print(f"\n  bull 事件类型分布:")
        for row in type_dist.iter_rows(named=True):
            print(f"    {row['event_type']:15s} count={row['count']:3d} avg_ic={row['avg_ic']:+.4f}")

        output_path = BEAR_DIR / f"state_change_events_T{horizon}.parquet"
        bull_events.write_parquet(str(output_path))
        print(f"\n  已保存: {output_path} ({len(bull_events)} 事件)")

        gc.collect()

    print(f"\n{'='*70}")
    print(f" 阶段16 完成")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
