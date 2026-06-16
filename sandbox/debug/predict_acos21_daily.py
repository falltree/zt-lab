"""ACOS 2.1 单日预测脚本 — 为指定日期生成top20选股

用法: python3 sandbox/debug/predict_acos21_daily.py [YYYYMMDD]
默认: 20260615

流程:
1. 加载species_registry (事件IC映射)
2. 加载CS数据 (近2个月，用于事件计算和regime识别)
3. 实时计算事件宽表 (TRAJ + L1L2 + L3)
4. 识别当日regime
5. 选择适配物种 → Blended IC → alpha_score → top20
6. 计算上榜天数
7. 保存到 storage/predictions/acos21/YYYYMMDD/top20.parquet
"""
import sys
import os
import json
import gc
import time
from datetime import date, datetime, timedelta
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import numpy as np

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("predict_acos21_daily", "trainhub")

# ============================================================
# 配置
# ============================================================
PRED_DIR = Path(PROJECT_ROOT) / "storage" / "predictions"
ACOS21_DIR = PRED_DIR / "acos21"
SPECIES_REGISTRY_PATH = ACOS21_DIR / "species_registry.parquet"
TARGET_DATE = sys.argv[1] if len(sys.argv) > 1 else "20260615"

# 解析目标日期
TARGET_DT = date(int(TARGET_DATE[:4]), int(TARGET_DATE[4:6]), int(TARGET_DATE[6:8]))
TARGET_STR = f"{TARGET_DT.year}-{TARGET_DT.month:02d}-{TARGET_DT.day:02d}"


def load_species_registry():
    """加载物种注册表"""
    if not SPECIES_REGISTRY_PATH.exists():
        logger.error(f"Species registry not found: {SPECIES_REGISTRY_PATH}")
        return pl.DataFrame()
    df = pl.read_parquet(str(SPECIES_REGISTRY_PATH))
    logger.info(f"Loaded {df.height} species from registry")
    return df


def load_cs_data():
    """加载CS数据 (近2个月 + 前一年同月，确保有足够历史)"""
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))

    # 需要的数据范围: 目标日期前2个月
    start_date = TARGET_DT - timedelta(days=90)
    target_year = TARGET_DT.year
    target_month = TARGET_DT.month

    # 加载相关月份的CS数据
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="):
                year_val = int(p.split("=")[1])
            if p.startswith("month="):
                month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        # 加载目标日期前3个月到目标月的数据
        file_date = date(year_val, month_val, 1)
        if file_date >= date(start_date.year, start_date.month, 1):
            try:
                df = pl.read_parquet(str(f))
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Failed to read {f}: {e}")

    if not dfs:
        logger.error("No CS data found")
        return pl.DataFrame()

    cs_df = pl.concat(dfs, how="diagonal_relaxed")
    del dfs; gc.collect()

    # 过滤到需要的日期范围
    cs_df = cs_df.filter(pl.col("date") >= start_date)
    cs_df = cs_df.filter(pl.col("date") <= TARGET_DT)

    logger.info(f"CS data: {cs_df.height:,} rows, {cs_df['date'].n_unique()} dates")
    return cs_df


def load_raw_close():
    """加载raw close数据"""
    raw_base = PathGuard.get_raw_path("daily")
    raw_files = sorted(raw_base.glob("**/data.parquet"))

    start_date = TARGET_DT - timedelta(days=90)
    dfs = []
    for f in raw_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="):
                year_val = int(p.split("=")[1])
            if p.startswith("month="):
                month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date(year_val, month_val, 1)
        if file_date >= date(start_date.year, start_date.month, 1):
            try:
                df = pl.read_parquet(str(f), columns=["symbol", "date", "close"])
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Failed to read {f}: {e}")

    if not dfs:
        return pl.DataFrame()

    close_df = pl.concat(dfs, how="diagonal_relaxed")
    close_df = close_df.filter(pl.col("date") >= start_date)
    close_df = close_df.filter(pl.col("date") <= TARGET_DT)
    return close_df


def compute_events(cs_df, individual_events):
    """计算事件宽表 (与species_replay.py中的_compute_events_for_replay一致)"""
    need_traj = any(e.startswith("trj_") for e in individual_events)
    need_enhanced = any(not e.startswith("trj_") and not e.startswith("L3_") for e in individual_events)
    need_critical = any(e.startswith("L3_") for e in individual_events)

    wide_frags = []

    if need_traj:
        logger.info("Computing trajectory features...")
        try:
            from trainer.feature.trajectory_lab.trajectory_engine import TrajectoryEngine
            traj = TrajectoryEngine.compute(cs_df)

            # 离散化 HI/LO
            for ev in list(individual_events):
                if ev.endswith("_HI") or ev.endswith("_LO"):
                    orig = ev.replace("_HI", "").replace("_LO", "")
                    if orig in traj.columns and ev not in traj.columns:
                        q75 = traj.select(pl.col(orig).quantile(0.75)).item()
                        q25 = traj.select(pl.col(orig).quantile(0.25)).item()
                        if q75 is not None and q25 is not None and q75 != q25:
                            if ev.endswith("_HI"):
                                traj = traj.with_columns(
                                    pl.when(pl.col(orig) > q75).then(1.0).otherwise(0.0)
                                    .cast(pl.Float32).alias(ev))
                            else:
                                traj = traj.with_columns(
                                    pl.when(pl.col(orig) < q25).then(1.0).otherwise(0.0)
                                    .cast(pl.Float32).alias(ev))

            avail_traj = [c for c in individual_events if c in traj.columns]
            if avail_traj:
                wide_frags.append(traj.select(["date", "code"] + avail_traj))
                logger.info(f"  Trajectory: {len(avail_traj)} features available")
            del traj; gc.collect()
        except Exception as e:
            logger.error(f"Trajectory failed: {e}")

    if need_enhanced:
        logger.info("Computing enhanced events...")
        try:
            from trainer.genome.enhanced_event_engine import EnhancedEventEngine
            events = EnhancedEventEngine.compute_events(cs_df)
            avail_ev = [c for c in individual_events if c in events.columns]
            if avail_ev:
                wide_frags.append(events.select(["date", "code"] + avail_ev))
                logger.info(f"  Enhanced: {len(avail_ev)} events available")
            del events; gc.collect()
        except Exception as e:
            logger.error(f"Enhanced events failed: {e}")

    if need_critical:
        logger.info("Computing critical events...")
        try:
            from trainer.genome.critical_event_engine import CriticalEventEngine
            critical = CriticalEventEngine.compute_events(cs_df)
            if not critical.is_empty():
                critical = critical.with_columns(("L3_" + pl.col("event_name")).alias("event_name"))
                pivoted = critical.pivot(on="event_name", index=["date", "code"],
                                        values="intensity", aggregate_function="max")
                avail_crit = [c for c in individual_events if c in pivoted.columns]
                if avail_crit:
                    wide_frags.append(pivoted.select(["date", "code"] + avail_crit))
                    logger.info(f"  Critical: {len(avail_crit)} events available")
                del pivoted; gc.collect()
            del critical; gc.collect()
        except Exception as e:
            logger.error(f"Critical events failed: {e}")

    if not wide_frags:
        return pl.DataFrame()

    wide = wide_frags[0]
    for frag in wide_frags[1:]:
        wide = wide.join(frag, on=["date", "code"], how="left")
    del wide_frags; gc.collect()

    ev_cols = [c for c in wide.columns if c not in ("date", "code")]
    wide = wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    logger.info(f"Event wide table: {wide.height:,} rows, {len(ev_cols)} event columns")
    return wide


def compute_regime(cs_df):
    """计算当日regime (与species_replay.py一致)"""
    mkt_daily = (
        cs_df.sort(["symbol", "date"])
        .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([
            pl.col("daily_ret").mean().alias("mkt_ret"),
            pl.col("daily_ret").std().alias("mkt_vol"),
        ])
        .sort("date")
    )

    mkt_daily = mkt_daily.with_columns([
        pl.col("mkt_ret").rolling_mean(20).alias("mkt_ret_smooth"),
        pl.col("mkt_vol").rolling_mean(20).alias("mkt_vol_smooth"),
    ])

    vol_q75 = mkt_daily.select(pl.col("mkt_vol_smooth").quantile(0.75)).item() or 0.02
    ret_q75 = mkt_daily.select(pl.col("mkt_ret_smooth").quantile(0.75)).item() or 0.001
    ret_q25 = mkt_daily.select(pl.col("mkt_ret_smooth").quantile(0.25)).item() or -0.001

    # 获取目标日期的regime
    target_row = mkt_daily.filter(pl.col("date") == TARGET_DT)
    if target_row.is_empty():
        logger.warning(f"No market data for {TARGET_DT}, defaulting to sideways")
        return "sideways"

    mr = target_row["mkt_ret_smooth"].item()
    mv = target_row["mkt_vol_smooth"].item()

    if mr is None or mv is None:
        return "sideways"

    if mv > vol_q75:
        regime = "volatile"
    elif mr > ret_q75:
        regime = "bull"
    elif mr < ret_q25:
        regime = "bear"
    else:
        regime = "sideways"

    logger.info(f"Regime for {TARGET_DT}: {regime} (ret_smooth={mr:.6f}, vol_smooth={mv:.6f})")
    logger.info(f"  Thresholds: vol_q75={vol_q75:.6f}, ret_q75={ret_q75:.6f}, ret_q25={ret_q25:.6f}")
    return regime


def load_name_map():
    """加载symbol→name映射"""
    map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
    if map_path.exists():
        df = pl.read_parquet(str(map_path))
        if "symbol" in df.columns and "name" in df.columns:
            return dict(df.select("symbol", "name").iter_rows())
    return {}


def load_existing_top20_history():
    """加载已有的top20历史，用于计算上榜天数"""
    history = {}  # symbol → set of date strings
    if not ACOS21_DIR.exists():
        return history

    # 从top20_all.parquet加载
    top20_all_path = ACOS21_DIR / "top20_all.parquet"
    if top20_all_path.exists():
        try:
            df = pl.read_parquet(str(top20_all_path), columns=["date", "symbol"])
            for row in df.iter_rows(named=True):
                sym = row["symbol"]
                dt = str(row["date"])[:10]
                if sym not in history:
                    history[sym] = set()
                history[sym].add(dt)
            logger.info(f"Loaded top20 history: {len(history)} symbols from top20_all.parquet")
        except Exception as e:
            logger.warning(f"Failed to load top20_all.parquet: {e}")

    return history


def get_recent_trading_dates(n=20):
    """获取近N个交易日"""
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))

    # 只需要日期列
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = None
        for p in parts:
            if p.startswith("year="):
                year_val = int(p.split("=")[1])
        if year_val is None:
            continue
        if year_val >= TARGET_DT.year - 1:
            try:
                df = pl.read_parquet(str(f), columns=["date"])
                dfs.append(df)
            except Exception:
                pass

    if not dfs:
        return []

    all_dates = pl.concat(dfs, how="diagonal_relaxed").select("date").unique().sort("date")
    all_dates = all_dates.filter(pl.col("date") <= TARGET_DT)
    dates = all_dates.to_series().to_list()
    return [str(d) for d in dates[-n:]]


def main():
    t0 = time.time()
    logger.info(f"=== ACOS 2.1 Single-Day Prediction for {TARGET_DATE} ===")

    # Step 1: 加载物种注册表
    species_df = load_species_registry()
    if species_df.is_empty():
        logger.error("No species registry found!")
        return

    # 收集所有事件IC
    all_event_ic = {}
    all_event_overall_ic = {}
    all_combo_members = {}
    for row in species_df.iter_rows(named=True):
        try:
            ev_map = json.loads(row["event_ic_map"])
            for ev, ic_val in ev_map.items():
                if ev not in all_event_ic or abs(ic_val) > abs(all_event_ic[ev]):
                    all_event_ic[ev] = ic_val
        except Exception:
            pass
        try:
            ov_map = json.loads(row["event_overall_ic_map"])
            for ev, ic_val in ov_map.items():
                if ev not in all_event_overall_ic or abs(ic_val) > abs(all_event_overall_ic[ev]):
                    all_event_overall_ic[ev] = ic_val
        except Exception:
            pass
        try:
            cm = json.loads(row["combo_members"])
            all_combo_members.update(cm)
        except Exception:
            pass

    # 收集独立事件名
    individual_events = set()
    for ev in all_event_ic:
        if ev in all_combo_members:
            individual_events.update(all_combo_members[ev])
        else:
            individual_events.add(ev)

    logger.info(f"Total events: {len(all_event_ic)} ({len(individual_events)} individual)")

    # 按regime分组species
    regime_species = {}
    for row in species_df.iter_rows(named=True):
        r = row["regime"]
        if r not in regime_species:
            regime_species[r] = []
        regime_species[r].append(row)

    # Step 2: 加载CS数据
    cs_df = load_cs_data()
    if cs_df.is_empty():
        logger.error("No CS data!")
        return

    # 合并close
    close_df = load_raw_close()
    if not close_df.is_empty():
        cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
        del close_df; gc.collect()

    cs_df = cs_df.filter(pl.col("close").is_not_null())
    cs_df = cs_df.sort(["symbol", "date"])

    # Step 3: 计算事件宽表
    event_wide = compute_events(cs_df, individual_events)
    if event_wide.is_empty():
        logger.error("Event computation failed!")
        return

    # 添加combo列
    combo_cols = []
    for combo_name, members in all_combo_members.items():
        if combo_name in all_event_ic and len(members) == 2:
            a, b = members
            if a in event_wide.columns and b in event_wide.columns:
                event_wide = event_wide.with_columns(
                    pl.min_horizontal([pl.col(a), pl.col(b)]).cast(pl.Float32).alias(combo_name)
                )
                combo_cols.append(combo_name)

    logger.info(f"Event wide with combos: {len(event_wide.columns)} cols ({len(combo_cols)} combos)")

    # Step 4: 识别regime
    regime = compute_regime(cs_df)

    # Step 5: 选择适配物种
    if regime == "bull":
        active_species = list(regime_species.get("all", []))
    else:
        active_species = list(regime_species.get(regime, []))
        universal_sp = regime_species.get("all", [])
        for sp in universal_sp:
            if sp not in active_species:
                active_species.append(sp)

    logger.info(f"Active species for {regime}: {[sp['species_id'] for sp in active_species]}")

    # 合并事件IC
    day_cond_ic = {}
    day_overall_ic = {}
    for sp in active_species:
        try:
            ev_map = json.loads(sp["event_ic_map"])
            for ev, ic_val in ev_map.items():
                if ev not in day_cond_ic or abs(ic_val) > abs(day_cond_ic[ev]):
                    day_cond_ic[ev] = ic_val
        except Exception:
            pass
        try:
            ov_map = json.loads(sp["event_overall_ic_map"])
            for ev, ic_val in ov_map.items():
                if ev not in day_overall_ic or abs(ic_val) > abs(day_overall_ic[ev]):
                    day_overall_ic[ev] = ic_val
        except Exception:
            pass

    # Blended weight: 0.5 × conditional_ic + 0.5 × overall_ic
    day_ic = {}
    for ev in set(list(day_cond_ic.keys()) + list(day_overall_ic.keys())):
        cond = day_cond_ic.get(ev, 0)
        overall = day_overall_ic.get(ev, 0)
        day_ic[ev] = 0.5 * cond + 0.5 * overall

    if not day_ic:
        day_ic = all_event_ic

    # Step 6: 计算alpha_score
    day_cs = cs_df.filter(pl.col("date") == TARGET_DT)
    day_ev = event_wide.filter(pl.col("date") == TARGET_DT)

    if day_cs.is_empty() or day_ev.is_empty():
        logger.error(f"No data for {TARGET_DT}!")
        return

    avail = {c: day_ic[c] for c in day_ev.columns
             if c in day_ic and c not in ("date", "code")}
    logger.info(f"Available events for scoring: {len(avail)}")

    if not avail:
        logger.error("No available events for scoring!")
        return

    score_exprs = [
        (pl.col(ev).fill_null(0.0) * ic_val).alias(f"_s_{ev}")
        for ev, ic_val in avail.items() if ic_val != 0
    ]
    if not score_exprs:
        logger.error("No non-zero IC events!")
        return

    scored = day_ev.with_columns(score_exprs)
    sc = [c for c in scored.columns if c.startswith("_s_")]
    scored = scored.with_columns(pl.sum_horizontal(sc).alias("alpha_score"))

    # 合并CS数据
    alpha_df = day_cs.select([
        pl.col("symbol"), pl.col("close")
    ]).join(
        scored.select(["code", "alpha_score"]),
        left_on="symbol", right_on="code", how="left"
    ).with_columns(
        pl.col("alpha_score").fill_null(0.0)
    )

    if alpha_df.height < 20:
        logger.error(f"Only {alpha_df.height} stocks, need at least 20!")
        return

    # Step 7: 选top20
    top20 = alpha_df.sort("alpha_score", descending=True).head(20)

    # Step 8: 计算上榜天数
    top20_history = load_existing_top20_history()
    recent_dates = get_recent_trading_dates(20)

    # 添加当日上榜
    top20_syms = top20["symbol"].to_list()
    for sym in top20_syms:
        if sym not in top20_history:
            top20_history[sym] = set()
        top20_history[sym].add(TARGET_STR)

    is_new_list = []
    consecutive_list = []
    total_list = []
    for sym in top20_syms:
        hist = top20_history.get(sym, set())
        total = sum(1 for d in recent_dates if d in hist)
        consecutive = 0
        for d in reversed(recent_dates):
            if d in hist:
                consecutive += 1
            else:
                break
        is_new_list.append(total == 1)
        consecutive_list.append(consecutive)
        total_list.append(total)

    # Step 9: 构建输出
    _SPECIES_NAMES = {
        "bull": "牛市猎手", "bear": "熊市守护",
        "sideways": "震荡适应", "volatile": "波动收割",
    }
    sp_display = _SPECIES_NAMES.get(regime, regime)
    sp_id = f"SP_{regime.upper()}"

    name_map = load_name_map()

    top20_rows = top20.select([
        pl.col("symbol"),
        pl.col("alpha_score").alias("score"),
    ]).with_columns([
        (pl.arange(1, pl.len() + 1)).alias("rank"),
        pl.lit(regime).alias("regime"),
        pl.lit(sp_id).alias("species_id"),
        pl.lit(sp_display).alias("species_name"),
        pl.lit(f'["{sp_id}", "SP_UNIVERSAL"]').alias("contributing_species"),
        pl.Series("is_new", is_new_list),
        pl.Series("consecutive_days", consecutive_list),
        pl.Series("total_days", total_list),
    ])

    # 添加名称
    if name_map:
        syms = top20_rows["symbol"].to_list()
        names = [name_map.get(s, "") for s in syms]
        top20_rows = top20_rows.with_columns(pl.Series("name", names))

    # Step 10: 保存
    output_dir = ACOS21_DIR / TARGET_DATE
    PathGuard.ensure_dir(output_dir)
    output_path = output_dir / "top20.parquet"
    PathGuard.write_parquet(top20_rows, output_path)

    logger.info(f"\n{'='*60}")
    logger.info(f"ACOS 2.1 Top20 for {TARGET_DATE}:")
    logger.info(f"{'='*60}")
    logger.info(f"Regime: {regime}")
    logger.info(f"Species: {sp_id} + SP_UNIVERSAL")
    logger.info(f"Events used: {len(avail)}")
    for i, row in enumerate(top20_rows.iter_rows(named=True)):
        name = row.get("name", "")
        sym = row["symbol"]
        score = row["score"]
        cd = row["consecutive_days"]
        td = row["total_days"]
        new = "🆕" if row["is_new"] else ""
        logger.info(f"  {i+1:2d}. {sym} {name:8s} score={score:.4f} 上榜{cd}天/总{td}天 {new}")

    logger.info(f"\nSaved to: {output_path}")
    logger.info(f"Total time: {time.time() - t0:.1f}s")

    # 同时更新top20_all.parquet (追加)
    top20_all_path = ACOS21_DIR / "top20_all.parquet"
    try:
        date_col = pl.lit(TARGET_STR).alias("date")
        row_to_append = top20_rows.with_columns(date_col)

        if top20_all_path.exists():
            existing = pl.read_parquet(str(top20_all_path))
            # 删除已有同日数据
            existing = existing.filter(pl.col("date") != TARGET_STR)
            combined = pl.concat([existing, row_to_append], how="diagonal_relaxed")
        else:
            combined = row_to_append

        PathGuard.write_parquet(combined, top20_all_path)
        logger.info(f"Updated top20_all.parquet ({combined.height} rows)")
    except Exception as e:
        logger.warning(f"Failed to update top20_all.parquet: {e}")


if __name__ == "__main__":
    main()
