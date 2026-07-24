"""ACOS 2.1 单日预测脚本 — 多物种动态分配

用法: python3 sandbox/debug/predict_acos21_daily.py [YYYYMMDD]
默认: 最新交易日

物种设计（基于物种轨迹实验室验证）：
1. SP_HUNTER (猎手因子): 因子加权排名，偏好强势突破
2. SP_BREAKOUT (突破先锋): 事件驱动，偏好突破启动
3. SP_REVERSAL (反转猎手): 事件驱动，偏好超卖反弹
4. SP_CITIZEN (量价公民): 因子+事件混合，量价共振

市场轨迹分配：
- strong: Hunter 50%, Breakout 25%, Citizen 15%, Reversal 10%
- neutral: Hunter 45%, Citizen 20%, Breakout 15%, Reversal 20%
- weak: Hunter 30%, Reversal 30%, Citizen 25%, Breakout 15%

每只股票的主导物种 = 对其融合得分贡献最大的物种
"""
import sys
import gc
import time
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import numpy as np

from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("predict_acos21_daily", "trainhub")

# ============================================================
# 物种定义
# ============================================================

HUNTER_WEIGHTS = {
    "ub": 1.5, "bb": 1.5, "band_width": 1.0,
    "dif": 1.3, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 1.5, "cci": 1.3, "adx": 1.2,
}

BREAKOUT_EVENTS = {
    "bb_brk_0.5_up": 3.0, "bb_brk_0.8_up": 4.0,
    "rsi1_brk_70_up": 2.5, "k_brk_80_up": 2.5,
    "cci_brk_100_up": 2.5, "macd_brk_0_up": 2.0,
    "mavol5_x_mavol35_golden": 2.5, "vol_x_mavol5_golden": 2.0,
    "band_width_EXPANDING": 2.0, "band_width_SQUEEZE_to_EXPANDING": 3.0,
    "bb_ABOVE": 1.5, "pdi_TRENDING": 1.5,
    "dif_POSITIVE": 1.5, "macd_POSITIVE": 1.5,
}

REVERSAL_EVENTS = {
    "rsi1_brk_20_up": 2.5, "rsi1_brk_30_up": 2.0,
    "rsi2_brk_20_up": 2.0, "k_brk_20_up": 2.0,
    "cci_brk_-100_up": 2.5, "cci_brk_0_up": 1.5,
    "bb_BELOW": 1.5, "dif_NEGATIVE": 1.0, "dea_NEGATIVE": 1.0,
    "bb_BELOW_to_NEUTRAL": 2.0, "dif_NEGATIVE_to_NEUTRAL": 1.5,
    "macd_NEGATIVE_to_NEUTRAL": 1.5,
    "cci_OVERSOLD_to_NEUTRAL": 2.0, "d_OVERSOLD_to_NEUTRAL": 1.5,
    "mavol5_RISING": 1.0, "vol_x_mavol5_golden": 1.5,
}

CITIZEN_WEIGHTS = {
    "vol": 1.5, "mavol5": 1.4, "mavol35": 1.2,
    "dif": 1.2, "macd": 1.2, "rsi1": 1.0, "k": 1.1, "cci": 1.0,
    "qd": 1.5, "sd": 1.3, "zd": 1.3,
}

MARKET_SPECIES_WEIGHTS = {
    "strong":   {"SP_HUNTER": 0.50, "SP_BREAKOUT": 0.25, "SP_CITIZEN": 0.15, "SP_REVERSAL": 0.10},
    "neutral":  {"SP_HUNTER": 0.45, "SP_CITIZEN": 0.20, "SP_BREAKOUT": 0.15, "SP_REVERSAL": 0.20},
    "weak":     {"SP_HUNTER": 0.30, "SP_REVERSAL": 0.30, "SP_CITIZEN": 0.25, "SP_BREAKOUT": 0.15},
}

SPECIES_NAMES = {
    "SP_HUNTER": "猎手因子",
    "SP_BREAKOUT": "突破先锋",
    "SP_REVERSAL": "反转猎手",
    "SP_CITIZEN": "量价公民",
}

# ============================================================
# 配置
# ============================================================
PRED_DIR = Path(PROJECT_ROOT) / "storage" / "predictions"
ACOS21_DIR = PRED_DIR / "acos21"
TARGET_DATE = sys.argv[1] if len(sys.argv) > 1 else None
if TARGET_DATE is None:
    # 默认最新交易日
    TARGET_DATE = date.today().strftime("%Y%m%d")
TARGET_DT = date(int(TARGET_DATE[:4]), int(TARGET_DATE[4:6]), int(TARGET_DATE[6:8]))
TARGET_STR = f"{TARGET_DT.year}-{TARGET_DT.month:02d}-{TARGET_DT.day:02d}"


def load_cs_data():
    """加载CS数据"""
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))
    start_date = TARGET_DT - timedelta(days=90)
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="): year_val = int(p.split("=")[1])
            if p.startswith("month="): month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date(year_val, month_val, 1)
        if file_date >= date(start_date.year, start_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f)))
            except Exception as e:
                logger.warning(f"Failed to read {f}: {e}")
    if not dfs:
        return pl.DataFrame()
    cs_df = pl.concat(dfs, how="diagonal_relaxed")
    del dfs; gc.collect()
    cs_df = cs_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= TARGET_DT))
    logger.info(f"CS data: {cs_df.height:,} rows")
    return cs_df


def load_raw_close():
    """加载raw close"""
    raw_base = PathGuard.get_raw_path("daily")
    raw_files = sorted(raw_base.glob("**/data.parquet"))
    start_date = TARGET_DT - timedelta(days=90)
    dfs = []
    for f in raw_files:
        parts = f.parts
        year_val = month_val = None
        for p in parts:
            if p.startswith("year="): year_val = int(p.split("=")[1])
            if p.startswith("month="): month_val = int(p.split("=")[1])
        if year_val is None or month_val is None:
            continue
        file_date = date(year_val, month_val, 1)
        if file_date >= date(start_date.year, start_date.month, 1):
            try:
                dfs.append(pl.read_parquet(str(f), columns=["symbol", "date", "close"]))
            except Exception as e:
                logger.warning(f"Failed to read {f}: {e}")
    if not dfs:
        return pl.DataFrame()
    close_df = pl.concat(dfs, how="diagonal_relaxed")
    close_df = close_df.filter((pl.col("date") >= start_date) & (pl.col("date") <= TARGET_DT))
    return close_df


def load_name_map():
    map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
    if map_path.exists():
        df = pl.read_parquet(str(map_path))
        if "symbol" in df.columns and "name" in df.columns:
            return dict(df.select("symbol", "name").iter_rows())
    return {}


def load_top20_history_and_dates():
    """从top20_all.parquet加载完整历史和交易日历

    Returns:
        history: {symbol: set(date_str)} 每只股票历史上榜日期
        trading_dates: sorted list of all trading date strings in top20_all
    """
    history = {}
    trading_dates = set()
    if not ACOS21_DIR.exists():
        return history, []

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
                trading_dates.add(dt)
            logger.info(f"Loaded top20 history: {len(history)} symbols, {len(trading_dates)} dates")
        except Exception as e:
            logger.warning(f"Failed to load top20_all.parquet: {e}")

    return history, sorted(trading_dates)


def get_all_trading_dates():
    """获取CS数据中的全部交易日历"""
    cs_base = PathGuard.get_cs_path("daily")
    cs_files = sorted(cs_base.glob("**/data.parquet"))
    dfs = []
    for f in cs_files:
        parts = f.parts
        year_val = None
        for p in parts:
            if p.startswith("year="): year_val = int(p.split("=")[1])
        if year_val is None or year_val < TARGET_DT.year - 1:
            continue
        try:
            dfs.append(pl.read_parquet(str(f), columns=["date"]))
        except:
            pass
    if not dfs:
        return []
    all_dates = pl.concat(dfs, how="diagonal_relaxed").select("date").unique().sort("date")
    all_dates = all_dates.filter(pl.col("date") <= TARGET_DT)
    return [str(d) for d in all_dates.to_series().to_list()]


def compute_market_env(cs_df):
    """计算市场环境"""
    mkt = (
        cs_df.sort(["symbol", "date"])
        .with_columns((pl.col("close").pct_change().over("symbol")).alias("daily_ret"))
        .filter(pl.col("daily_ret").is_not_null())
        .group_by("date")
        .agg([(pl.col("daily_ret") > 0).sum().alias("advancing"), pl.len().alias("total")])
        .with_columns((pl.col("advancing") / pl.col("total") * 100).rolling_mean(5).alias("advance_pct_5d"))
        .sort("date")
        .with_columns(
            pl.when(pl.col("advance_pct_5d") > 60).then(pl.lit("strong"))
             .when(pl.col("advance_pct_5d") < 40).then(pl.lit("weak"))
             .otherwise(pl.lit("neutral")).alias("market_env")
        )
    )
    target = mkt.filter(pl.col("date") == TARGET_DT)
    if target.is_empty():
        return "neutral", 50.0
    env = target["market_env"][0]
    adv = target["advance_pct_5d"][0] or 50.0
    return env, adv


def score_factor_rank(day_data, weights):
    """因子加权排名评分"""
    avail = {f: w for f, w in weights.items() if f in day_data.columns}
    if not avail:
        return None
    rank_exprs = []
    w_list = []
    for f, w in avail.items():
        abs_w = abs(w)
        w_list.append(abs_w)
        if w < 0:
            rank_exprs.append((1.0 - pl.col(f).rank(method="average").cast(pl.Float64) / pl.len()) * abs_w)
        else:
            rank_exprs.append(pl.col(f).rank(method="average").cast(pl.Float64) / pl.len() * abs_w)
    total_w = sum(w_list)
    return pl.sum_horizontal(rank_exprs) / total_w


def score_event(day_events, event_weights, score_name):
    """事件驱动评分"""
    avail = {ev: w for ev, w in event_weights.items() if ev in day_events.columns}
    if not avail:
        return None
    score_exprs = [(pl.col(ev).fill_null(0.0) * w).alias(f"_s_{ev}") for ev, w in avail.items()]
    scored = day_events.with_columns(score_exprs)
    sc_cols = [c for c in scored.columns if c.startswith("_s_")]
    scored = scored.with_columns(pl.sum_horizontal(sc_cols).alias(score_name))
    return scored.select("symbol", pl.col(score_name))


def main():
    t0 = time.time()
    logger.info(f"=== ACOS 2.1 (Multi-Species) Prediction for {TARGET_DATE} ===")

    # Step 1: 加载CS数据
    cs_df = load_cs_data()
    if cs_df.is_empty():
        logger.error("No CS data!")
        return

    close_df = load_raw_close()
    if not close_df.is_empty():
        cs_df = cs_df.join(close_df, on=["symbol", "date"], how="left")
        del close_df; gc.collect()

    cs_df = cs_df.filter(pl.col("close").is_not_null()).sort(["symbol", "date"])

    # Step 2: 计算增强事件
    logger.info("Computing enhanced events...")
    from trainer.genome.enhanced_event_engine import EnhancedEventEngine
    event_wide = EnhancedEventEngine.compute_events(cs_df)
    if "code" in event_wide.columns and "symbol" not in event_wide.columns:
        event_wide = event_wide.rename({"code": "symbol"})
    ev_cols = [c for c in event_wide.columns if c not in ("date", "symbol")]
    event_wide = event_wide.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in ev_cols])

    # Step 3: 识别市场环境
    env, adv = compute_market_env(cs_df)
    species_weights = MARKET_SPECIES_WEIGHTS.get(env, MARKET_SPECIES_WEIGHTS["neutral"])
    logger.info(f"Market env: {env} (advance_pct={adv:.1f}%)")
    logger.info(f"Species weights: {species_weights}")

    # Step 4: 各物种独立评分
    day_cs = cs_df.filter(pl.col("date") == TARGET_DT)
    day_ev = event_wide.filter(pl.col("date") == TARGET_DT)
    if day_cs.is_empty():
        logger.error(f"No data for {TARGET_DT}!")
        return

    species_scores = {}

    # SP_HUNTER
    hunter_expr = score_factor_rank(day_cs, HUNTER_WEIGHTS)
    if hunter_expr is not None:
        species_scores["SP_HUNTER"] = day_cs.select("symbol", hunter_expr.alias("score"))

    # SP_BREAKOUT
    breakout_df = score_event(day_ev, BREAKOUT_EVENTS, "score")
    if breakout_df is not None:
        species_scores["SP_BREAKOUT"] = breakout_df

    # SP_REVERSAL
    reversal_df = score_event(day_ev, REVERSAL_EVENTS, "score")
    if reversal_df is not None:
        species_scores["SP_REVERSAL"] = reversal_df

    # SP_CITIZEN
    citizen_expr = score_factor_rank(day_cs, CITIZEN_WEIGHTS)
    if citizen_expr is not None:
        species_scores["SP_CITIZEN"] = day_cs.select("symbol", citizen_expr.alias("score"))

    if not species_scores:
        logger.error("No species scores!")
        return

    # Step 5: 归一化 + 加权融合
    merged = day_cs.select("symbol")
    for sid, sdf in species_scores.items():
        # 先重命名score列为物种专属列名，避免join冲突
        merged = merged.join(sdf.rename({"score": f"{sid}_score"}), on="symbol", how="left")

    # 归一化每个物种到0-1
    norm_cols = {}
    for sid in species_scores:
        col = f"{sid}_score"
        norm_col = f"{sid}_norm"
        norm_cols[sid] = norm_col
        if col in merged.columns:
            min_v = merged.select(pl.col(col).min()).item() or 0
            max_v = merged.select(pl.col(col).max()).item() or 1
            if max_v > min_v:
                merged = merged.with_columns(((pl.col(col) - min_v) / (max_v - min_v)).alias(norm_col))
            else:
                merged = merged.with_columns(pl.lit(0.5).alias(norm_col))

    # 加权融合
    fusion_parts = []
    for sid, weight in species_weights.items():
        norm_col = norm_cols.get(sid)
        if norm_col and norm_col in merged.columns:
            fusion_parts.append(pl.col(norm_col).fill_null(0.0) * weight)

    if fusion_parts:
        merged = merged.with_columns(pl.sum_horizontal(fusion_parts).alias("fusion_score"))
    else:
        first_col = f"{list(species_scores.keys())[0]}_score"
        merged = merged.with_columns(pl.col(first_col).alias("fusion_score"))

    # Step 6: 选Top20 + 每只股票的主导物种
    top20 = merged.sort("fusion_score", descending=True).head(20)
    symbols = top20["symbol"].to_list()
    scores = top20["fusion_score"].to_list()

    # 每只股票的主导物种 = 该股票在哪个物种中排名最高（哪个物种"发现"了它）
    # 用归一化得分（不加市场权重）判断，这样Breakout/Reversal事件突出的股票不会被Hunter淹没
    dominant_species = []
    for sym in symbols:
        best_sid = None
        best_norm = -1.0
        for sid in species_scores:
            norm_col = norm_cols.get(sid)
            if norm_col and norm_col in top20.columns:
                val = top20.filter(pl.col("symbol") == sym).select(pl.col(norm_col)).item()
                if (val or 0.0) > best_norm:
                    best_norm = val or 0.0
                    best_sid = sid
        dominant_species.append(best_sid or "SP_HUNTER")

    # Step 7: 计算上榜天数（基于完整历史）
    top20_history, history_dates = load_top20_history_and_dates()
    all_trading_dates = get_all_trading_dates()

    # 合并交易日历：top20_all中的日期 + CS中的日期
    combined_dates = sorted(set(all_trading_dates) | set(history_dates))
    # 只取TARGET_DT及之前的日期
    combined_dates = [d for d in combined_dates if d <= TARGET_STR]

    # 将当前日的top20加入历史
    for sym in symbols:
        if sym not in top20_history:
            top20_history[sym] = set()
        top20_history[sym].add(TARGET_STR)

    # 计算上榜天数
    is_new_list = []
    consecutive_list = []
    total_list = []
    for sym in symbols:
        hist = top20_history.get(sym, set())
        # 在最近20个交易日中统计
        recent_dates = combined_dates[-20:] if len(combined_dates) >= 20 else combined_dates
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

    # Step 8: 构建输出
    name_map = load_name_map()

    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "regime": [env] * len(symbols),
        "species_id": dominant_species,
        "species_name": [SPECIES_NAMES.get(s, s) for s in dominant_species],
        "contributing_species": [str(list(species_weights.keys()))] * len(symbols),
        "name": [name_map.get(s, "") for s in symbols],
        "is_new": is_new_list,
        "consecutive_days": consecutive_list,
        "total_days": total_list,
    })

    # Step 9: 保存
    output_dir = ACOS21_DIR / TARGET_DATE
    PathGuard.ensure_dir(output_dir)
    output_path = output_dir / "top20.parquet"
    PathGuard.write_parquet(top20_rows, output_path)

    logger.info(f"\n{'='*60}")
    logger.info(f"ACOS 2.1 Top20 for {TARGET_DATE} (Multi-Species):")
    logger.info(f"{'='*60}")
    logger.info(f"Market: {env} (advance={adv:.1f}%)")
    logger.info(f"Weights: {species_weights}")

    # 物种分布统计
    sp_counts = {}
    for s in dominant_species:
        sp_counts[s] = sp_counts.get(s, 0) + 1
    logger.info(f"Species distribution: {sp_counts}")

    for i, row in enumerate(top20_rows.iter_rows(named=True)):
        name = row.get("name", "")
        sym = row["symbol"]
        score = row["score"]
        cd = row["consecutive_days"]
        td = row["total_days"]
        sp = row["species_id"]
        new = "NEW" if row["is_new"] else ""
        logger.info(f"  {i+1:2d}. {sym} {name:8s} score={score:.4f} {sp} {cd}d/total{td}d {new}")

    logger.info(f"\nSaved to: {output_path}")
    logger.info(f"Total time: {time.time() - t0:.1f}s")

    # 更新top20_all.parquet
    top20_all_path = ACOS21_DIR / "top20_all.parquet"
    try:
        row_to_append = top20_rows.with_columns(pl.lit(TARGET_STR).alias("date"))
        if top20_all_path.exists():
            existing = pl.read_parquet(str(top20_all_path))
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
