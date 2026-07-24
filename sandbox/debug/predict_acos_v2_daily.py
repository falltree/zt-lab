"""ACOS v2 单日预测脚本 — Hunter因子加权排名（强势突破选股）

用法: python3 sandbox/debug/predict_acos_v2_daily.py [YYYYMMDD]
默认: 最新交易日

选股逻辑：
  Hunter因子加权排名评分 = Σ(rank/len × weight) / Σ(|weight|)
  与CivilizationRuntime._generate_species_scores的Hunter因子评分一致

因子权重（经过replay验证）：
  ub:2.5, bb:2.0, band_width:1.0, dif:0.5, macd:1.5, rsi1:1.2,
  k:1.3, j:2.5, cci:3.0, adx:1.0
"""
import sys
import gc
import time
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("predict_acos_v2_daily", "trainhub")

# ============================================================
# Hunter因子权重（与replay_acos_v2_final.py一致）
# ============================================================

HUNTER_WEIGHTS = {
    "ub": 2.5, "bb": 2.0, "band_width": 1.0,
    "dif": 0.5, "macd": 1.5, "rsi1": 1.2,
    "k": 1.3, "j": 2.5, "cci": 3.0, "adx": 1.0,
}

# ============================================================
# 配置
# ============================================================
PRED_DIR = Path(PROJECT_ROOT) / "storage" / "predictions"
CIV_DIR = PRED_DIR / "civilization"
TARGET_DATE = sys.argv[1] if len(sys.argv) > 1 else None
if TARGET_DATE is None:
    TARGET_DATE = date.today().strftime("%Y%m%d")
TARGET_DT = date(int(TARGET_DATE[:4]), int(TARGET_DATE[4:6]), int(TARGET_DATE[6:8]))
TARGET_STR = f"{TARGET_DT.year}-{TARGET_DT.month:02d}-{TARGET_DT.day:02d}"


def load_name_map():
    map_path = PathGuard.get_meta_path() / "symbol_name_map.parquet"
    if map_path.exists():
        df = pl.read_parquet(str(map_path))
        if "symbol" in df.columns and "name" in df.columns:
            return dict(df.select("symbol", "name").iter_rows())
    return {}


def load_top20_history():
    """从civilization目录加载历史上榜数据"""
    history = {}
    trading_dates = set()
    if not CIV_DIR.exists():
        return history, []

    # 扫描所有日期目录
    for d in sorted(CIV_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith("20") or len(d.name) != 8:
            continue
        top20_path = d / "top20.parquet"
        if not top20_path.exists():
            continue
        try:
            df = pl.read_parquet(str(top20_path), columns=["symbol"])
            date_str = d.name
            trading_dates.add(date_str)
            for sym in df["symbol"].to_list():
                if sym not in history:
                    history[sym] = set()
                history[sym].add(date_str)
        except:
            pass

    logger.info(f"Loaded civilization history: {len(history)} symbols, {len(trading_dates)} dates")
    return history, sorted(trading_dates)


def main():
    t0 = time.time()
    logger.info(f"=== ACOS v2 (Hunter) Prediction for {TARGET_DATE} ===")

    # Step 1: 使用CivilizationRuntime加载CS数据
    from trainer.civilization.civilization_runtime import CivilizationRuntime

    cs_df = CivilizationRuntime._load_latest_cs(TARGET_DATE)
    if cs_df is None or cs_df.is_empty():
        logger.error("No CS data!")
        return

    cs_df = CivilizationRuntime._filter_by_universe(cs_df, TARGET_DATE)
    cs_df = CivilizationRuntime._merge_critical_event_factors(cs_df, TARGET_DATE)

    logger.info(f"CS data after universe filter: {cs_df.height} stocks")

    # Step 2: Hunter因子加权排名评分
    available_factor_cols = [c for c in cs_df.columns if c not in {
        "date", "symbol", "name", "close", "open", "high", "low",
        "volume", "amount", "return", "returns",
    }]

    avail = {f: w for f, w in HUNTER_WEIGHTS.items() if f in available_factor_cols}
    if not avail:
        logger.error("No Hunter factors available!")
        return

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
    avg_rank = pl.sum_horizontal(rank_exprs) / total_w

    select_exprs = [pl.col("symbol")]
    if "name" in cs_df.columns:
        select_exprs.append(pl.col("name"))
    select_exprs.append(avg_rank.alias("score"))

    scored = cs_df.select(select_exprs).sort("score", descending=True)
    top20 = scored.head(20)

    if "name" not in top20.columns:
        name_map = load_name_map()
        top20 = top20.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )

    symbols = top20["symbol"].to_list()
    scores = top20["score"].to_list()

    # Step 3: 计算上榜天数
    top20_history, history_dates = load_top20_history()

    # 将当前日加入历史
    for sym in symbols:
        if sym not in top20_history:
            top20_history[sym] = set()
        top20_history[sym].add(TARGET_DATE)

    all_dates = sorted(set(history_dates) | {TARGET_DATE})
    recent_dates = [d for d in all_dates if d <= TARGET_DATE][-20:]

    is_new_list = []
    consecutive_list = []
    total_list = []

    for sym in symbols:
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

    # Step 4: 构建输出
    top20_rows = pl.DataFrame({
        "symbol": symbols,
        "name": top20["name"].to_list() if "name" in top20.columns else [""] * len(symbols),
        "score": scores,
        "rank": list(range(1, len(symbols) + 1)),
        "species_id": ["SP_HUNTER"] * len(symbols),
        "species_name": ["强势突破"] * len(symbols),
        "contributing_species": ["SP_HUNTER"] * len(symbols),
        "consecutive_days": consecutive_list,
        "total_days": total_list,
        "is_new": is_new_list,
    })

    # Step 5: 保存
    output_dir = CIV_DIR / TARGET_DATE
    PathGuard.ensure_dir(output_dir)
    output_path = output_dir / "top20.parquet"
    PathGuard.write_parquet(top20_rows, output_path)

    # 也保存到latest
    latest_path = PathGuard.get_predictions_path("latest", "top20.parquet")
    PathGuard.write_parquet(top20_rows, latest_path)

    logger.info(f"\n{'='*60}")
    logger.info(f"ACOS v2 Top20 for {TARGET_DATE} (Hunter):")
    logger.info(f"{'='*60}")

    for i, row in enumerate(top20_rows.iter_rows(named=True)):
        name = row.get("name", "")
        sym = row["symbol"]
        score = row["score"]
        cd = row["consecutive_days"]
        td = row["total_days"]
        new = "NEW" if row["is_new"] else ""
        logger.info(f"  {i+1:2d}. {sym} {name:8s} score={score:.4f} {cd}d/total{td}d {new}")

    logger.info(f"\nSaved to: {output_path}")
    logger.info(f"Total time: {time.time() - t0:.1f}s")

    # 更新top20_all.parquet
    top20_all_path = CIV_DIR / "top20_all.parquet"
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
