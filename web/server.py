#!/usr/bin/env python3
"""
ACOS 2.1 Web Server — 完全解耦版

核心原则: 无论系统代码怎么修改，只要replay输出了标准文件，Web页面就能正常显示。
不import任何系统模块(core/engines/trainer等)，只读parquet文件。

数据源 (标准输出):
1. storage/predictions/top20_all.parquet       — 全量top20选股明细
2. storage/predictions/daily_summary.parquet   — 每日汇总(regime, alpha_ret等)
3. storage/predictions/species_registry.parquet — 物种定义
4. /home/falltree/tdxraw/daily/                — 通达信日线(收盘价+名称)
"""
import json
import logging
from pathlib import Path
from typing import Optional

import polars as pl
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger("acos_web")

PROJECT_ROOT = Path(__file__).parent.parent
PRED_DIR = PROJECT_ROOT / "storage" / "predictions"
RAW_DAILY_DIR = Path("/home/falltree/tdxraw/daily")
PORT = 50168

app = FastAPI(title="ACOS 2.1 量化选股系统", version="2.1.0")

_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

# ================================================================
# 缓存
# ================================================================
_cache = {
    "top20_all": None, "top20_mtime": 0,
    "daily_summary": None, "summary_mtime": 0,
    "species_registry": None, "species_mtime": 0,
    "name_map": None,
}


def _load_top20_all() -> pl.DataFrame:
    """加载全量top20明细"""
    path = PRED_DIR / "top20_all.parquet"
    if not path.exists():
        return pl.DataFrame()
    mtime = path.stat().st_mtime
    if _cache["top20_all"] is not None and mtime == _cache["top20_mtime"]:
        return _cache["top20_all"]
    try:
        df = pl.read_parquet(str(path))
        _cache["top20_all"] = df
        _cache["top20_mtime"] = mtime
        return df
    except Exception as e:
        logger.error(f"加载top20_all失败: {e}")
        return _cache["top20_all"] or pl.DataFrame()


def _load_daily_summary() -> pl.DataFrame:
    """加载每日汇总"""
    path = PRED_DIR / "daily_summary.parquet"
    if not path.exists():
        return pl.DataFrame()
    mtime = path.stat().st_mtime
    if _cache["daily_summary"] is not None and mtime == _cache["summary_mtime"]:
        return _cache["daily_summary"]
    try:
        df = pl.read_parquet(str(path))
        _cache["daily_summary"] = df
        _cache["summary_mtime"] = mtime
        return df
    except Exception as e:
        logger.error(f"加载daily_summary失败: {e}")
        return _cache["daily_summary"] or pl.DataFrame()


def _load_species_registry() -> pl.DataFrame:
    """加载物种注册表"""
    path = PRED_DIR / "species_registry.parquet"
    if not path.exists():
        return pl.DataFrame()
    mtime = path.stat().st_mtime
    if _cache["species_registry"] is not None and mtime == _cache["species_mtime"]:
        return _cache["species_registry"]
    try:
        df = pl.read_parquet(str(path))
        _cache["species_registry"] = df
        _cache["species_mtime"] = mtime
        return df
    except Exception as e:
        logger.error(f"加载species_registry失败: {e}")
        return _cache["species_registry"] or pl.DataFrame()


def _load_name_map() -> dict:
    """从通达信日线txt文件构建代码→名称映射"""
    if _cache["name_map"] is not None:
        return _cache["name_map"]

    name_map = {}
    if not RAW_DAILY_DIR.exists():
        return name_map

    prefix_map = {"6": "SH#", "9": "SH#", "0": "SZ#", "3": "SZ#", "4": "SZ#", "8": "BJ#", "2": "BJ#"}
    for f in RAW_DAILY_DIR.glob("*.txt"):
        try:
            fname = f.stem  # e.g. SH#688160
            code = fname.split("#")[-1] if "#" in fname else ""
            if not code:
                continue
            with open(str(f), 'r', encoding='gbk', errors='ignore') as fh:
                first_line = fh.readline().strip()
                # 格式: "688160 步科股份 日线 前复权"
                parts = first_line.split()
                if len(parts) >= 2:
                    name_map[code] = parts[1]
        except Exception:
            continue

    _cache["name_map"] = name_map
    return name_map


def _get_close_prices(symbols: list, target_date: str = None) -> dict:
    """从通达信日线获取收盘价"""
    if not symbols:
        return {}
    result = {}
    prefix_map = {"6": "SH#", "9": "SH#", "0": "SZ#", "3": "SZ#", "4": "SZ#", "8": "BJ#", "2": "BJ#"}
    for symbol in symbols:
        prefix = prefix_map.get(symbol[0], "SZ#")
        filepath = RAW_DAILY_DIR / f"{prefix}{symbol}.txt"
        if not filepath.exists():
            continue
        try:
            with open(str(filepath), 'r', encoding='gbk', errors='ignore') as f:
                lines = f.readlines()
            if len(lines) < 3:
                continue
            for line in reversed(lines):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.replace(',', ' ').split()
                if len(parts) < 5:
                    continue
                try:
                    close_price = float(parts[4])
                    line_date = parts[0].replace('/', '-')
                    if target_date:
                        if line_date == target_date:
                            result[symbol] = close_price
                            break
                    else:
                        result[symbol] = close_price
                        break
                except (ValueError, IndexError):
                    continue
        except Exception:
            continue
    return result


# ================================================================
# API Routes
# ================================================================
@app.get("/", response_class=HTMLResponse)
def index():
    template_path = Path(__file__).parent / "templates" / "index.html"
    if template_path.exists():
        with open(str(template_path), 'r', encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>ACOS 2.1</h1><p>模板未找到</p>")


@app.get("/api/available-dates")
def api_available_dates():
    """返回所有有数据的日期"""
    top20 = _load_top20_all()
    summary = _load_daily_summary()

    dates = set()
    if not top20.is_empty():
        for d in top20["date"].unique().to_list():
            dates.add(str(d))
    if not summary.is_empty():
        for d in summary["date"].unique().to_list():
            dates.add(str(d))

    return {"success": True, "dates": sorted(dates, reverse=True)}


@app.get("/api/top20/{date}")
def api_top20_date(date: str):
    """获取指定日期的top20选股"""
    top20 = _load_top20_all()
    summary = _load_daily_summary()
    name_map = _load_name_map()

    if top20.is_empty():
        return JSONResponse(status_code=404, content={
            "success": False, "error": "暂无Top20数据，请先运行replay"
        })

    # 标准化日期格式
    date_str = date if "-" in date else f"{date[:4]}-{date[4:6]}-{date[6:8]}"

    day_data = top20.filter(pl.col("date") == date_str)
    if day_data.is_empty():
        return JSONResponse(status_code=404, content={
            "success": False, "error": f"暂无 {date_str} 的Top20数据"
        })

    # 获取收盘价
    symbols = day_data["symbol"].to_list()
    latest_prices = _get_close_prices(symbols)
    pick_prices = _get_close_prices(symbols, date_str)

    # 获取当日regime
    regime = "sideways"
    alpha_ret = 0
    random_ret = 0
    if not summary.is_empty():
        day_summary = summary.filter(pl.col("date") == date_str)
        if not day_summary.is_empty():
            row = day_summary.row(0, named=True)
            regime = row.get("regime", "sideways")
            alpha_ret = row.get("alpha_ret", 0)
            random_ret = row.get("random_ret", 0)

    # 构建返回数据
    data = []
    for row in day_data.sort("rank").iter_rows(named=True):
        sym = row.get("symbol", "")
        pick_close = pick_prices.get(sym)
        latest_close = latest_prices.get(sym)
        change_pct = None
        if pick_close and latest_close and pick_close > 0:
            change_pct = round((latest_close - pick_close) / pick_close * 100, 2)

        data.append({
            "rank": row.get("rank", 0),
            "symbol": sym,
            "name": name_map.get(sym, ""),
            "score": round(float(row.get("score", 0)), 6),
            "species": row.get("species_id", regime),
            "species_display_name": _regime_display_name(row.get("species_id", regime)),
            "pick_close": pick_close,
            "latest_close": latest_close,
            "change_pct": change_pct,
            "fwd_ret_1d": round(float(row.get("fwd_ret_1d", 0)) * 100, 2) if row.get("fwd_ret_1d") is not None else None,
        })

    # 市场快照
    snapshot = {
        "market_regime": regime,
        "risk_appetite": _risk_from_regime(regime),
        "alpha_ret": alpha_ret,
        "random_ret": random_ret,
        "n_species": 5,
        "n_active": 1,
    }

    return {
        "success": True,
        "date": date_str,
        "data": data,
        "snapshot": snapshot,
    }


@app.get("/api/top20/latest")
def api_top20_latest():
    """获取最新日期的top20"""
    top20 = _load_top20_all()
    if top20.is_empty():
        return JSONResponse(status_code=404, content={
            "success": False, "error": "暂无Top20数据，请先运行replay"
        })
    dates = sorted(top20["date"].unique().to_list(), reverse=True)
    if not dates:
        return JSONResponse(status_code=404, content={
            "success": False, "error": "暂无Top20数据"
        })
    return api_top20_date(dates[0])


@app.get("/api/daily-summary")
def api_daily_summary():
    """获取每日汇总数据(收益曲线)"""
    summary = _load_daily_summary()
    if summary.is_empty():
        return {"success": True, "data": []}

    rows = summary.sort("date").select([
        "date", "regime", "alpha_ret", "random_ret", "diff"
    ]).to_dicts()

    # 计算累计收益
    cum_alpha = 1.0
    cum_random = 1.0
    for row in rows:
        cum_alpha *= (1 + (row.get("alpha_ret") or 0) / 100)
        cum_random *= (1 + (row.get("random_ret") or 0) / 100)
        row["cum_alpha"] = round(cum_alpha, 4)
        row["cum_random"] = round(cum_random, 4)

    return {"success": True, "data": rows}


@app.get("/api/species/status")
def api_species_status():
    """获取物种状态"""
    sp_df = _load_species_registry()
    if sp_df.is_empty():
        return JSONResponse(status_code=404, content={
            "success": False, "error": "暂无物种数据，请先运行replay"
        })

    species = []
    for row in sp_df.iter_rows(named=True):
        regime = row.get("regime", "all")
        species.append({
            "species_id": row.get("species_id", ""),
            "display_name": _regime_display_name(row.get("species_id", "")),
            "regime": regime,
            "n_events": row.get("n_events", 0),
            "n_singles": row.get("n_singles", 0),
            "n_combos": row.get("n_combos", 0),
            "mean_ic": row.get("mean_ic", 0),
            "top_events": row.get("top_events", ""),
        })

    return {"success": True, "species": species}


@app.get("/api/species/{species_id}")
def api_species_detail(species_id: str):
    """获取物种详情"""
    sp_df = _load_species_registry()
    if sp_df.is_empty():
        return JSONResponse(status_code=404, content={
            "success": False, "error": "暂无物种数据"
        })

    row_data = sp_df.filter(pl.col("species_id") == species_id)
    if row_data.is_empty():
        return JSONResponse(status_code=404, content={
            "success": False, "error": f"物种 {species_id} 不存在"
        })

    row = row_data.row(0, named=True)
    event_ic_map = {}
    try:
        event_ic_map = json.loads(row.get("event_ic_map", "{}"))
    except Exception:
        pass

    combo_members = {}
    try:
        combo_members = json.loads(row.get("combo_members", "{}"))
    except Exception:
        pass

    return {
        "success": True,
        "data": {
            "species_id": row.get("species_id", ""),
            "display_name": _regime_display_name(row.get("species_id", "")),
            "regime": row.get("regime", "all"),
            "n_events": row.get("n_events", 0),
            "n_singles": row.get("n_singles", 0),
            "n_combos": row.get("n_combos", 0),
            "mean_ic": row.get("mean_ic", 0),
            "event_ic_map": event_ic_map,
            "combo_members": combo_members,
            "top_events": row.get("top_events", ""),
        }
    }


@app.get("/api/regime/{date}")
def api_regime(date: str):
    """获取指定日期的市场状态"""
    summary = _load_daily_summary()
    date_str = date if "-" in date else f"{date[:4]}-{date[4:6]}-{date[6:8]}"

    if not summary.is_empty():
        day = summary.filter(pl.col("date") == date_str)
        if not day.is_empty():
            row = day.row(0, named=True)
            regime = row.get("regime", "sideways")
            return {
                "success": True,
                "date": date_str,
                "data": {
                    "dominant_regime": regime,
                    "risk_appetite": _risk_from_regime(regime),
                    "alpha_ret": row.get("alpha_ret", 0),
                    "random_ret": row.get("random_ret", 0),
                    "diff": row.get("diff", 0),
                }
            }

    return {"success": True, "date": date_str, "data": {
        "dominant_regime": "sideways", "risk_appetite": "neutral"
    }}


@app.get("/api/dashboard")
def api_dashboard():
    """仪表盘数据"""
    summary = _load_daily_summary()
    top20 = _load_top20_all()

    latest_date = None
    current_regime = "sideways"
    total_days = 0
    mean_alpha = 0
    mean_diff = 0
    win_rate = 0

    if not summary.is_empty():
        dates = sorted(summary["date"].unique().to_list(), reverse=True)
        if dates:
            latest_date = dates[0]
            last_row = summary.filter(pl.col("date") == latest_date).row(0, named=True)
            current_regime = last_row.get("regime", "sideways")
        total_days = summary.height
        mean_alpha = round(float(summary["alpha_ret"].mean()), 4)
        mean_diff = round(float(summary["diff"].mean()), 4)
        win_rate = round(float((summary["diff"] > 0).mean()) * 100, 1)

    return {
        "success": True,
        "data": {
            "latest_date": latest_date,
            "current_regime": current_regime,
            "total_days": total_days,
            "mean_alpha": mean_alpha,
            "mean_diff": mean_diff,
            "win_rate": win_rate,
            "n_dates_with_top20": top20["date"].n_unique() if not top20.is_empty() else 0,
        }
    }


# ================================================================
# Helpers
# ================================================================
def _regime_display_name(species_id: str) -> str:
    """物种ID→可读名称"""
    name_map = {
        "SP_BULL": "牛市猎手",
        "SP_BEAR": "熊市守护",
        "SP_SIDEWAYS": "震荡适应",
        "SP_VOLATILE": "波动收割",
        "SP_UNIVERSAL": "通用物种",
        "SP_FALLBACK": "回退物种",
        "bull": "牛市猎手",
        "bear": "熊市守护",
        "sideways": "震荡适应",
        "volatile": "波动收割",
    }
    return name_map.get(species_id, species_id)


def _risk_from_regime(regime: str) -> str:
    if regime in ("bull", "momentum"):
        return "risk_on"
    elif regime in ("bear", "crisis"):
        return "risk_off"
    return "neutral"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
