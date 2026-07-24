"""data_loader - Streamlit数据加载器（系统代码零依赖版）

设计原则:
  - 零系统代码依赖: 不import任何core/engines/trainer模块
  - 只依赖polars + 标准库 + streamlit
  - 所有路径基于项目根目录硬编码，与storage/目录结构一致
  - 只要storage/下有标准parquet文件，页面就能正常显示
  - 系统代码修改不会影响web页面
"""
import json
import os
import time
from datetime import date, datetime, timedelta
from typing import Optional

import polars as pl


# ===================================================================
# 路径常量 — 与storage/目录结构一致，不依赖PathGuard
# ===================================================================
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_STORAGE = os.path.join(_PROJECT_ROOT, "storage")
_SANDBOX = os.path.join(_PROJECT_ROOT, "sandbox")

# 路径映射: 与PathGuard完全一致，但零依赖
PATHS = {
    "cs_daily": os.path.join(_STORAGE, "cs", "daily"),
    "cs_min60": os.path.join(_STORAGE, "cs", "min60"),
    "predictions": os.path.join(_STORAGE, "predictions"),
    "meta": os.path.join(_STORAGE, "meta"),
    "species": os.path.join(_STORAGE, "species"),
    "genome": os.path.join(_STORAGE, "genome"),
    "embryo": os.path.join(_STORAGE, "embryo"),
    "niche": os.path.join(_STORAGE, "niche"),
    "civilization": os.path.join(_STORAGE, "civilization"),
    "reality": os.path.join(_STORAGE, "reality"),
    "events_single": os.path.join(_STORAGE, "events", "single"),
    "events_combo": os.path.join(_STORAGE, "events", "combo"),
    "market_state": os.path.join(_STORAGE, "market_state", "daily"),
    "raw_daily": "/home/falltree/tdxraw/daily",
    "vanguard_top20": os.path.join(_SANDBOX, "experiments", "vanguard_top20.parquet"),
    "v4_top20": os.path.join(_SANDBOX, "experiments", "hunter_v4_top20.parquet"),
    "v8_top20": os.path.join(_SANDBOX, "experiments", "hunter_v8_top20.parquet"),
    "range_v11_top20": os.path.join(_SANDBOX, "experiments", "range_v11_top20.parquet"),
    "cross_mp_top20": os.path.join(_SANDBOX, "experiments", "cross_mp_top20.parquet"),
    "reversal_top20": os.path.join(_SANDBOX, "experiments", "reversal_top20.parquet"),
}


def _safe_read_parquet(path: str) -> Optional[pl.DataFrame]:
    """安全读取parquet文件，任何异常返回None"""
    if not os.path.exists(path):
        return None
    try:
        return pl.read_parquet(path)
    except Exception:
        return None


# ===================================================================
# Top20 预测数据
# ===================================================================

def _load_trading_days() -> set[str]:
    """从CS daily数据加载所有交易日"""
    cs_base = PATHS["cs_daily"]
    if not os.path.exists(cs_base) or not os.path.isdir(cs_base):
        return set()

    trading_days = set()
    year_dirs = sorted([d for d in os.listdir(cs_base) if d.startswith("year=")])
    # 扫描全部年份，确保历史top20数据在日历上可见
    for yd in year_dirs:
        year_path = os.path.join(cs_base, yd)
        if not os.path.isdir(year_path):
            continue
        for md in os.listdir(year_path):
            if not md.startswith("month="):
                continue
            month_path = os.path.join(year_path, md)
            if not os.path.isdir(month_path):
                continue
            for f in os.listdir(month_path):
                if f.endswith(".parquet"):
                    try:
                        df = pl.read_parquet(os.path.join(month_path, f), columns=["date"])
                        for d in df["date"].unique().to_list():
                            trading_days.add(str(d)[:10])
                    except Exception:
                        pass
    return trading_days


def load_trading_days_from_cs() -> set[str]:
    """公开接口：从CS daily数据加载所有交易日"""
    return _load_trading_days()


def load_available_dates(source: str = "civilization") -> list[str]:
    """加载所有有预测数据的日期列表（降序）

    Args:
        source: "civilization" / "acos21" / "vanguard" / "v4" / "v8"，决定从哪个子目录读取
    """
    dates = set()
    pred_base = PATHS["predictions"]

    # 单文件 parquet 数据源（vanguard / v4 / v8）
    single_file_sources = {
        "vanguard": PATHS["vanguard_top20"],
        "v4": PATHS["v4_top20"],
        "v8": PATHS["v8_top20"],
        "cross_mp": PATHS["cross_mp_top20"],
        "reversal": PATHS["reversal_top20"],
    }
    if source in single_file_sources:
        path = single_file_sources[source]
        if os.path.exists(path):
            try:
                df = pl.read_parquet(path, columns=["date"])
                for d in df["date"].unique().to_list():
                    ds = str(d)[:10]
                    if "-" in ds:
                        dates.add(ds)
            except Exception:
                pass
        return sorted(dates, reverse=True)

    # 按source确定子目录
    if source == "acos21":
        sub_dir = os.path.join(pred_base, "acos21")
    else:
        sub_dir = os.path.join(pred_base, "civilization")

    # 1. 从子目录的YYYYMMDD/top20.parquet获取
    if os.path.exists(sub_dir):
        for entry in os.listdir(sub_dir):
            entry_path = os.path.join(sub_dir, entry)
            if os.path.isdir(entry_path):
                if len(entry) == 8 and entry.isdigit():
                    top20_path = os.path.join(entry_path, "top20.parquet")
                    if os.path.isfile(top20_path):
                        dates.add(f"{entry[:4]}-{entry[4:6]}-{entry[6:8]}")

    # 2. 兼容：旧格式 storage/predictions/YYYYMMDD/top20.parquet (仅civilization)
    if source == "civilization":
        if os.path.exists(pred_base):
            for entry in os.listdir(pred_base):
                entry_path = os.path.join(pred_base, entry)
                if os.path.isdir(entry_path):
                    if len(entry) == 8 and entry.isdigit():
                        top20_path = os.path.join(entry_path, "top20.parquet")
                        if os.path.isfile(top20_path):
                            dates.add(f"{entry[:4]}-{entry[4:6]}-{entry[6:8]}")

    # 3. 从 top20_all.parquet 获取 (acos21 replay输出)
    if source == "acos21":
        top20_all_path = os.path.join(pred_base, "acos21", "top20_all.parquet")
        if not os.path.exists(top20_all_path):
            top20_all_path = os.path.join(pred_base, "top20_all.parquet")
        if os.path.exists(top20_all_path):
            try:
                df = pl.read_parquet(top20_all_path, columns=["date"])
                for d in df["date"].unique().to_list():
                    ds = str(d)[:10]
                    if "-" in ds:
                        dates.add(ds)
            except Exception:
                pass

    # 4. 从 daily_summary.parquet 获取
    if source == "acos21":
        summary_path = os.path.join(pred_base, "acos21", "daily_summary.parquet")
        if not os.path.exists(summary_path):
            summary_path = os.path.join(pred_base, "daily_summary.parquet")
        if os.path.exists(summary_path):
            try:
                df = pl.read_parquet(summary_path, columns=["date"])
                for d in df["date"].unique().to_list():
                    ds = str(d)[:10]
                    if "-" in ds:
                        dates.add(ds)
            except Exception:
                pass

    return sorted(dates, reverse=True)


def load_top20(date_str: str, source: str = "civilization") -> Optional[pl.DataFrame]:
    """加载指定日期的Top20数据

    Args:
        date_str: 日期字符串 YYYY-MM-DD
        source: "civilization" / "acos21" / "vanguard" / "v4" / "v8"
    """
    date_compact = date_str.replace("-", "")
    pred_base = PATHS["predictions"]

    df = None

    # 单文件 parquet 数据源（vanguard / v4 / v8），按日期过滤
    single_file_sources = {
        "vanguard": PATHS["vanguard_top20"],
        "v4": PATHS["v4_top20"],
        "v8": PATHS["v8_top20"],
        "cross_mp": PATHS["cross_mp_top20"],
        "reversal": PATHS["reversal_top20"],
    }
    if source in single_file_sources:
        path = single_file_sources[source]
        if os.path.exists(path):
            try:
                all_df = pl.read_parquet(path)
                if "date" in all_df.columns:
                    date_col = all_df["date"]
                    if date_col.dtype == pl.Date:
                        target_d = date.fromisoformat(date_str)
                        df = all_df.filter(pl.col("date") == target_d)
                    elif date_col.dtype == pl.Datetime:
                        target_d = date.fromisoformat(date_str)
                        df = all_df.filter(pl.col("date").cast(pl.Date) == target_d)
                    else:
                        df = all_df.filter(pl.col("date").cast(pl.Utf8).str.slice(0, 10) == date_str)
                    if df.is_empty():
                        df = None
                    elif "rank" in df.columns:
                        # 只取 rank <= 20 的股票
                        df = df.filter(pl.col("rank") <= 20)
                        if df.is_empty():
                            df = None
            except Exception:
                df = None
        # 名称修正（与主流程一致）
        if df is not None and "symbol" in df.columns and "name" in df.columns:
            try:
                from engines.universe.symbol_name_map import SymbolNameMap
                name_map = SymbolNameMap.get_name_map()
                if name_map:
                    current_names = df["name"].to_list()
                    symbols = df["symbol"].to_list()
                    updated = [name_map.get(s, n) for s, n in zip(symbols, current_names)]
                    df = df.with_columns(pl.Series("name", updated))
            except Exception:
                pass
        return df

    # 按source确定子目录
    if source == "acos21":
        sub_dir = os.path.join(pred_base, "acos21")
    else:
        sub_dir = os.path.join(pred_base, "civilization")

    # 1. 子目录格式: storage/predictions/{source}/YYYYMMDD/top20.parquet
    dir_path = os.path.join(sub_dir, date_compact)
    if os.path.isdir(dir_path):
        for f in ["top20.parquet", "top20_latest.parquet"]:
            fp = os.path.join(dir_path, f)
            if os.path.exists(fp):
                df = pl.read_parquet(fp)
                break

    # 2. 兼容旧格式: storage/predictions/YYYYMMDD/top20.parquet (仅civilization)
    if df is None and source == "civilization":
        dir_path = os.path.join(pred_base, date_compact)
        if os.path.isdir(dir_path):
            for f in ["top20.parquet", "top20_latest.parquet"]:
                fp = os.path.join(dir_path, f)
                if os.path.exists(fp):
                    df = pl.read_parquet(fp)
                    break

    # 3. 精确日期文件
    if df is None:
        exact_file = os.path.join(sub_dir, f"top20_{date_compact}.parquet")
        if os.path.exists(exact_file):
            df = pl.read_parquet(exact_file)

    # 4. 带时间戳的文件（取最新的）
    if df is None and os.path.exists(sub_dir):
        candidates = []
        for f in os.listdir(sub_dir):
            if f.startswith(f"top20_{date_compact}_") and f.endswith(".parquet"):
                candidates.append(f)
        if candidates:
            latest = sorted(candidates)[-1]
            df = pl.read_parquet(os.path.join(sub_dir, latest))

    # 修正名称：用最新的SymbolNameMap替换
    if df is not None and "symbol" in df.columns and "name" in df.columns:
        try:
            from engines.universe.symbol_name_map import SymbolNameMap
            name_map = SymbolNameMap.get_name_map()
            if name_map:
                current_names = df["name"].to_list()
                symbols = df["symbol"].to_list()
                updated = [name_map.get(s, n) for s, n in zip(symbols, current_names)]
                df = df.with_columns(pl.Series("name", updated))
        except Exception:
            pass

    return df


def _rebuild_top20_from_log(date_str: str) -> Optional[pl.DataFrame]:
    """从prediction_log和CS数据重建Top20"""
    log_path = os.path.join(PATHS["civilization"], "prediction_log.parquet")
    log_df = _safe_read_parquet(log_path)
    if log_df is None or log_df.is_empty():
        return None

    try:
        row = log_df.filter(pl.col("date") == date_str)
        if row.is_empty():
            return None

        codes = row["top_n_codes"][0]
        if isinstance(codes, str):
            codes = json.loads(codes)

        if not codes:
            return None

        # 从CS数据获取名称和收盘价
        cs_base = PATHS["cs_daily"]
        if not os.path.exists(cs_base):
            return None

        codes_top20 = codes[:20]

        # 尝试多个日期获取CS数据
        parts = date_str.split("-")
        d = date(int(parts[0]), int(parts[1]), int(parts[2]))
        target_dates = [d - timedelta(days=offset) for offset in range(5)]

        cs_date = None
        used_date = None

        for td in target_dates:
            year, month = td.year, td.month
            month_dir = os.path.join(cs_base, f"year={year}", f"month={month:02d}")
            if not os.path.isdir(month_dir):
                continue
            for f in os.listdir(month_dir):
                if f.endswith(".parquet"):
                    fp = os.path.join(month_dir, f)
                    df = pl.read_parquet(fp)
                    if "date" not in df.columns:
                        continue
                    if df["date"].dtype in (pl.Date, pl.Datetime):
                        dated = df.filter(pl.col("date") == td)
                    else:
                        dated = df.filter(pl.col("date") == str(td))
                    if not dated.is_empty():
                        cs_date = dated
                        used_date = td
                        break
            if cs_date is not None:
                break

        if cs_date is None or cs_date.is_empty():
            return None

        symbol_col = "symbol" if "symbol" in cs_date.columns else "code"
        selected = cs_date.filter(pl.col(symbol_col).is_in(codes_top20))

        if selected.is_empty():
            return None

        name_map = _load_symbol_name_map()
        close_map = _load_raw_close_for_date(used_date, codes_top20)

        result_rows = []
        for i, code in enumerate(codes_top20):
            name = name_map.get(code, "")
            close = close_map.get(code)
            result_rows.append({
                "rank": i + 1,
                "symbol": code,
                "name": name,
                "score": 0.0,
                "pick_close": close,
            })

        result = pl.DataFrame(result_rows, schema={
            "rank": pl.Int64, "symbol": pl.Utf8, "name": pl.Utf8,
            "score": pl.Float64, "pick_close": pl.Float64,
        })

        # 添加元数据
        niche_sig = str(row["niche_signature"][0]) if "niche_signature" in row.columns else "unknown"
        regime = str(row["market_regime"][0]) if "market_regime" in row.columns else "unknown"
        alloc_str = row["strategy_allocation"][0] if "strategy_allocation" in row.columns else "{}"
        n_species = 0
        if isinstance(alloc_str, str):
            alloc_dict = json.loads(alloc_str)
            n_species = len(alloc_dict)

        strategy = "balanced"
        risk = "neutral"
        if isinstance(alloc_str, str):
            alloc_dict = json.loads(alloc_str)
            if alloc_dict:
                max_strategy = max(alloc_dict, key=alloc_dict.get)
                if max_strategy in ("Guardian", "SP_001", "SP_REVERSAL"):
                    strategy = "defensive"
                    risk = "risk_off"
                elif max_strategy in ("Hunter", "SP_002", "SP_HUNTER", "SP_BREAKOUT"):
                    strategy = "aggressive"
                    risk = "risk_on"
                elif max_strategy in ("Citizen", "SP_003", "SP_CITIZEN"):
                    strategy = "stable"
                    risk = "neutral"

        species_weights_str = row["species_weights"][0] if "species_weights" in row.columns else "{}"
        species_weights = json.loads(species_weights_str) if isinstance(species_weights_str, str) else {}
        species_names = {}
        sp_df = _safe_read_parquet(os.path.join(PATHS["species"], "species_registry.parquet"))
        if sp_df is not None and not sp_df.is_empty():
            for sp_row in sp_df.iter_rows(named=True):
                sid = sp_row["species_id"]
                sp_name = sp_row.get("species_name", sid)
                species_names[sid] = sp_name

        species_list = list(species_weights.keys())
        species_name_list = [species_names.get(sid, sid) for sid in species_list]
        sp_assignments = []
        for i in range(result.height):
            sp_idx = i % len(species_list) if species_list else 0
            sp_assignments.append(species_name_list[sp_idx] if species_list else "-")

        result = result.with_columns([
            pl.Series("species_name", sp_assignments),
            pl.lit(regime).alias("market_regime"),
            pl.lit(risk).alias("risk_appetite"),
            pl.lit(strategy).alias("strategy"),
            pl.lit(n_species).alias("n_species"),
            pl.lit(niche_sig).alias("niche_signature"),
        ])

        return result
    except Exception:
        return None


def _load_symbol_name_map() -> dict[str, str]:
    """加载symbol→name映射"""
    path = os.path.join(PATHS["meta"], "symbol_name_map.parquet")
    df = _safe_read_parquet(path)
    if df is not None and "symbol" in df.columns and "name" in df.columns:
        return dict(df.select("symbol", "name").iter_rows())
    return {}


def _load_raw_close_for_date(target_date, symbols: list[str]) -> dict[str, float]:
    """从raw daily数据获取指定日期的收盘价"""
    result = {}
    raw_dir = PATHS["raw_daily"]
    if not os.path.exists(raw_dir):
        return result

    date_str_dash = target_date.strftime("%Y-%m-%d")
    symbol_set = set(symbols)

    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        code_part = fname.split("#")[1].replace(".txt", "") if "#" in fname else ""
        if code_part not in symbol_set:
            continue

        fp = os.path.join(raw_dir, fname)
        try:
            with open(fp, "r", encoding="gbk") as f:
                lines = f.readlines()
            for line in lines[2:]:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    parts = line.split(",")
                if len(parts) >= 5:
                    line_date = parts[0].replace("/", "-")
                    if line_date == date_str_dash:
                        try:
                            result[code_part] = float(parts[4])
                        except (ValueError, IndexError):
                            pass
                        break
        except Exception:
            continue

    return result


def load_latest_closes(symbols: list[str]) -> dict[str, float]:
    """加载最新收盘价 — 从raw daily数据获取"""
    result = {}
    raw_dir = PATHS["raw_daily"]
    if not os.path.exists(raw_dir):
        return result

    symbol_set = set(symbols)
    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        code_part = fname.split("#")[1].replace(".txt", "") if "#" in fname else ""
        if code_part not in symbol_set:
            continue

        fp = os.path.join(raw_dir, fname)
        try:
            with open(fp, "r", encoding="gbk") as f:
                lines = f.readlines()
            last_line = None
            for line in reversed(lines):
                line = line.strip()
                if line and not line.startswith("#") and "/" in line:
                    last_line = line
                    break
            if last_line:
                parts = last_line.split("\t")
                if len(parts) < 5:
                    parts = last_line.split(",")
                if len(parts) >= 5:
                    try:
                        result[code_part] = float(parts[4])
                    except (ValueError, IndexError):
                        pass
        except Exception:
            continue

    return result


def load_closes_on_date(date_str: str, symbols: list[str]) -> dict[str, float]:
    """加载指定日期收盘价 — 从raw daily数据获取"""
    result = {}
    raw_dir = PATHS["raw_daily"]
    if not os.path.exists(raw_dir):
        return result

    date_str_dash = date_str.replace("/", "-")
    symbol_set = set(symbols)

    for fname in os.listdir(raw_dir):
        if not fname.endswith(".txt"):
            continue
        code_part = fname.split("#")[1].replace(".txt", "") if "#" in fname else ""
        if code_part not in symbol_set:
            continue

        fp = os.path.join(raw_dir, fname)
        try:
            with open(fp, "r", encoding="gbk") as f:
                lines = f.readlines()
            for line in lines[2:]:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 5:
                    parts = line.split(",")
                if len(parts) >= 5:
                    line_date = parts[0].replace("/", "-")
                    if line_date == date_str_dash:
                        try:
                            result[code_part] = float(parts[4])
                        except (ValueError, IndexError):
                            pass
                        break
        except Exception:
            continue

    return result


# ===================================================================
# 文明数据
# ===================================================================

def load_species_registry(source: str = "civilization") -> pl.DataFrame:
    """加载物种注册表

    Args:
        source: "civilization" → 从species/读取, "acos21" → 从predictions/acos21/读取
                 "vanguard" → 返回内置 Vanguard 物种信息
                 "v4" / "v8" → 返回内置实验物种信息
    """
    if source == "vanguard":
        # Vanguard 单物种 — 返回最小注册表
        return pl.DataFrame({
            "species_id": ["SP_VANGUARD"],
            "species_name": ["先锋排名动量"],
            "strategy_type": ["SP_VANGUARD"],
            "semantic_label": ["momentum"],
            "semantic_description": ["因子广度+预测排名+领先事件，提前1-3天捕获v2/v2.1将选中的股票"],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "v4":
        return pl.DataFrame({
            "species_id": ["SP_HUNTER_V4"],
            "species_name": ["V4 事件过滤"],
            "strategy_type": ["SP_HUNTER_V4"],
            "semantic_label": ["breakout"],
            "semantic_description": ["Hunter因子+事件过滤增强版"],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "v8":
        return pl.DataFrame({
            "species_id": ["SP_HUNTER_V8"],
            "species_name": ["V8 突破前夜"],
            "strategy_type": ["SP_HUNTER_V8"],
            "semantic_label": ["breakout"],
            "semantic_description": ["突破前夜信号检测"],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "cross_mp":
        # P9 跨周期物种 — 4 个动量/突破物种 (2026-07-08 重构, 向强势突破倾斜)
        _zh = {
            "SP_TREND_VOLDRY": "趋势缩量蓄势",
            "SP_BREAKOUT_PULLBACK": "突破回撤买点",
            "SP_TREND_DIP": "趋势回撤买点",
            "SP_VOL_BREAKOUT": "量能突破",
        }
        _desc = {
            "SP_TREND_VOLDRY": "日线趋势上升/强势 + 60min成交量萎缩 → 蓄势待发",
            "SP_BREAKOUT_PULLBACK": "日线突破低位 + 60min超卖/下行 → 突破后回撤入场",
            "SP_TREND_DIP": "日线趋势上升 + 60min因子超卖 → 上升趋势中的回撤买点",
            "SP_VOL_BREAKOUT": "日线成交量突破/上升 + 60min超卖/下行 → 量价配合突破",
        }
        return pl.DataFrame({
            "species_id": list(_zh.keys()),
            "species_name": list(_zh.values()),
            "strategy_type": list(_zh.keys()),
            "semantic_label": ["momentum", "breakout", "momentum", "breakout"],
            "semantic_description": list(_desc.values()),
            "genome_ids": [""] * 4,
            "active": [True] * 4,
        })
    if source == "reversal":
        # 逆势物种 V6d — 单物种, 熊市/震荡中的超跌反弹专家 (35-43号研究证明 reversal 是熊市最优物种)
        return pl.DataFrame({
            "species_id": ["SP_REVERSAL"],
            "species_name": ["逆势物种 V6d"],
            "strategy_type": ["SP_REVERSAL"],
            "semantic_label": ["reversal"],
            "semantic_description": ["V6d (生产版本): V5g (V4-l+SMX生命线+大角度惩罚) + 33因子强共振OR硬过滤 (mdi_el/rsi1_eh/jzd_tdn) + 加权. 跨期 top20 +0.85%, big_dn 3.2%; 7月 +5.08%, big_dn 1.2%. V6e 分层选股已回退 (Tier2 稀释优势). 35-43号反向工程研究证明: CS 因子无法预测启动前/启动当日延续性, reversal V6d 是熊市最优物种."],
            "genome_ids": [""],
            "active": [True],
        })
    if source == "acos21":
        # ACOS 2.1物种注册表
        df = _safe_read_parquet(os.path.join(PATHS["predictions"], "acos21", "species_registry.parquet"))
        if df is not None and not df.is_empty():
            return df
        df = _safe_read_parquet(os.path.join(PATHS["predictions"], "species_registry.parquet"))
        if df is not None and not df.is_empty():
            return df
    # 旧文明系统物种注册表
    df = _safe_read_parquet(os.path.join(PATHS["species"], "species_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_genome_registry() -> pl.DataFrame:
    """加载基因组注册表"""
    df = _safe_read_parquet(os.path.join(PATHS["genome"], "genome_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_embryo_pool() -> pl.DataFrame:
    """加载胚胎池"""
    df = _safe_read_parquet(os.path.join(PATHS["embryo"], "embryo_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_niche_registry() -> pl.DataFrame:
    """加载生态位注册表"""
    df = _safe_read_parquet(os.path.join(PATHS["niche"], "niche_registry.parquet"))
    return df if df is not None else pl.DataFrame()


def load_production_species() -> pl.DataFrame:
    """加载验证通过的物种"""
    df = _safe_read_parquet(os.path.join(PATHS["reality"], "production_species.parquet"))
    return df if df is not None else pl.DataFrame()


def load_reality_slice_library() -> pl.DataFrame:
    """加载Reality Slice Library"""
    df = _safe_read_parquet(os.path.join(PATHS["reality"], "slices", "reality_library.parquet"))
    return df if df is not None else pl.DataFrame()


def load_allocation_history() -> pl.DataFrame:
    """加载分配历史"""
    df = _safe_read_parquet(os.path.join(PATHS["civilization"], "allocation_history.parquet"))
    return df if df is not None else pl.DataFrame()


def load_prediction_log() -> pl.DataFrame:
    """加载预测日志"""
    df = _safe_read_parquet(os.path.join(PATHS["civilization"], "prediction_log.parquet"))
    return df if df is not None else pl.DataFrame()


def load_daily_summary(source: str = "acos21") -> pl.DataFrame:
    """加载每日汇总数据

    Args:
        source: "acos21" → 从predictions/acos21/读取, "civilization" → 从predictions/读取
                 "vanguard" / "v4" / "v8" → 返回空 DataFrame（无汇总数据）
    """
    if source in ("vanguard", "v4", "v8", "cross_mp", "reversal"):
        return pl.DataFrame()
    if source == "acos21":
        df = _safe_read_parquet(os.path.join(PATHS["predictions"], "acos21", "daily_summary.parquet"))
        if df is not None and not df.is_empty():
            return df
    df = _safe_read_parquet(os.path.join(PATHS["predictions"], "daily_summary.parquet"))
    return df if df is not None else pl.DataFrame()


def load_system_state() -> dict:
    """加载系统状态"""
    path = os.path.join(PATHS["meta"], "system_state.json")
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _check_top20_exists_for_date(selected_date: str) -> bool:
    """检查指定日期是否有V2/V2.1/Vanguard的top20数据"""
    date_compact = selected_date.replace("-", "")
    pred_base = PATHS["predictions"]

    # 检查ACOS 2.1 top20_all.parquet中是否有该日期
    acos21_path = os.path.join(pred_base, "acos21", "top20_all.parquet")
    if os.path.exists(acos21_path):
        try:
            df = pl.scan_parquet(acos21_path)
            date_col = df.collect_schema().get("date")
            if date_col is not None:
                if date_col.is_date() or date_col.is_datetime():
                    from datetime import date as dt_date
                    y, m, d = int(date_compact[:4]), int(date_compact[4:6]), int(date_compact[6:8])
                    result = df.filter(pl.col("date") == dt_date(y, m, d)).collect()
                else:
                    result = df.filter(pl.col("date") == date_compact).collect()
                if len(result) > 0:
                    return True
        except Exception:
            pass

    # 检查V2 civilization目录下是否有该日期的top20
    civ_dir = os.path.join(pred_base, "civilization", date_compact)
    if os.path.isdir(civ_dir):
        top20_path = os.path.join(civ_dir, "top20.parquet")
        if os.path.isfile(top20_path):
            return True

    # 检查Vanguard/V4/V8实验数据中是否有该日期
    from datetime import date as dt_date
    y, m, d = int(date_compact[:4]), int(date_compact[4:6]), int(date_compact[6:8])
    target_date = dt_date(y, m, d)
    for exp_path in [PATHS["vanguard_top20"], PATHS["v4_top20"], PATHS["v8_top20"], PATHS["cross_mp_top20"], PATHS["reversal_top20"]]:
        if os.path.exists(exp_path):
            try:
                df = pl.scan_parquet(exp_path)
                date_col = df.collect_schema().get("date")
                if date_col is not None:
                    if date_col.is_date() or date_col.is_datetime():
                        result = df.filter(pl.col("date") == target_date).collect()
                    else:
                        result = df.filter(pl.col("date") == selected_date).collect()
                    if len(result) > 0:
                        return True
            except Exception:
                pass

    return False


def load_pullback_signals(selected_date: str) -> Optional[pl.DataFrame]:
    """加载指定日期的回调买点监控信号

    信号来源（原版恢复 2026-07-06）：
      1. 轨迹事件评分：JQD零轴穿越、QD底背离、价格底背离等事件打分，score>=5触发
      2. QD<30回调买点：QD下降到30以下即触发

    选股源（6 个物种，过去 45 个交易日窗口）：
      ACOS v2 / v2.1 / V4 / V8 / Vanguard / P9 跨周期

    数据来源：sandbox/debug/sp_pullback_backtest_v2.parquet（由 sp_pullback_research.py 生成）
    自动更新：当检测到 top20 数据比买点数据新时，自动触发重新生成。

    Args:
        selected_date: 日期字符串 YYYY-MM-DD（买点信号触发日）

    返回列: symbol, name, list_date, buy_close, list_close, pullback_pct,
            days_after_list, source, signal_name, signal_wr, score,
            latest_close, change_pct

    特殊返回值:
        "NO_TOP20_DATA" - 当日尚无 top20 数据，需等待数据更新
    """
    # 先检查当日是否有 top20 数据（6 个源任一有即可）
    if not _check_top20_exists_for_date(selected_date):
        return "NO_TOP20_DATA"

    backtest_path = os.path.join(_PROJECT_ROOT, "sandbox", "debug", "sp_pullback_backtest_v2.parquet")

    # 检查是否需要更新买点数据（top20 比买点数据新时自动触发）
    _check_and_refresh_pullback_data(backtest_path)

    if not os.path.exists(backtest_path):
        return None

    try:
        df = pl.read_parquet(backtest_path)
    except Exception:
        return None

    if df.is_empty() or "symbol" not in df.columns:
        return None

    # 筛选买点日期 = selected_date
    if "buy_date" not in df.columns:
        return None

    df = df.with_columns(
        pl.col("buy_date").cast(pl.Utf8).alias("buy_date_str")
    )
    df = df.filter(pl.col("buy_date_str").str.slice(0, 10) == selected_date)

    if df.is_empty():
        return None

    # 加载股票名称
    name_map = _load_symbol_name_map()

    # 加载最新收盘价
    symbols = df["symbol"].unique().to_list()
    latest_closes = load_latest_closes(symbols)

    # 去重：同一股票只保留 signal_wr 最高的一条（先排序确保确定性）
    sort_col = "signal_wr" if "signal_wr" in df.columns else "pullback_pct"
    df = df.sort(["symbol", sort_col], descending=[False, True]).unique(subset=["symbol"], keep="first")

    # 添加名称和最新收盘价
    df = df.with_columns([
        pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name"),
        pl.col("symbol").map_elements(lambda s: latest_closes.get(s), return_dtype=pl.Float64).alias("latest_close"),
    ])

    # 计算涨跌（基于买点收盘价）
    if "buy_close" in df.columns and "latest_close" in df.columns:
        df = df.with_columns(
            ((pl.col("latest_close") - pl.col("buy_close")) / (pl.col("buy_close") + 1e-8) * 100).alias("change_pct")
        )

    # 选择输出列
    output_cols = ["symbol", "name", "list_date", "buy_close", "list_close", "pullback_pct",
                   "days_after_list", "source", "signal_name", "signal_wr", "score",
                   "latest_close", "change_pct"]
    avail_cols = [c for c in output_cols if c in df.columns]
    result = df.select(avail_cols)

    # 稳定排序：回调幅度降序 + signal_wr 降序 + symbol 升序
    result = result.sort(["pullback_pct", "signal_wr", "symbol"], descending=[True, True, False])

    return result


def _check_and_refresh_pullback_data(backtest_path: str) -> None:
    """检查买点数据是否需要更新，如果 top20 数据更新了则自动重新生成

    逻辑：比较 backtest 文件的修改时间和最新 top20 数据的修改时间
    如果 top20 数据比 backtest 新，则后台运行 sp_pullback_research.py 重新生成
    """
    import subprocess

    # 获取最新 top20 目录/文件的修改时间
    pred_base = PATHS["predictions"]
    latest_top20_mtime = 0

    # 检查 civilization / acos21 目录下的 top20 文件
    for sub_dir_name in ["acos21", "civilization"]:
        sub_dir = os.path.join(pred_base, sub_dir_name)
        if not os.path.exists(sub_dir):
            continue
        for entry in os.listdir(sub_dir):
            if len(entry) == 8 and entry.isdigit():
                top20_path = os.path.join(sub_dir, entry, "top20.parquet")
                if os.path.isfile(top20_path):
                    mtime = os.path.getmtime(top20_path)
                    if mtime > latest_top20_mtime:
                        latest_top20_mtime = mtime
            # acos21 的 top20_all.parquet
            if entry == "top20_all.parquet":
                top20_path = os.path.join(sub_dir, entry)
                if os.path.isfile(top20_path):
                    mtime = os.path.getmtime(top20_path)
                    if mtime > latest_top20_mtime:
                        latest_top20_mtime = mtime

    # 检查实验数据（Vanguard / V4 / V8 / P9 / 逆势）的修改时间
    for exp_key in ["vanguard_top20", "v4_top20", "v8_top20", "cross_mp_top20", "reversal_top20"]:
        exp_path = PATHS[exp_key]
        if os.path.exists(exp_path):
            mtime = os.path.getmtime(exp_path)
            if mtime > latest_top20_mtime:
                latest_top20_mtime = mtime

    # 获取 backtest 文件的修改时间
    if not os.path.exists(backtest_path):
        # 文件不存在，需要生成
        _trigger_pullback_refresh()
        return

    backtest_mtime = os.path.getmtime(backtest_path)

    # 如果 top20 数据比 backtest 新，触发更新
    if latest_top20_mtime > backtest_mtime:
        _trigger_pullback_refresh()


def _trigger_pullback_refresh() -> None:
    """后台触发买点数据重新生成（sp_pullback_research.py）"""
    import subprocess
    script_path = os.path.join(_PROJECT_ROOT, "sandbox", "debug", "sp_pullback_research.py")
    if not os.path.exists(script_path):
        return

    # 检查是否已经在运行（lock 文件防并发）
    lock_path = os.path.join(_PROJECT_ROOT, "sandbox", "debug", ".pullback_refresh.lock")
    if os.path.exists(lock_path):
        # 检查 lock 文件是否超过 30 分钟（防止死锁）
        lock_age = time.time() - os.path.getmtime(lock_path)
        if lock_age < 1800:
            return  # 仍在运行中（30 分钟内）
        # 超过 30 分钟，lock 过期，删除继续

    try:
        # 创建 lock 文件
        with open(lock_path, "w") as f:
            f.write(str(os.getpid()))

        # 后台运行
        subprocess.Popen(
            ["python3", script_path],
            cwd=_PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        pass

def load_sell_signals(selected_date: str) -> Optional[pl.DataFrame]:
    """加载指定日期的卖出守卫信号

    信号来源：SP_SELLGUARD卖出守卫物种
      SP_SELL_ACCEL: 加速度衰减（QD升+JQD/SD/JSD降）
      SP_SELL_VOLUME: 量价背离（价格涨+量缩+趋势结构弱）
      SP_SELL_DIVERGE: 多因子共振（3+因子同时背离）

    数据来源：storage/predictions/sellguard/sell_signals.parquet（由sp_sellguard.py生成）

    Args:
        selected_date: 日期字符串 YYYY-MM-DD

    返回列: symbol, name, sell_date, sell_close, list_date, list_close,
            gain_pct, days_after_list, source, species_id, species_name,
            signal_detail, n_events, latest_close, change_pct
    """
    sell_path = os.path.join(_PROJECT_ROOT, "storage", "predictions", "sellguard", "sell_signals.parquet")

    if not os.path.exists(sell_path):
        return None

    try:
        df = pl.read_parquet(sell_path)
    except Exception:
        return None

    if df.is_empty() or "symbol" not in df.columns:
        return None

    # 筛选卖出日期=selected_date
    if "sell_date" not in df.columns:
        return None

    df = df.with_columns(
        pl.col("sell_date").cast(pl.Utf8).alias("sell_date_str")
    )
    df = df.filter(pl.col("sell_date_str").str.slice(0, 10) == selected_date)

    if df.is_empty():
        return None

    # 只保留最近22个交易日内上榜的股票
    if "days_after_list" in df.columns:
        df = df.filter(pl.col("days_after_list") <= 22)

    if df.is_empty():
        return None

    # 加载股票名称
    name_map = _load_symbol_name_map()

    # 加载最新收盘价
    symbols = df["symbol"].unique().to_list()
    latest_closes = load_latest_closes(symbols)

    # 去重：同一股票只保留n_events最多的记录（多物种触发时保留最强信号）
    if "n_events" in df.columns:
        df = df.sort(["symbol", "n_events", "gain_pct"], descending=[False, True, False])
        df = df.unique(subset=["symbol"], keep="first")

    # 添加名称和最新收盘价
    if "name" not in df.columns or df["name"].null_count() == len(df):
        df = df.with_columns(
            pl.col("symbol").map_elements(lambda s: name_map.get(s, ""), return_dtype=pl.Utf8).alias("name")
        )

    df = df.with_columns(
        pl.col("symbol").map_elements(lambda s: latest_closes.get(s), return_dtype=pl.Float64).alias("latest_close"),
    )

    # 计算涨跌（基于卖出日收盘价）
    if "sell_close" in df.columns and "latest_close" in df.columns:
        df = df.with_columns(
            ((pl.col("latest_close") - pl.col("sell_close")) / pl.col("sell_close") * 100).alias("change_pct")
        )

    # 选择输出列（物种版）
    output_cols = ["symbol", "name", "sell_date", "sell_close", "list_date", "list_close",
                   "gain_pct", "days_after_list", "source",
                   "species_id", "species_name", "signal_detail", "n_events",
                   "latest_close", "change_pct"]
    avail_cols = [c for c in output_cols if c in df.columns]
    result = df.select(avail_cols)

    # 排序：n_events降序 + gain_pct降序 + symbol升序（确保顺序固定）
    sort_cols = []
    sort_desc = []
    if "n_events" in result.columns:
        sort_cols.append("n_events"); sort_desc.append(True)
    if "gain_pct" in result.columns:
        sort_cols.append("gain_pct"); sort_desc.append(True)
    if "symbol" in result.columns:
        sort_cols.append("symbol"); sort_desc.append(False)
    if sort_cols:
        result = result.sort(sort_cols, descending=sort_desc)

    return result


def search_stock(keyword: str) -> Optional[pl.DataFrame]:
    """搜索股票：根据代码或名称关键词，查找该股票在 ACOS V2、ACOS 2.1、Vanguard、V4、V8 的上榜记录

    Args:
        keyword: 股票代码或名称关键词（至少1个字符）

    Returns:
        包含以下列的DataFrame:
        - symbol: 股票代码
        - name: 股票名称
        - date: 上榜日期
        - source: 来源（V2 / 2.1 / Vanguard / V4 / V8）
        - detail: 详情（物种名/信号名等）
        - close: 收盘价（如有）
        如果无结果返回None
    """
    if not keyword or not keyword.strip():
        return None
    keyword = keyword.strip()

    name_map = _load_symbol_name_map()
    results = []

    # 1. 搜索ACOS V2 top20
    civ_base = os.path.join(PATHS["predictions"], "civilization")
    if os.path.exists(civ_base):
        for entry in os.listdir(civ_base):
            if len(entry) == 8 and entry.isdigit():
                top20_path = os.path.join(civ_base, entry, "top20.parquet")
                if not os.path.isfile(top20_path):
                    continue
                try:
                    df = pl.read_parquet(top20_path)
                    if "symbol" not in df.columns:
                        continue
                    # 筛选匹配的股票
                    mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                    if "name" in df.columns:
                        mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                    matched = df.filter(mask)
                    if matched.is_empty():
                        continue
                    ds = f"{entry[:4]}-{entry[4:6]}-{entry[6:8]}"
                    for row in matched.iter_rows(named=True):
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": ds,
                            "source": "V2",
                            "detail": row.get("species_name", "强势突破"),
                            "close": row.get("pick_close"),
                        })
                except Exception:
                    continue

    # 2. 搜索ACOS 2.1 top20_all
    acos21_path = os.path.join(PATHS["predictions"], "acos21", "top20_all.parquet")
    if not os.path.exists(acos21_path):
        acos21_path = os.path.join(PATHS["predictions"], "top20_all.parquet")
    if os.path.exists(acos21_path):
        try:
            df = pl.read_parquet(acos21_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        sp_name = row.get("species_name", "")
                        if not sp_name and "contributing_species" in matched.columns:
                            sp_name = str(row.get("contributing_species", ""))
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "2.1",
                            "detail": sp_name or "多物种",
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    # 3. 搜索 Vanguard top20（单文件 parquet）
    vanguard_path = PATHS["vanguard_top20"]
    if os.path.exists(vanguard_path):
        try:
            df = pl.read_parquet(vanguard_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "Vanguard",
                            "detail": "先锋排名动量",
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    # 4. 搜索 V4/V8 实验数据
    exp_dir = os.path.join(_PROJECT_ROOT, "sandbox", "experiments")
    for ver in ["v4", "v8"]:
        exp_path = os.path.join(exp_dir, f"hunter_{ver}_top20.parquet")
        if os.path.exists(exp_path):
            try:
                df = pl.read_parquet(exp_path)
                if "symbol" in df.columns:
                    mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                    if "name" in df.columns:
                        mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                    matched = df.filter(mask)
                    if not matched.is_empty():
                        # 只取每天 top20
                        if "rank" in matched.columns:
                            matched = matched.filter(pl.col("rank") <= 20)
                        for row in matched.iter_rows(named=True):
                            raw_date = str(row.get("date", ""))[:10]
                            results.append({
                                "symbol": row.get("symbol", ""),
                                "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                                "date": raw_date,
                                "source": ver.upper(),
                                "detail": row.get("species_name", f"Hunter-{ver.upper()}"),
                                "close": row.get("pick_close"),
                            })
            except Exception:
                pass

    # 5. 搜索 P9 跨周期物种 top20
    cross_mp_path = PATHS.get("cross_mp_top20")
    if cross_mp_path and os.path.exists(cross_mp_path):
        try:
            df = pl.read_parquet(cross_mp_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    if "rank" in matched.columns:
                        matched = matched.filter(pl.col("rank") <= 20)
                    # 物种中文名映射 (2026-07-08 重构: 4 动量/突破物种)
                    _sp_zh = {
                        "SP_TREND_VOLDRY": "趋势缩量蓄势",
                        "SP_BREAKOUT_PULLBACK": "突破回撤买点",
                        "SP_TREND_DIP": "趋势回撤买点",
                        "SP_VOL_BREAKOUT": "量能突破",
                    }
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        sp_id = row.get("species_id", "")
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "P9",
                            "detail": _sp_zh.get(sp_id, sp_id or "跨周期"),
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    # 6. 搜索逆势物种 top20
    reversal_path = PATHS.get("reversal_top20")
    if reversal_path and os.path.exists(reversal_path):
        try:
            df = pl.read_parquet(reversal_path)
            if "symbol" in df.columns:
                mask = pl.col("symbol").str.contains(f"(?i){keyword}")
                if "name" in df.columns:
                    mask = mask | pl.col("name").str.contains(f"(?i){keyword}")
                matched = df.filter(mask)
                if not matched.is_empty():
                    if "rank" in matched.columns:
                        matched = matched.filter(pl.col("rank") <= 20)
                    for row in matched.iter_rows(named=True):
                        raw_date = str(row.get("date", ""))[:10]
                        results.append({
                            "symbol": row.get("symbol", ""),
                            "name": row.get("name", name_map.get(row.get("symbol", ""), "")),
                            "date": raw_date,
                            "source": "逆势",
                            "detail": "逆势物种 V6d",
                            "close": row.get("pick_close"),
                        })
        except Exception:
            pass

    if not results:
        return None

    result_df = pl.DataFrame(results, schema={
        "symbol": pl.Utf8, "name": pl.Utf8, "date": pl.Utf8,
        "source": pl.Utf8, "detail": pl.Utf8, "close": pl.Float64,
    })

    # 按日期降序排列
    result_df = result_df.sort("date", descending=True)
    return result_df


def load_backtest_results() -> pl.DataFrame:
    """加载回测结果"""
    df = _safe_read_parquet(os.path.join(PATHS["reality"], "species_backtest_results.parquet"))
    return df if df is not None else pl.DataFrame()


def load_combo_events() -> pl.DataFrame:
    """加载组合事件注册表"""
    df = _safe_read_parquet(os.path.join(PATHS["events_combo"], "combo_events.parquet"))
    return df if df is not None else pl.DataFrame()


def load_single_events_summary() -> pl.DataFrame:
    """加载单事件摘要统计"""
    events_dir = PATHS["events_single"]
    if not os.path.exists(events_dir):
        return pl.DataFrame()

    try:
        all_dirs = []
        for year_dir in sorted(os.listdir(events_dir)):
            year_path = os.path.join(events_dir, year_dir)
            if not os.path.isdir(year_path) or not year_dir.startswith("year="):
                continue
            for month_dir in sorted(os.listdir(year_path)):
                month_path = os.path.join(year_path, month_dir)
                if not os.path.isdir(month_path) or not month_dir.startswith("month="):
                    continue
                data_file = os.path.join(month_path, "data.parquet")
                if os.path.exists(data_file):
                    all_dirs.append(data_file)

        if not all_dirs:
            return pl.DataFrame()

        recent_dirs = all_dirs[-2:]
        dfs = []
        for data_file in recent_dirs:
            try:
                df = pl.read_parquet(data_file)
                dfs.append(df)
            except Exception:
                pass

        if not dfs:
            return pl.DataFrame()

        all_events = pl.concat(dfs)

        if all(c in all_events.columns for c in ["factor_id", "transition_id"]):
            summary = (
                all_events.with_columns(
                    (pl.col("factor_id") + "_" + pl.col("transition_id")).alias("event_name")
                )
                .group_by("event_name")
                .agg([
                    pl.len().alias("count"),
                    pl.col("factor_id").first().alias("factor_id"),
                    pl.col("transition_id").first().alias("transition_id"),
                ])
                .sort("count", descending=True)
            )
            return summary
        return all_events
    except Exception:
        return pl.DataFrame()
