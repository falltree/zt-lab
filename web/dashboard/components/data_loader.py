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
from datetime import date, datetime, timedelta
from typing import Optional

import polars as pl


# ===================================================================
# 路径常量 — 与storage/目录结构一致，不依赖PathGuard
# ===================================================================
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_STORAGE = os.path.join(_PROJECT_ROOT, "storage")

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
        source: "civilization" 或 "acos21"，决定从哪个子目录读取
    """
    dates = set()
    pred_base = PATHS["predictions"]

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
        source: "civilization" 或 "acos21"
    """
    date_compact = date_str.replace("-", "")
    pred_base = PATHS["predictions"]

    df = None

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
                if max_strategy in ("Guardian", "SP_001"):
                    strategy = "defensive"
                    risk = "risk_off"
                elif max_strategy in ("Hunter", "SP_002"):
                    strategy = "aggressive"
                    risk = "risk_on"
                elif max_strategy in ("Citizen", "SP_003"):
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
    """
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
    """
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
