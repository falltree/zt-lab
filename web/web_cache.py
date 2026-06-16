"""WebCache — Web服务数据缓存层。

核心原则: 业务代码写入JSON，Web服务只读JSON。
无论文明/物种/进化代码怎么修改，只要输出了最新的缓存文件，Web页面就能正常显示。

缓存文件位置: storage/web_cache/
- civilization_top20_{date}.json  — 文明Top20
- civilization_snapshot_{date}.json — MarketSnapshot
- species_status.json             — 物种状态
- species_regime_router.json      — Regime路由
- species_champion_{id}.json      — 物种冠军详情
- available_dates.json            — 可用日期
"""
import json
import time
import numpy as np
import polars as pl
from pathlib import Path
from typing import Dict, List, Optional, Any
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("web_cache", "trainhub")

CACHE_DIR = PathGuard.get_project_root() / "storage" / "web_cache"
CACHE_TTL = 3600


def _ensure_cache_dir():
    PathGuard.ensure_dir(CACHE_DIR)


def _serialize(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(v) for v in obj]
    if hasattr(obj, 'item'):
        return obj.item()
    return obj


def save_civilization_top20(date_str: str, result: Dict):
    _ensure_cache_dir()
    path = CACHE_DIR / f"civilization_top20_{date_str}.json"
    data = _serialize(result)
    data["_cached_at"] = time.time()
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    latest_path = CACHE_DIR / "civilization_top20_latest.json"
    with open(str(latest_path), 'w', encoding='utf-8') as f:
        json.dump({"date": date_str, "path": f"civilization_top20_{date_str}.json"}, f)
    logger.info(f"WebCache: saved civilization_top20_{date_str}.json")


def load_civilization_top20(date_str: str) -> Optional[Dict]:
    path = CACHE_DIR / f"civilization_top20_{date_str}.json"
    if not path.exists():
        return None
    try:
        with open(str(path), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def get_latest_top20_date() -> Optional[str]:
    latest_path = CACHE_DIR / "civilization_top20_latest.json"
    if not latest_path.exists():
        return None
    try:
        with open(str(latest_path), 'r', encoding='utf-8') as f:
            info = json.load(f)
        return info.get("date")
    except Exception:
        return None


def save_civilization_snapshot(date_str: str, snapshot: Dict):
    _ensure_cache_dir()
    path = CACHE_DIR / f"civilization_snapshot_{date_str}.json"
    data = _serialize(snapshot)
    data["_cached_at"] = time.time()
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def load_civilization_snapshot(date_str: str) -> Optional[Dict]:
    path = CACHE_DIR / f"civilization_snapshot_{date_str}.json"
    if not path.exists():
        return None
    try:
        with open(str(path), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def save_species_status(status_data: Dict):
    _ensure_cache_dir()
    path = CACHE_DIR / "species_status.json"
    data = _serialize(status_data)
    data["_cached_at"] = time.time()
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    logger.info("WebCache: saved species_status.json")


def load_species_status() -> Optional[Dict]:
    path = CACHE_DIR / "species_status.json"
    if not path.exists():
        return None
    try:
        with open(str(path), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def save_species_regime_router(router_data: Dict):
    _ensure_cache_dir()
    path = CACHE_DIR / "species_regime_router.json"
    data = _serialize(router_data)
    data["_cached_at"] = time.time()
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    logger.info("WebCache: saved species_regime_router.json")


def load_species_regime_router() -> Optional[Dict]:
    path = CACHE_DIR / "species_regime_router.json"
    if not path.exists():
        return None
    try:
        with open(str(path), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def save_species_champion(species_id: str, champion_data: Dict):
    _ensure_cache_dir()
    path = CACHE_DIR / f"species_champion_{species_id}.json"
    data = _serialize(champion_data)
    data["_cached_at"] = time.time()
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def load_species_champion(species_id: str) -> Optional[Dict]:
    path = CACHE_DIR / f"species_champion_{species_id}.json"
    if not path.exists():
        return None
    try:
        with open(str(path), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def save_available_dates(dates_data: Dict):
    _ensure_cache_dir()
    path = CACHE_DIR / "available_dates.json"
    data = _serialize(dates_data)
    data["_cached_at"] = time.time()
    with open(str(path), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, default=str)


def load_available_dates() -> Optional[Dict]:
    path = CACHE_DIR / "available_dates.json"
    if not path.exists():
        return None
    try:
        with open(str(path), 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def refresh_all():
    """全量刷新所有Web缓存 — 由th civilization top20/evolve等命令调用。"""
    _ensure_cache_dir()
    _refresh_civilization_top20()
    _refresh_species_status()
    _refresh_species_regime_router()
    _refresh_available_dates()
    logger.info("WebCache: refresh_all complete")


def _refresh_civilization_top20():
    try:
        from engines.acos.civilization_allocator import CivilizationAllocator
        from engines.acos.market_snapshot import MarketSnapshotEngine

        cs_path = PathGuard.get_cs_path("daily")
        if not cs_path.exists():
            return

        cs_dates_df = pl.scan_parquet(str(cs_path) + "/**/*.parquet").select("date").collect()
        all_dates = sorted(cs_dates_df["date"].unique().to_list())
        if not all_dates:
            return

        latest_date = str(all_dates[-1])
        result = CivilizationAllocator.build_top20(latest_date)

        snapshot = None
        try:
            snap = MarketSnapshotEngine.build(latest_date)
            snapshot = snap.to_dict()
        except Exception:
            pass

        save_civilization_top20(latest_date, result)
        if snapshot:
            save_civilization_snapshot(latest_date, snapshot)

    except Exception as e:
        logger.warning(f"WebCache: refresh civilization_top20 failed: {e}")


def _refresh_species_status():
    try:
        from trainer.ecology.species.species_archive import SpeciesArchive
        from trainer.ecology.species.species_config import SPECIES_REGISTRY

        statuses = SpeciesArchive.get_species_status()
        champions = SpeciesArchive.load_all_champions()

        for s in statuses:
            sid = s["species_id"]
            s["fitness_score"] = s.get("champion_fitness", 0.0)
            champion = champions.get(sid)
            if champion:
                s["enabled_factors"] = [n for n, g in champion.factor_genome.factors.items() if g.enabled]
                s["topk"] = champion.portfolio_genome.topk
                s["rebalance_days"] = champion.portfolio_genome.rebalance_days
                fd = champion.fitness_details or {}
                s["sharpe"] = round(fd.get("sharpe", 0.0), 2)
                s["mean_ic"] = round(fd.get("mean_ic", 0.0), 4)
                s["annual_return"] = round(fd.get("annual_return", 0.0), 4)
                s["regime_consistency"] = round(fd.get("regime_consistency", 0.5), 4)
                s["cross_era_survival"] = round(fd.get("cross_era_survival", 0.5), 4)

        lifecycle = SpeciesArchive.lifecycle_check()
        diversity = SpeciesArchive.check_diversity()

        save_species_status({
            "success": True,
            "species": statuses,
            "lifecycle": lifecycle,
            "diversity": diversity,
        })

        for sid, champion in champions.items():
            if sid not in SPECIES_REGISTRY:
                continue
            cfg = SPECIES_REGISTRY[sid]
            champion_data = {
                "species_id": sid,
                "display_name": cfg.display_name,
                "description": cfg.description,
                "regime_affinity": cfg.regime_affinity,
                "fitness_score": champion.fitness_score,
                "enabled_factors": [n for n, g in champion.factor_genome.factors.items() if g.enabled],
                "topk": champion.portfolio_genome.topk,
                "rebalance_days": champion.portfolio_genome.rebalance_days,
                "fitness_details": champion.fitness_details or {},
                "age_days": SpeciesArchive.get_champion_age_days(sid),
                "age_decay": SpeciesArchive.get_age_decay(sid),
            }
            save_species_champion(sid, champion_data)

    except Exception as e:
        logger.warning(f"WebCache: refresh species_status failed: {e}")


def _refresh_species_regime_router():
    try:
        from trainer.ecology.species.regime_router import CivilizationRouter
        from trainer.ecology.stress.regime_map import RegimeMap

        regime_map = RegimeMap.load()
        summary = CivilizationRouter.get_regime_summary()

        current_regime = "sideways"
        if regime_map:
            latest_date = max(regime_map.keys())
            current_regime = regime_map.get(latest_date, "sideways")

        current_weights = CivilizationRouter.route(current_regime=current_regime)

        regime_counts = {}
        if regime_map:
            for r in regime_map.values():
                regime_counts[r] = regime_counts.get(r, 0) + 1

        save_species_regime_router({
            "success": True,
            "current_regime": current_regime,
            "current_weights": {sid: round(w, 3) for sid, w in current_weights.items()},
            "regime_summary": summary,
            "regime_counts": regime_counts,
        })

    except Exception as e:
        logger.warning(f"WebCache: refresh species_regime_router failed: {e}")


def _refresh_available_dates():
    try:
        cs_root = PathGuard.get_project_root() / "storage" / "cs" / "daily"
        dates = set()
        if cs_root.exists():
            for year_dir in cs_root.iterdir():
                if not year_dir.is_dir():
                    continue
                for month_dir in year_dir.iterdir():
                    if not month_dir.is_dir():
                        continue
                    pf = month_dir / "data.parquet"
                    if pf.exists():
                        try:
                            df = pl.read_parquet(str(pf), columns=["date"])
                            for d in df["date"].unique().to_list():
                                dates.add(str(d))
                        except Exception:
                            pass

        save_available_dates({
            "success": True,
            "dates": sorted(dates),
        })

    except Exception as e:
        logger.warning(f"WebCache: refresh available_dates failed: {e}")
