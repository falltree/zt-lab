"""Market Snapshot - ACOS统一市场智能层。

唯一市场状态输出。以后全系统只允许一个MarketSnapshot。

合并:
- MarketStateEngine → regime
- RiskAppetiteEngine → risk_appetite + risk_vector
- MarketStyleEngine → style (small_growth / large_value / ...)
- ThemeEngine → lead_theme + secondary_theme
- RotationEngine → breadth + hot_sectors
- RSMatrixEngine → risk_vector (底层)

输出唯一:
    MarketSnapshot:
        date = 2026-05-29
        market_regime = volatile
        risk_appetite = risk_on
        style = small_growth
        lead_theme = ai
        secondary_theme = robotics
        breadth = 0.63
        confidence = 0.84
        risk_vector = {smallcap_strength, growth_strength, ...}
        civilization_allocation = {core_weight, hunter_weight}
        species_weights = {species_id: weight}
"""
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass, field, asdict

from core.logger import Logger

logger = Logger.get_logger("market_snapshot", "trainhub")


@dataclass
class MarketSnapshot:
    date: str = ""
    market_regime: str = "sideways"
    risk_appetite: str = "neutral"
    risk_score: float = 0.0
    confidence: float = 0.0
    style: str = "balanced"
    lead_theme: str = ""
    secondary_theme: str = ""
    breadth: float = 0.5
    risk_vector: Dict[str, float] = field(default_factory=dict)
    civilization_allocation: Dict[str, float] = field(default_factory=dict)
    species_weights: Dict[str, float] = field(default_factory=dict)
    hot_sectors: list = field(default_factory=list)
    source: str = "default"

    def to_dict(self) -> Dict:
        return asdict(self)


class MarketSnapshotEngine:
    """ACOS统一市场智能引擎 — 唯一MarketSnapshot生成器。"""

    STYLE_MAP = {
        ("risk_on", "small_cap_favored"): "small_growth",
        ("risk_on", "large_cap_favored"): "large_growth",
        ("risk_on", "balanced"): "growth_mixed",
        ("neutral", "small_cap_favored"): "small_mixed",
        ("neutral", "large_cap_favored"): "large_mixed",
        ("neutral", "balanced"): "balanced",
        ("risk_off", "small_cap_favored"): "small_defensive",
        ("risk_off", "large_cap_favored"): "large_defensive",
        ("risk_off", "balanced"): "defensive",
    }

    @classmethod
    def build(cls, date_str: str = None,
              cs_df=None,
              regime: str = None) -> MarketSnapshot:
        """构建唯一MarketSnapshot。

        优先级:
        1. RS矩阵 + MarketStyleEngine + ThemeEngine → 完整快照
        2. cs_df推断 → 部分快照
        3. regime默认 → 最小快照
        """
        snapshot = MarketSnapshot(date=date_str or "")

        cls._fill_regime(snapshot, regime, date_str)
        cls._fill_risk_appetite(snapshot, cs_df, date_str)
        cls._fill_style(snapshot, date_str)
        cls._fill_themes(snapshot, date_str)
        cls._fill_breadth(snapshot, date_str)
        cls._fill_civilization_allocation(snapshot)
        cls._fill_species_weights(snapshot)
        cls._fill_hot_sectors(snapshot, date_str)

        snapshot.source = "acos"
        return snapshot

    @classmethod
    def _fill_regime(cls, snapshot: MarketSnapshot,
                     regime: str = None,
                     date_str: str = None):
        if regime:
            snapshot.market_regime = regime
            return
        if date_str:
            try:
                from trainer.ecology.stress.regime_map import RegimeMap
                regime_map = RegimeMap.load()
                if regime_map:
                    snapshot.market_regime = regime_map.get(date_str, "sideways")
                    return
            except Exception:
                pass
        snapshot.market_regime = "sideways"

    @classmethod
    def _fill_risk_appetite(cls, snapshot: MarketSnapshot,
                            cs_df=None,
                            date_str: str = None):
        try:
            from trainer.ecology.species.risk_appetite import RiskAppetiteEngine
            assessment = RiskAppetiteEngine.assess(cs_df, date_str, snapshot.market_regime)
            snapshot.risk_appetite = assessment.get("risk_appetite", "neutral")
            snapshot.risk_score = assessment.get("risk_score", 0.0)
            snapshot.confidence = assessment.get("confidence", 0.0)
            snapshot.risk_vector = assessment.get("risk_vector", {})
            snapshot.civilization_allocation = assessment.get(
                "civilization_allocation",
                {"core_weight": 0.60, "hunter_weight": 0.40}
            )
        except Exception as e:
            logger.warning(f"RiskAppetite评估失败: {e}")
            snapshot.risk_appetite = "neutral"
            snapshot.confidence = 0.0
            snapshot.civilization_allocation = {"core_weight": 0.60, "hunter_weight": 0.40}

    @classmethod
    def _fill_style(cls, snapshot: MarketSnapshot, date_str: str = None):
        try:
            from engines.ecology.market_style_engine import MarketStyleEngine
            style_data = MarketStyleEngine.load_latest_style()
            if style_data is not None and not style_data.is_empty():
                row = style_data.row(0, named=True) if style_data.height == 1 else None
                if row is None and date_str:
                    import polars as pl
                    matches = style_data.filter(pl.col("date") == date_str)
                    if not matches.is_empty():
                        row = matches.row(0, named=True)
                if row is None:
                    row = style_data.sort("date", descending=True).row(0, named=True)

                size_style = row.get("size_style", "balanced") if isinstance(row, dict) else "balanced"
                snapshot.style = cls.STYLE_MAP.get(
                    (snapshot.risk_appetite, size_style), "balanced"
                )
        except Exception:
            snapshot.style = cls.STYLE_MAP.get(
                (snapshot.risk_appetite, "balanced"), "balanced"
            )

    @classmethod
    def _fill_themes(cls, snapshot: MarketSnapshot, date_str: str = None):
        try:
            from engines.ecology.market_style_engine import MarketStyleEngine
            style_data = MarketStyleEngine.load_latest_style()
            if style_data is not None and not style_data.is_empty():
                row = style_data.sort("date", descending=True).row(0, named=True)
                theme_cols = [c for c in style_data.columns if c.startswith("heat_")]
                if theme_cols and isinstance(row, dict):
                    scored = []
                    for c in theme_cols:
                        name = c.replace("heat_", "")
                        val = row.get(c)
                        if val is not None:
                            try:
                                scored.append((name, float(val)))
                            except (TypeError, ValueError):
                                pass
                    scored.sort(key=lambda x: -x[1])
                    if scored:
                        snapshot.lead_theme = scored[0][0]
                    if len(scored) > 1:
                        snapshot.secondary_theme = scored[1][0]
        except Exception:
            pass

    @classmethod
    def _fill_breadth(cls, snapshot: MarketSnapshot, date_str: str = None):
        try:
            from engines.ecology.market_style_engine import MarketStyleEngine
            style_data = MarketStyleEngine.load_latest_style()
            if style_data is not None and not style_data.is_empty():
                row = style_data.sort("date", descending=True).row(0, named=True)
                if isinstance(row, dict):
                    ib = row.get("industry_breadth")
                    cb = row.get("concept_breadth")
                    if ib is not None and cb is not None:
                        snapshot.breadth = round((float(ib) + float(cb)) / 2, 4)
                    elif ib is not None:
                        snapshot.breadth = round(float(ib), 4)
        except Exception:
            pass

    @classmethod
    def _fill_civilization_allocation(cls, snapshot: MarketSnapshot):
        if snapshot.civilization_allocation:
            return
        try:
            from trainer.ecology.species.risk_appetite import RiskAppetiteEngine
            alloc = RiskAppetiteEngine._compute_civilization_allocation(
                snapshot.risk_appetite, snapshot.confidence
            )
            snapshot.civilization_allocation = alloc
        except Exception:
            snapshot.civilization_allocation = {"core_weight": 0.60, "hunter_weight": 0.40}

    @classmethod
    def _fill_species_weights(cls, snapshot: MarketSnapshot):
        try:
            from trainer.ecology.species.regime_router import CivilizationRouter
            hot_themes = cls._get_hot_themes(snapshot)
            snapshot.species_weights = CivilizationRouter.route(
                current_regime=snapshot.market_regime,
                risk_appetite=snapshot.risk_appetite,
                risk_confidence=snapshot.confidence,
                hot_themes=hot_themes,
            )
        except Exception:
            from trainer.ecology.species.species_config import SPECIES_REGISTRY
            n = len(SPECIES_REGISTRY)
            snapshot.species_weights = {sid: 1.0 / n for sid in SPECIES_REGISTRY}

    @classmethod
    def _get_hot_themes(cls, snapshot: MarketSnapshot) -> list:
        """从MarketSnapshot提取热门主题列表供CivilizationRouter使用。"""
        hot_themes = []
        if snapshot.lead_theme:
            hot_themes.append({"theme": snapshot.lead_theme, "momentum": 0.8})
        if snapshot.secondary_theme and snapshot.secondary_theme != snapshot.lead_theme:
            hot_themes.append({"theme": snapshot.secondary_theme, "momentum": 0.5})
        return hot_themes if hot_themes else None

    @classmethod
    def rebuild_history(cls) -> Dict:
        """历史MarketSnapshot全量重建。

        加载所有可用日期的CS日线数据，逐日构建MarketSnapshot，
        批量处理（每批60个日期）避免内存问题，
        最终保存到 storage/market/market_snapshot_history.parquet。

        Returns:
            {"n_dates": int, "date_range": (str, str)}
        """
        import polars as pl
        from core.path_guard import PathGuard
        from dataclasses import asdict

        logger.info("MarketSnapshotEngine.rebuild_history() 开始...")

        cs_path = PathGuard.get_cs_path("daily")
        if not cs_path.exists():
            logger.error("CS日线数据路径不存在")
            return {"n_dates": 0, "date_range": ("", "")}

        cs_df = pl.scan_parquet(str(cs_path) + "/**/*.parquet").select("date").collect()
        all_dates = sorted(cs_df["date"].unique().to_list())
        if not all_dates:
            logger.error("无可用CS日期")
            return {"n_dates": 0, "date_range": ("", "")}

        logger.info(f"共 {len(all_dates)} 个交易日需要构建Snapshot")

        batch_size = 60
        all_snapshots = []

        for batch_start in range(0, len(all_dates), batch_size):
            batch_dates = all_dates[batch_start:batch_start + batch_size]
            batch_rows = []

            for d in batch_dates:
                date_str = str(d)
                try:
                    y, m, day = date_str.split("-")
                    from datetime import date as date_type
                    target = date_type(int(y), int(m), int(day))
                    month_cs_path = PathGuard.get_cs_path("daily", year=int(y), month=int(m))
                    parquet_file = month_cs_path / "data.parquet"
                    if not parquet_file.exists():
                        continue
                    month_cs = PathGuard.read_parquet(str(parquet_file))
                    drop_cols = [c for c in ["year", "month"] if c in month_cs.columns]
                    if drop_cols:
                        month_cs = month_cs.drop(drop_cols)
                    day_cs = month_cs.filter(pl.col("date") == target)
                    if day_cs.is_empty():
                        continue
                    snapshot = cls.build(date_str, day_cs)
                    snap_dict = snapshot.to_dict()
                    snap_dict["date"] = date_str
                    batch_rows.append(snap_dict)
                except Exception as e:
                    logger.warning(f"构建Snapshot失败 [{date_str}]: {e}")
                    continue

            if batch_rows:
                batch_df = pl.DataFrame(batch_rows)
                all_snapshots.append(batch_df)
                logger.info(f"  批次 {batch_start // batch_size + 1}: "
                            f"{len(batch_rows)}/{len(batch_dates)} 日期成功")

        if not all_snapshots:
            logger.error("无Snapshot数据生成")
            return {"n_dates": 0, "date_range": ("", "")}

        result_df = pl.concat(all_snapshots, how="diagonal_relaxed")

        output_dir = PathGuard.get_project_root() / "storage" / "market"
        PathGuard.ensure_dir(output_dir)
        PathGuard.write_parquet(result_df, output_dir / "market_snapshot_history.parquet")

        n_dates = result_df.height
        date_range = (str(all_dates[0]), str(all_dates[-1]))
        logger.info(f"MarketSnapshotEngine.rebuild_history() 完成: "
                    f"{n_dates}个Snapshot, {date_range[0]} ~ {date_range[1]}")

        return {"n_dates": n_dates, "date_range": date_range}

    @classmethod
    def _fill_hot_sectors(cls, snapshot: MarketSnapshot, date_str: str = None):
        try:
            from engines.ecology.rotation_engine import RotationEngine
            hot = RotationEngine.get_hot_industries(n=5)
            if hot:
                snapshot.hot_sectors = hot
        except Exception:
            pass
