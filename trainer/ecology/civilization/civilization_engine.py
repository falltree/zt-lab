import gc
import json
import numpy as np
import polars as pl
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.ecology.embryo.embryo_lab import FeatureGenome
from trainer.ecology.species_formation import Species, SpeciesFormation
from trainer.ecology.niche_discovery import Niche, SpeciesNicheProfile, NicheDiscovery

logger = Logger.get_logger("civilization_engine", "trainhub")

@dataclass
class CivilizationState:
    species_allocations: Dict[str, float] = field(default_factory=dict)
    regime: str = "sideways"
    risk_appetite: str = "neutral"
    total_species: int = 0
    active_species: int = 0
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict:
        return asdict(self)


class CivilizationEngine:

    DEFAULT_CORE_RATIO = 0.65
    MIN_SPECIES_WEIGHT = 0.005
    MAX_SPECIES_WEIGHT = 0.40

    def allocate(
        self,
        species_list: List[Species],
        niche_profiles: Dict[str, SpeciesNicheProfile],
        regime: str = "sideways",
        risk_appetite: str = "neutral",
        risk_confidence: float = 0.5,
    ) -> CivilizationState:
        if not species_list:
            logger.warning("No species for civilization allocation")
            return CivilizationState(regime=regime, risk_appetite=risk_appetite)

        logger.info(f"Civilization allocation: {len(species_list)} species, regime={regime}, risk={risk_appetite}")

        raw_weights = {}
        for species in species_list:
            profile = niche_profiles.get(species.species_id)
            if profile is None:
                raw_weights[species.species_id] = species.avg_fitness
                continue

            niche_score = profile.niche_scores.get(regime, 0.0)
            stability = profile.niche_stability
            fitness = species.avg_fitness

            weight = niche_score * 0.50 + fitness * 0.30 + stability * 0.20
            raw_weights[species.species_id] = weight

        if not raw_weights:
            return CivilizationState(regime=regime, risk_appetite=risk_appetite)

        total = sum(max(0, w) for w in raw_weights.values())
        if total < 1e-10:
            n = len(raw_weights)
            allocations = {sid: 1.0 / n for sid in raw_weights}
        else:
            allocations = {}
            for sid, w in raw_weights.items():
                alloc = max(0, w) / total
                allocations[sid] = alloc

        allocations = self._apply_risk_adjustment(allocations, risk_appetite, risk_confidence, niche_profiles)
        allocations = self._normalize_allocations(allocations)

        n_active = sum(1 for w in allocations.values() if w >= self.MIN_SPECIES_WEIGHT)

        state = CivilizationState(
            species_allocations=allocations,
            regime=regime,
            risk_appetite=risk_appetite,
            total_species=len(species_list),
            active_species=n_active,
        )

        logger.info(f"  Allocation: {n_active}/{len(species_list)} active species")
        top3 = sorted(allocations.items(), key=lambda x: -x[1])[:3]
        for sid, w in top3:
            logger.info(f"    {sid}: {w:.1%}")

        self._save_civilization_state(state)

        return state

    def _apply_risk_adjustment(
        self,
        allocations: Dict[str, float],
        risk_appetite: str,
        risk_confidence: float,
        niche_profiles: Dict[str, SpeciesNicheProfile],
    ) -> Dict[str, float]:
        adjusted = {}

        for sid, weight in allocations.items():
            profile = niche_profiles.get(sid)
            if profile is None:
                adjusted[sid] = weight
                continue

            if risk_appetite == "risk_on":
                bull_score = profile.niche_scores.get("bull", 0.0)
                volatile_score = profile.niche_scores.get("volatile", 0.0)
                aggression_bonus = (bull_score + volatile_score) * 0.2 * risk_confidence
                adjusted[sid] = weight * (1.0 + aggression_bonus)
            elif risk_appetite == "risk_off":
                bear_score = profile.niche_scores.get("bear", 0.0)
                sideways_score = profile.niche_scores.get("sideways", 0.0)
                defense_bonus = (bear_score + sideways_score) * 0.2 * risk_confidence
                adjusted[sid] = weight * (1.0 + defense_bonus)
            else:
                adjusted[sid] = weight

        return adjusted

    def _normalize_allocations(self, allocations: Dict[str, float]) -> Dict[str, float]:
        for sid in allocations:
            allocations[sid] = max(self.MIN_SPECIES_WEIGHT, min(self.MAX_SPECIES_WEIGHT, allocations[sid]))

        total = sum(allocations.values())
        if total > 0:
            allocations = {sid: w / total for sid, w in allocations.items()}

        return allocations

    def compute_top20(
        self,
        species_list: List[Species],
        allocations: Dict[str, float],
        feature_df: pl.DataFrame,
        label_df: pl.DataFrame = None,
        n: int = 20,
        universe_symbols: set = None,
    ) -> pl.DataFrame:
        if feature_df.is_empty() or not species_list:
            return pl.DataFrame()

        all_scores = {}
        dates = sorted(feature_df["date"].unique().to_list())
        latest_date = dates[-1]
        latest_df = feature_df.filter(pl.col("date") == latest_date)

        if latest_df.is_empty():
            return pl.DataFrame()

        if universe_symbols is not None:
            before = latest_df.height
            latest_df = latest_df.filter(pl.col("symbol").is_in(universe_symbols))
            logger.info(f"  Top20 universe filter: {before} → {latest_df.height} symbols")

        symbols = latest_df["symbol"].to_list()
        scores = np.zeros(len(symbols))

        best_species_idx = np.zeros(len(symbols), dtype=int)
        best_species_contrib = np.full(len(symbols), -np.inf)

        sorted_species = sorted(
            [(sp, allocations.get(sp.species_id, 0.0)) for sp in species_list],
            key=lambda x: -x[1]
        )

        n_active = sum(1 for _, a in sorted_species if a >= self.MIN_SPECIES_WEIGHT)
        n_top = max(3, int(n_active * 0.5))
        top_species = [(sp, alloc) for sp, alloc in sorted_species[:n_top] if alloc >= self.MIN_SPECIES_WEIGHT]

        logger.info(f"  Top20 using top {len(top_species)}/{n_active} species by allocation:")
        for sp, alloc in top_species:
            logger.info(f"    {sp.species_id} ({sp.display_name}): alloc={alloc:.4f}")

        for sp_idx, (species, alloc) in enumerate(top_species):
            species_score = np.zeros(len(symbols))
            for member_feat in species.member_features:
                member_score = np.zeros(len(symbols))
                for feat in member_feat:
                    if feat in latest_df.columns:
                        vals = latest_df[feat].fill_null(0).to_numpy()
                        member_score += vals

                n_feat = len(member_feat)
                if n_feat > 0:
                    species_score += member_score / n_feat

            n_members = len(species.member_features)
            if n_members > 0:
                species_score /= n_members

            weighted_score = alloc * species_score
            scores += weighted_score

            better = weighted_score > best_species_contrib
            best_species_idx = np.where(better, sp_idx, best_species_idx)
            best_species_contrib = np.where(better, weighted_score, best_species_contrib)

        species_id_list = [top_species[i][0].species_id if i < len(top_species) else "" for i in best_species_idx]
        species_name_list = [top_species[i][0].display_name if i < len(top_species) else "" for i in best_species_idx]

        result = pl.DataFrame({
            "symbol": symbols,
            "alpha_score": scores,
            "species_id": species_id_list,
            "species_name": species_name_list,
        }).with_columns(
            pl.col("alpha_score").rank(method="ordinal", descending=True).alias("rank")
        )

        top20 = result.filter(pl.col("rank") <= n).sort("rank")

        return top20

    def _save_civilization_state(self, state: CivilizationState):
        civ_dir = PathGuard.get_project_root() / "storage" / "evolution" / "civilization"
        PathGuard.ensure_dir(civ_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        data = state.to_dict()

        out_path = civ_dir / f"civilization_{timestamp}.json"
        PathGuard.write_bytes(out_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))

        latest_path = civ_dir / "latest.json"
        PathGuard.write_bytes(latest_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))

    @staticmethod
    def load_latest_state() -> Optional[CivilizationState]:
        latest_path = PathGuard.get_project_root() / "storage" / "evolution" / "civilization" / "latest.json"
        if not latest_path.exists():
            return None
        try:
            data = json.loads(PathGuard.read_bytes(latest_path).decode("utf-8"))
            return CivilizationState(**data)
        except Exception:
            return None
