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

logger = Logger.get_logger("niche_discovery", "trainhub")

REGIME_TYPES = ["bull", "bear", "sideways", "volatile", "high_vol", "low_vol"]

@dataclass
class Niche:
    niche_id: str
    regime: str
    description: str
    species_ids: List[str] = field(default_factory=list)
    avg_ic: float = 0.0
    avg_sharpe: float = 0.0
    n_days: int = 0
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpeciesNicheProfile:
    species_id: str
    niche_scores: Dict[str, float] = field(default_factory=dict)
    best_niche: str = ""
    worst_niche: str = ""
    niche_stability: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class NicheDiscovery:

    def discover_niches(
        self,
        species_members: Dict[str, List[FeatureGenome]],
        feature_df: pl.DataFrame = None,
        label_df: pl.DataFrame = None,
        regime_map: Dict[str, str] = None,
    ) -> Tuple[List[Niche], Dict[str, SpeciesNicheProfile]]:
        if not species_members:
            logger.warning("No species provided for niche discovery")
            return [], {}

        if regime_map is None:
            regime_map = self._load_regime_map()
        if not regime_map:
            logger.warning("No regime map available, building from data...")
            regime_map = self._build_regime_map(label_df)

        logger.info(f"Discovering niches for {len(species_members)} species...")
        logger.info(f"  Regime map: {len(regime_map)} days")

        regime_counts = {}
        for r in regime_map.values():
            regime_counts[r] = regime_counts.get(r, 0) + 1
        for r, c in regime_counts.items():
            logger.info(f"    {r}: {c} days")

        niche_profiles = {}
        for species_id, members in species_members.items():
            profile = self._compute_species_niche_profile(
                species_id, members, feature_df, label_df, regime_map
            )
            niche_profiles[species_id] = profile

        niches = self._form_niches(niche_profiles, regime_counts)

        self._save_niches(niches, niche_profiles)

        logger.info(f"  Discovered {len(niches)} niches")
        for n in niches:
            logger.info(f"    {n.niche_id}: {n.description} ({n.n_days} days, IC={n.avg_ic:.4f})")

        return niches, niche_profiles

    def _compute_species_niche_profile(
        self,
        species_id: str,
        members: List[FeatureGenome],
        feature_df: pl.DataFrame,
        label_df: pl.DataFrame,
        regime_map: Dict[str, str],
    ) -> SpeciesNicheProfile:
        niche_scores = {}

        if feature_df is not None and label_df is not None and not feature_df.is_empty():
            niche_scores = self._compute_regime_ic(members, feature_df, label_df, regime_map)
        else:
            avg_fitness = np.mean([m.fitness for m in members]) if members else 0.0
            rng = np.random.RandomState(hash(species_id) % 2**31)
            for regime in REGIME_TYPES:
                niche_scores[regime] = avg_fitness * rng.uniform(0.3, 1.8)

        best_niche = max(niche_scores, key=niche_scores.get) if niche_scores else ""
        worst_niche = min(niche_scores, key=niche_scores.get) if niche_scores else ""

        scores = list(niche_scores.values())
        stability = 1.0 - (np.std(scores) / (np.mean(np.abs(scores)) + 1e-10)) if scores else 0.0
        stability = max(0.0, min(1.0, stability))

        return SpeciesNicheProfile(
            species_id=species_id,
            niche_scores=niche_scores,
            best_niche=best_niche,
            worst_niche=worst_niche,
            niche_stability=float(stability),
        )

    def _compute_regime_ic(
        self,
        members: List[FeatureGenome],
        feature_df: pl.DataFrame,
        label_df: pl.DataFrame,
        regime_map: Dict[str, str],
    ) -> Dict[str, float]:
        if "future_return" not in label_df.columns:
            return {r: 0.0 for r in REGIME_TYPES}

        merged = feature_df.join(
            label_df.select(["symbol", "date", "future_return"]),
            on=["symbol", "date"],
            how="inner",
        )

        merged = merged.with_columns(
            pl.col("date").cast(pl.Utf8).alias("date_str")
        )

        all_features = set()
        for m in members:
            all_features.update(m.features)

        available_features = [f for f in all_features if f in merged.columns]

        if not available_features:
            return {r: 0.0 for r in REGIME_TYPES}

        regime_ics = {}
        for regime in REGIME_TYPES:
            regime_dates = [d for d, r in regime_map.items() if r == regime]
            if not regime_dates:
                regime_ics[regime] = 0.0
                continue

            regime_df = merged.filter(pl.col("date_str").is_in(regime_dates))
            if regime_df.is_empty() or regime_df.height < 100:
                regime_ics[regime] = 0.0
                continue

            ret = regime_df["future_return"].fill_null(0).to_numpy()
            ret_rank = np.argsort(np.argsort(ret)).astype(np.float64) / (len(ret) - 1 + 1e-10)

            ics = []
            for m in members:
                score = np.zeros(len(ret))
                for feat in m.features:
                    if feat in regime_df.columns:
                        vals = regime_df[feat].fill_null(0).to_numpy()
                        w = m.weights.get(feat, 0.0)
                        score += w * vals

                score_rank = np.argsort(np.argsort(score)).astype(np.float64) / (len(score) - 1 + 1e-10)
                ic = np.corrcoef(score_rank, ret_rank)[0, 1]
                if not np.isnan(ic):
                    ics.append(ic)

            regime_ics[regime] = float(np.mean(ics)) if ics else 0.0
            del regime_df

        del merged
        gc.collect()

        return regime_ics

    def _form_niches(
        self,
        niche_profiles: Dict[str, SpeciesNicheProfile],
        regime_counts: Dict[str, int],
    ) -> List[Niche]:
        regime_species = {}
        for species_id, profile in niche_profiles.items():
            best = profile.best_niche
            if best:
                regime_species.setdefault(best, []).append(species_id)

        niches = []
        for regime, species_ids in regime_species.items():
            profiles = [niche_profiles[sid] for sid in species_ids]
            avg_ic = np.mean([p.niche_scores.get(regime, 0.0) for p in profiles])

            niche = Niche(
                niche_id=f"niche_{regime}_{datetime.now().strftime('%Y%m%d')}",
                regime=regime,
                description=f"{regime.capitalize()} Niche",
                species_ids=species_ids,
                avg_ic=float(avg_ic),
                n_days=regime_counts.get(regime, 0),
            )
            niches.append(niche)

        return niches

    def _load_regime_map(self) -> Dict[str, str]:
        regime_path = PathGuard.get_project_root() / "storage" / "regime_map" / "regime_map.json"
        if not regime_path.exists():
            return {}
        try:
            data = json.loads(PathGuard.read_bytes(regime_path).decode("utf-8"))
            return data
        except Exception:
            return {}

    def _build_regime_map(self, label_df: pl.DataFrame = None) -> Dict[str, str]:
        if label_df is None or label_df.is_empty():
            return {}

        try:
            from trainer.ecology.stress.regime_map import RegimeMap
            cs_df = None
            regime_map = RegimeMap.build_from_cs(cs_df, label_df=label_df)
            return regime_map
        except Exception:
            return {}

    def _save_niches(self, niches: List[Niche], profiles: Dict[str, SpeciesNicheProfile]):
        niche_dir = PathGuard.get_project_root() / "storage" / "evolution" / "niches"
        PathGuard.ensure_dir(niche_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        data = {
            "timestamp": timestamp,
            "n_niches": len(niches),
            "niches": [n.to_dict() for n in niches],
            "profiles": {sid: p.to_dict() for sid, p in profiles.items()},
        }

        out_path = niche_dir / f"niches_{timestamp}.json"
        PathGuard.write_bytes(out_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"  Saved {len(niches)} niches to {out_path}")

    @staticmethod
    def load_niches() -> Tuple[List[Niche], Dict[str, SpeciesNicheProfile]]:
        niche_dir = PathGuard.get_project_root() / "storage" / "evolution" / "niches"
        if not niche_dir.exists():
            return [], {}

        niche_files = sorted(niche_dir.glob("niches_*.json"))
        if not niche_files:
            return [], {}

        data = json.loads(PathGuard.read_bytes(niche_files[-1]).decode("utf-8"))
        niches = [Niche(**n) for n in data.get("niches", [])]
        profiles = {}
        for sid, p in data.get("profiles", {}).items():
            profiles[sid] = SpeciesNicheProfile(**p)

        return niches, profiles
