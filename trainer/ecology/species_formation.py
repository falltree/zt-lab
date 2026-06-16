import gc
import json
import polars as pl
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.ecology.embryo.embryo_lab import FeatureGenome

logger = Logger.get_logger("species_formation", "trainhub")

@dataclass
class Species:
    species_id: str
    display_name: str
    member_ids: List[str] = field(default_factory=list)
    member_features: List[List[str]] = field(default_factory=list)
    core_features: List[str] = field(default_factory=list)
    feature_profile: Dict[str, float] = field(default_factory=dict)
    n_members: int = 0
    avg_fitness: float = 0.0
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.n_members = len(self.member_ids)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Species":
        return cls(**d)


class SpeciesFormation:

    MIN_SPECIES_SIZE = 3
    SIMILARITY_WEIGHTS = {"feature": 0.40, "holding": 0.30, "correlation": 0.30}

    def form_species(
        self,
        seeds: List[FeatureGenome],
        feature_df: pl.DataFrame = None,
        label_df: pl.DataFrame = None,
    ) -> List[Species]:
        if len(seeds) < self.MIN_SPECIES_SIZE:
            logger.warning(f"Not enough seeds for species formation: {len(seeds)} < {self.MIN_SPECIES_SIZE}")
            return []

        logger.info(f"Forming species from {len(seeds)} seeds...")

        feature_sim = self._compute_feature_similarity(seeds)
        logger.info(f"  Feature similarity computed: {feature_sim.shape}")

        holding_sim = self._compute_holding_similarity(seeds, feature_df, label_df)
        logger.info(f"  Holding similarity computed: {holding_sim.shape}")

        combined_sim = (
            self.SIMILARITY_WEIGHTS["feature"] * feature_sim +
            self.SIMILARITY_WEIGHTS["holding"] * holding_sim +
            self.SIMILARITY_WEIGHTS["correlation"] * feature_sim
        )

        distance = 1.0 - combined_sim

        clusters = self._hierarchical_cluster(distance, seeds)
        logger.info(f"  Formed {len(clusters)} clusters")

        species_list = self._create_species(clusters, seeds)
        logger.info(f"  Created {len(species_list)} species")

        self._save_species(species_list)

        return species_list

    def _compute_feature_similarity(self, seeds: List[FeatureGenome]) -> np.ndarray:
        n = len(seeds)
        sim = np.zeros((n, n))

        feature_sets = [set(s.features) for s in seeds]

        for i in range(n):
            for j in range(i + 1, n):
                intersection = len(feature_sets[i] & feature_sets[j])
                union = len(feature_sets[i] | feature_sets[j])
                jaccard = intersection / (union + 1e-10)
                sim[i, j] = jaccard
                sim[j, i] = jaccard
            sim[i, i] = 1.0

        return sim

    def _compute_holding_similarity(
        self,
        seeds: List[FeatureGenome],
        feature_df: pl.DataFrame,
        label_df: pl.DataFrame,
    ) -> np.ndarray:
        n = len(seeds)
        sim = np.eye(n)

        if feature_df is None or label_df is None:
            logger.info("  No feature/label data, using feature similarity as proxy for holding similarity")
            return self._compute_feature_similarity(seeds)

        return sim

    def _hierarchical_cluster(self, distance: np.ndarray, seeds: List[FeatureGenome]) -> List[List[int]]:
        n = len(seeds)
        clusters = [[i] for i in range(n)]
        active = list(range(n))

        max_distance = float(np.percentile(distance[distance > 0], 25))

        while len(active) > 1:
            min_dist = float("inf")
            merge_pair = (-1, -1)

            for idx_a in range(len(active)):
                for idx_b in range(idx_a + 1, len(active)):
                    a = active[idx_a]
                    b = active[idx_b]

                    dist = 0.0
                    count = 0
                    for i in clusters[a]:
                        for j in clusters[b]:
                            dist += distance[i, j]
                            count += 1
                    dist /= count

                    if dist < min_dist:
                        min_dist = dist
                        merge_pair = (idx_a, idx_b)

            if min_dist > max_distance:
                break

            a_idx = merge_pair[0]
            b_idx = merge_pair[1]

            clusters[active[a_idx]].extend(clusters[active[b_idx]])
            active.pop(b_idx)

        result = [clusters[i] for i in active if len(clusters[i]) >= self.MIN_SPECIES_SIZE]

        if not result:
            result = [list(range(n))]

        return result

    def _create_species(self, clusters: List[List[int]], seeds: List[FeatureGenome]) -> List[Species]:
        species_list = []

        for cluster_idx, member_indices in enumerate(clusters):
            members = [seeds[i] for i in member_indices]

            feature_counts = {}
            for m in members:
                for f in m.features:
                    feature_counts[f] = feature_counts.get(f, 0) + 1

            core_features = [
                f for f, c in sorted(feature_counts.items(), key=lambda x: -x[1])
                if c >= len(members) * 0.15
            ][:15]

            feature_profile = {
                f: c / len(members)
                for f, c in sorted(feature_counts.items(), key=lambda x: -x[1])[:20]
            }

            avg_fitness = np.mean([m.fitness for m in members])

            name = self._auto_label(cluster_idx, core_features, feature_profile)

            species = Species(
                species_id=f"species_{cluster_idx:03d}_{datetime.now().strftime('%Y%m%d')}",
                display_name=name,
                member_ids=[m.genome_id for m in members],
                member_features=[m.features for m in members],
                core_features=core_features,
                feature_profile=feature_profile,
                avg_fitness=float(avg_fitness),
            )
            species_list.append(species)

        return species_list

    def _auto_label(self, cluster_idx: int, core_features: List[str], feature_profile: Dict[str, float]) -> str:
        theme_keywords = {
            "Theme": ["theme_heat", "concept_rank", "theme_strength", "theme_acceleration",
                       "theme_volume_expansion", "theme_rotation_speed"],
            "Momentum": ["slope_5", "slope_10", "acceleration", "adtm", "momentum",
                          "rsi", "macd_slope"],
            "Volatility": ["bb", "band_width", "cci", "volatility", "boll",
                            "vol_slope", "ub", "lb"],
            "Value": ["pe_rank", "pb_rank", "quality_rank", "valuation"],
            "Trend": ["pdi", "mdi", "adx", "zl", "trend", "ma_gap"],
            "Volume": ["vol", "mavol", "volume", "liquidity", "turnover"],
            "Reversion": ["rsi_rank", "kdj", "k_rank", "d_rank", "cci_rank",
                           "reversion", "mean_revert"],
            "SmallCap": ["size_rank", "smallcap", "micro_cap", "float_cap"],
            "Industry": ["industry_strength", "industry_rank", "industry_momentum",
                          "industry_return"],
        }

        scores = {}
        for theme, keywords in theme_keywords.items():
            score = 0.0
            for feat in core_features:
                for kw in keywords:
                    if kw in feat.lower():
                        score += feature_profile.get(feat, 0.5)
            scores[theme] = score

        if not scores or max(scores.values()) == 0:
            return f"Alpha-{cluster_idx:02d}"

        top_theme = max(scores, key=scores.get)
        sorted_themes = sorted(scores, key=scores.get, reverse=True)
        second_theme = sorted_themes[1] if len(sorted_themes) > 1 else ""

        sig_feature = ""
        for feat in core_features[:3]:
            clean = feat.replace("cs_", "").replace("decay_", "").replace("sig_", "").replace("ev_", "").replace("inter_", "")
            if clean and len(clean) <= 12:
                sig_feature = clean
                break

        if second_theme and scores[second_theme] > scores[top_theme] * 0.5:
            label = f"{top_theme}-{second_theme}"
        else:
            label = top_theme

        if sig_feature:
            return f"{label}-{sig_feature}"
        return f"{label}-{cluster_idx:02d}"

    def _save_species(self, species_list: List[Species]):
        if not species_list:
            return

        species_dir = PathGuard.get_project_root() / "storage" / "evolution" / "species"
        PathGuard.ensure_dir(species_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        data = {
            "timestamp": timestamp,
            "n_species": len(species_list),
            "species": [s.to_dict() for s in species_list],
        }

        out_path = species_dir / f"species_{timestamp}.json"
        PathGuard.write_bytes(out_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"  Saved {len(species_list)} species to {out_path}")

    @staticmethod
    def load_species() -> List[Species]:
        species_dir = PathGuard.get_project_root() / "storage" / "evolution" / "species"
        if not species_dir.exists():
            return []

        species_files = sorted(species_dir.glob("species_*.json"))
        if not species_files:
            return []

        data = json.loads(PathGuard.read_bytes(species_files[-1]).decode("utf-8"))
        return [Species.from_dict(s) for s in data.get("species", [])]
