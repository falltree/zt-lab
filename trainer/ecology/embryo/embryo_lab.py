import gc
import json
import random
import numpy as np
import polars as pl
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date, timedelta
from core.logger import Logger
from core.path_guard import PathGuard
from trainer.features.feature_store import FeatureStore

logger = Logger.get_logger("embryo_lab", "trainhub")

@dataclass
class FeatureGenome:
    genome_id: str
    features: List[str]
    weights: Dict[str, float] = field(default_factory=dict)
    fitness: float = 0.0
    fitness_details: Dict[str, float] = field(default_factory=dict)
    created_at: str = ""
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not self.weights:
            for f in self.features:
                self.weights[f] = random.uniform(-1.0, 1.0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureGenome":
        return cls(**d)


class EmbryoLab:

    MIN_FEATURES = 5
    MAX_FEATURES = 20
    DEFAULT_N_EMBRYOS = 5000
    SURVIVAL_RATE = 0.20
    IC_THRESHOLD = 0.02
    TRAIN_LOOKBACK_DAYS = 730

    def __init__(self, store_root: str = None):
        self._store = FeatureStore(root_dir=store_root)

    def generate_embryos(self, n_embryos: int = None, available_features: List[str] = None) -> List[FeatureGenome]:
        n_embryos = n_embryos or self.DEFAULT_N_EMBRYOS

        if available_features is None:
            available_features = self._store.get_all_feature_names()

        if len(available_features) < self.MIN_FEATURES:
            logger.error(f"Not enough features: {len(available_features)} < {self.MIN_FEATURES}")
            return []

        logger.info(f"Generating {n_embryos} embryos from {len(available_features)} features...")

        embryos = []
        for i in range(n_embryos):
            n_features = random.randint(self.MIN_FEATURES, min(self.MAX_FEATURES, len(available_features)))
            selected = random.sample(available_features, n_features)
            genome_id = f"embryo_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i:04d}"
            embryo = FeatureGenome(
                genome_id=genome_id,
                features=selected,
            )
            embryos.append(embryo)

        logger.info(f"Generated {len(embryos)} embryos")
        return embryos

    def evaluate_embryos_chunked(
        self,
        embryos: List[FeatureGenome],
        label_df: pl.DataFrame,
        feature_store: FeatureStore = None,
        universe_symbols: set = None,
    ) -> List[FeatureGenome]:
        store = feature_store or self._store
        if not embryos:
            return []

        all_features = set()
        for e in embryos:
            all_features.update(e.features)
        all_features = list(all_features)

        if universe_symbols is not None:
            before = label_df.height
            label_df = label_df.filter(pl.col("symbol").is_in(universe_symbols))
            logger.info(f"  Label universe filter: {before} → {label_df.height} rows")

        latest_date = label_df["date"].max()
        cutoff_date = latest_date - timedelta(days=self.TRAIN_LOOKBACK_DAYS)
        before = label_df.height
        label_df = label_df.filter(pl.col("date") >= cutoff_date)
        logger.info(f"  Label date filter (last {self.TRAIN_LOOKBACK_DAYS} days): {before} → {label_df.height} rows")

        if label_df.is_empty():
            logger.error("No label data after filtering")
            return embryos

        logger.info(f"Loading {len(all_features)} features for {len(embryos)} embryos (predicate pushdown)...")

        feature_df = store.load_features(all_features, label_df=label_df)
        if feature_df is None or feature_df.is_empty():
            logger.error("Failed to load features from store")
            return embryos

        logger.info(f"  Feature data loaded: {feature_df.height} rows, {len(feature_df.columns)} cols")

        if "future_return" not in feature_df.columns:
            ret_col = None
            for col in ["future_return", "future_return_5d", "future_return_1d"]:
                if col in label_df.columns:
                    ret_col = col
                    break
            if ret_col is None:
                logger.error("No return column found in label data")
                return embryos
            feature_df = feature_df.join(
                label_df.select(["symbol", "date", ret_col]),
                on=["symbol", "date"],
                how="inner",
            )
            feature_df = feature_df.rename({ret_col: "future_return"})

        feature_df = feature_df.sort("date")
        dates = feature_df["date"].unique().sort().to_list()
        logger.info(f"Feature data: {len(feature_df)} rows, {len(dates)} dates")

        n_embryos = len(embryos)
        embryo_ic_sums = np.zeros(n_embryos)
        embryo_ic_sq_sums = np.zeros(n_embryos)
        embryo_ic_counts = np.zeros(n_embryos, dtype=int)
        embryo_ic_positive_counts = np.zeros(n_embryos, dtype=int)

        feature_arrays = {}
        for feat in all_features:
            if feat in feature_df.columns:
                feature_arrays[feat] = feature_df[feat].fill_null(0).to_numpy()

        future_return = feature_df["future_return"].fill_null(0).to_numpy()
        date_col = feature_df["date"].to_numpy()

        unique_dates, date_indices = np.unique(date_col, return_inverse=True)
        n_dates = len(unique_dates)

        logger.info(f"Computing IC for {n_embryos} embryos across {n_dates} dates...")

        for d_idx in range(n_dates):
            mask = date_indices == d_idx
            if mask.sum() < 50:
                continue

            ret_d = future_return[mask]
            ret_rank = self._rank_1d(ret_d)

            for e_idx, embryo in enumerate(embryos):
                score = np.zeros(mask.sum())
                for feat in embryo.features:
                    if feat in feature_arrays:
                        feat_vals = feature_arrays[feat][mask]
                        w = embryo.weights.get(feat, 0.0)
                        score += w * feat_vals

                score_rank = self._rank_1d(score)
                n_valid = len(score_rank)
                if n_valid < 50:
                    continue

                ic = np.corrcoef(score_rank, ret_rank)[0, 1]
                if np.isnan(ic):
                    continue

                embryo_ic_sums[e_idx] += ic
                embryo_ic_sq_sums[e_idx] += ic * ic
                embryo_ic_counts[e_idx] += 1
                if ic > 0:
                    embryo_ic_positive_counts[e_idx] += 1

            if (d_idx + 1) % 50 == 0:
                logger.info(f"  Processed {d_idx + 1}/{n_dates} dates")

        for e_idx, embryo in enumerate(embryos):
            n = embryo_ic_counts[e_idx]
            if n > 0:
                mean_ic = embryo_ic_sums[e_idx] / n
                ic_std = np.sqrt(max(0, embryo_ic_sq_sums[e_idx] / n - mean_ic ** 2))
                ic_ir = mean_ic / (ic_std + 1e-10)
                ic_hit_rate = embryo_ic_positive_counts[e_idx] / n

                embryo.fitness = mean_ic
                embryo.fitness_details = {
                    "mean_ic": float(mean_ic),
                    "ic_ir": float(ic_ir),
                    "ic_hit_rate": float(ic_hit_rate),
                    "n_dates": int(n),
                    "ic_std": float(ic_std),
                }
            else:
                embryo.fitness = -999.0
                embryo.fitness_details = {"mean_ic": -999.0, "n_dates": 0}

        del feature_df, feature_arrays, future_return, date_col
        gc.collect()

        logger.info(f"Evaluation complete for {n_embryos} embryos")
        return embryos

    @staticmethod
    def _rank_1d(arr: np.ndarray) -> np.ndarray:
        temp = arr.argsort().argsort().astype(np.float64)
        return temp / (len(temp) - 1 + 1e-10)

    def select_seeds(self, embryos: List[FeatureGenome], survival_rate: float = None) -> List[FeatureGenome]:
        survival_rate = survival_rate or self.SURVIVAL_RATE

        valid = [e for e in embryos if e.fitness > -999.0 and e.fitness_details.get("mean_ic", -999) >= self.IC_THRESHOLD]
        valid.sort(key=lambda e: e.fitness, reverse=True)

        n_survive = max(1, int(len(valid) * survival_rate))
        seeds = valid[:n_survive]

        logger.info(f"Selection: {len(embryos)} embryos -> {len(valid)} valid -> {len(seeds)} seeds (top {survival_rate:.0%})")

        if seeds:
            logger.info(f"  Best seed: IC={seeds[0].fitness:.4f}, IR={seeds[0].fitness_details.get('ic_ir', 0):.2f}")
            logger.info(f"  Worst seed: IC={seeds[-1].fitness:.4f}")

        return seeds

    def run(
        self,
        n_embryos: int = None,
        label_df: pl.DataFrame = None,
        available_features: List[str] = None,
        universe_symbols: set = None,
    ) -> List[FeatureGenome]:
        logger.info("=" * 60)
        logger.info("Alpha Embryo Lab")
        logger.info("=" * 60)

        embryos = self.generate_embryos(n_embryos, available_features)
        if not embryos:
            return []

        if label_df is None:
            label_df = self._load_labels()
        if label_df is None or label_df.is_empty():
            logger.error("No label data available")
            return []

        embryos = self.evaluate_embryos_chunked(embryos, label_df, universe_symbols=universe_symbols)
        seeds = self.select_seeds(embryos)

        self._save_seeds(seeds)

        logger.info(f"Embryo Lab complete: {len(seeds)} Alpha Seeds generated")
        return seeds

    def _load_labels(self) -> Optional[pl.DataFrame]:
        label_path = PathGuard.get_project_root() / "storage" / "cache" / "features" / "labels" / "data.parquet"
        if not label_path.exists():
            logger.warning(f"Label data not found at {label_path}")
            return None
        return PathGuard.read_parquet(label_path)

    def _save_seeds(self, seeds: List[FeatureGenome]):
        if not seeds:
            return

        seed_dir = PathGuard.get_project_root() / "storage" / "evolution" / "seeds"
        PathGuard.ensure_dir(seed_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        data = {
            "timestamp": timestamp,
            "n_seeds": len(seeds),
            "seeds": [s.to_dict() for s in seeds],
        }

        out_path = seed_dir / f"seeds_{timestamp}.json"
        PathGuard.write_bytes(out_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"  Saved {len(seeds)} seeds to {out_path}")

    @staticmethod
    def load_seeds() -> List[FeatureGenome]:
        seed_dir = PathGuard.get_project_root() / "storage" / "evolution" / "seeds"
        if not seed_dir.exists():
            return []

        seed_files = sorted(seed_dir.glob("seeds_*.json"))
        if not seed_files:
            return []

        data = json.loads(PathGuard.read_bytes(seed_files[-1]).decode("utf-8"))
        return [FeatureGenome.from_dict(s) for s in data.get("seeds", [])]
