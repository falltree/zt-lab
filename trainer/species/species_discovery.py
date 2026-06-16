"""Species Discovery - ACOS 2.1-6 C6 物种发现引擎。

基于HDBSCAN三层聚类发现物种:
  Layer1: Feature Similarity (基因组特征相似度)
  Layer2: Prediction Similarity (预测行为相似度)
  Layer3: Holding Similarity (持仓行为相似度)

四种文明策略类型:
  Guardian(守护者): 低波动、高生存、防御型
  Hunter(猎手): 高IC、高集中度、进攻型
  Citizen(公民): 均衡型、广泛适应
  Explorer(探索者): 高换手、高多样性、探索型

灭绝状态: NO_SPECIES — 当没有物种能在当前市场存活时触发。

存储位置: storage/species/species_registry.parquet
"""
import json
from datetime import datetime
from typing import Optional

import hdbscan
import numpy as np
import polars as pl

from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("species_discovery", "trainhub")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STRATEGY_GUARDIAN = "Guardian"
STRATEGY_HUNTER = "Hunter"
STRATEGY_CITIZEN = "Citizen"
STRATEGY_EXPLORER = "Explorer"
NO_SPECIES = "NO_SPECIES"

# HDBSCAN parameters — 自适应参数
_HDBSCAN_MIN_CLUSTER_SIZE = 5
_HDBSCAN_MIN_SAMPLES = 3
_HDBSCAN_CLUSTER_SELECTION_METHOD = "eom"
_HDBSCAN_CLUSTER_SELECTION_EPSILON = 0.0  # 0=不合并, 增大=更多合并

# Similarity weights for three-layer clustering
_SIMILARITY_WEIGHTS = {"feature": 0.30, "prediction": 0.40, "holding": 0.30}

# Strategy classification thresholds
_GUARDIAN_SURVIVAL_THRESHOLD = 0.7
_GUARDIAN_PERFORMANCE_THRESHOLD = 0.55
_HUNTER_PERFORMANCE_THRESHOLD = 0.58
_HUNTER_SURVIVAL_THRESHOLD = 0.65
_EXPLORER_DIVERSITY_THRESHOLD = 0.6

# Extinction thresholds
_EXTINCTION_SURVIVAL_FLOOR = 0.2
_EXTINCTION_ACTIVE_RATIO_FLOOR = 0.1

# SpeciesProfile schema
SPECIES_PROFILE_SCHEMA = {
    "species_id": pl.Utf8,
    "species_name": pl.Utf8,
    "semantic_label": pl.Utf8,
    "semantic_description": pl.Utf8,
    "genome_ids": pl.Utf8,
    "strategy_type": pl.Utf8,
    "species_type": pl.Utf8,  # discovery | engineered (UEG 统一进化门控)
    "survival_score": pl.Float64,
    "performance_score": pl.Float64,
    "era_signature": pl.Utf8,
    "niche_signature": pl.Utf8,
    "niche_distribution": pl.Utf8,
    "niche_performance": pl.Utf8,
    "niche_confidence": pl.Utf8,
    "vitality_distribution": pl.Utf8,
    "birth_date": pl.Utf8,
    "survival_days": pl.Int32,
    "reality_score": pl.Float64,
    "active": pl.Boolean,
}


class SpeciesDiscovery:
    """ACOS 2.1-6 物种发现引擎。

    使用HDBSCAN三层聚类从Embryo中发现稳定的物种，
    并根据生存/表现特征分类为四种文明策略类型。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def discover(cls, embryo_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
        """HDBSCAN聚类发现物种。

        Args:
            embryo_df: Embryo DataFrame，需包含 embryo_id, genome_ids,
                       fitness, ic_mean, turnover, stability 等列。
                       若为None则从embryo registry加载。

        Returns:
            发现的物种DataFrame (SpeciesProfile schema)。
        """
        logger.info("Species discovery started ...")

        if embryo_df is None:
            embryo_df = cls._load_embryo_registry()

        if embryo_df is None or embryo_df.is_empty():
            logger.warning("No embryo data available for species discovery")
            return pl.DataFrame(schema=SPECIES_PROFILE_SCHEMA)

        n_embryos = embryo_df.height
        logger.info(f"  Input: {n_embryos} embryos")

        if n_embryos < _HDBSCAN_MIN_CLUSTER_SIZE:
            logger.warning(
                f"Not enough embryos for clustering: {n_embryos} < {_HDBSCAN_MIN_CLUSTER_SIZE}"
            )
            return pl.DataFrame(schema=SPECIES_PROFILE_SCHEMA)

        # Three-layer similarity
        feature_sim = cls._compute_feature_similarity(embryo_df)
        prediction_sim = cls._compute_prediction_similarity(embryo_df)
        holding_sim = cls._compute_holding_similarity(embryo_df)

        combined_sim = (
            _SIMILARITY_WEIGHTS["feature"] * feature_sim
            + _SIMILARITY_WEIGHTS["prediction"] * prediction_sim
            + _SIMILARITY_WEIGHTS["holding"] * holding_sim
        )

        distance = np.clip(1.0 - combined_sim, 0.0, None)

        # Fill NaN in distance matrix (can arise from empty genome sets or zero-norm metrics)
        nan_mask = np.isnan(distance)
        if nan_mask.any():
            max_dist = np.nanmax(distance) if not np.all(nan_mask) else 1.0
            distance = np.where(nan_mask, max_dist, distance)
            np.fill_diagonal(distance, 0.0)
            logger.info(f"  Filled {int(nan_mask.sum())} NaN values in distance matrix")

        # HDBSCAN clustering
        cluster_labels = cls._hdbscan_cluster(distance)
        unique_labels = set(cluster_labels)
        noise_count = int(np.sum(cluster_labels == -1))
        n_clusters = len(unique_labels - {-1})

        logger.info(
            f"  HDBSCAN: {n_clusters} clusters, {noise_count} noise points"
        )

        if n_clusters == 0:
            logger.warning("HDBSCAN found no clusters, all points are noise")
            return pl.DataFrame(schema=SPECIES_PROFILE_SCHEMA)

        # Build species profiles
        species_df = cls._build_species_profiles(embryo_df, cluster_labels)
        logger.info(f"  Built {species_df.height} species profiles")

        # Classify strategy types
        species_df = cls.classify_strategy_type(species_df)
        logger.info("  Strategy types classified")

        # Auto-name
        names = [cls.auto_name(row) for row in species_df.iter_rows(named=True)]
        species_df = species_df.with_columns(pl.Series("species_name", names))

        # Save
        cls.save_registry(species_df)

        logger.info(f"Species discovery complete: {species_df.height} species")
        return species_df

    @classmethod
    def classify_strategy_type(cls, species_df: pl.DataFrame) -> pl.DataFrame:
        """根据SV/PV分布分类物种策略类型。

        Guardian(守护者): SV高 PV低 — 低波动高生存
        Hunter(猎手): SV低 PV高 — 高集中度进攻型
        Citizen(公民): SV中 PV中 — 均衡型
        Explorer(探索者): 高多样性 — 探索型

        Args:
            species_df: 物种DataFrame，需包含 survival_score, performance_score。

        Returns:
            添加 strategy_type 列的DataFrame。
        """
        if species_df.is_empty():
            return species_df.with_columns(pl.Series("strategy_type", [], dtype=pl.Utf8))

        strategy_types = []
        for row in species_df.iter_rows(named=True):
            sv = row.get("survival_score", 0.0) or 0.0
            pv = row.get("performance_score", 0.0) or 0.0

            # Parse vitality distribution for diversity measure
            vit_dist = cls._parse_json_field(row.get("vitality_distribution", "{}"))
            diversity = vit_dist.get("diversity", 0.5) if isinstance(vit_dist, dict) else 0.5

            if sv >= _GUARDIAN_SURVIVAL_THRESHOLD and pv < _GUARDIAN_PERFORMANCE_THRESHOLD:
                st = STRATEGY_GUARDIAN
            elif pv >= _HUNTER_PERFORMANCE_THRESHOLD and sv < _HUNTER_SURVIVAL_THRESHOLD:
                st = STRATEGY_HUNTER
            elif diversity >= _EXPLORER_DIVERSITY_THRESHOLD:
                st = STRATEGY_EXPLORER
            else:
                st = STRATEGY_CITIZEN

            strategy_types.append(st)

        return species_df.with_columns(pl.Series("strategy_type", strategy_types))

    @classmethod
    def auto_name(cls, species_row: dict) -> str:
        """生成物种名称，格式: "策略类型-因子语义"。

        Args:
            species_row: 单条物种记录 (dict-like)。

        Returns:
            自动生成的名称字符串。
        """
        strategy = species_row.get("strategy_type", STRATEGY_CITIZEN)

        # Strategy type Chinese mapping
        strategy_cn = {
            STRATEGY_GUARDIAN: "守护者",
            STRATEGY_HUNTER: "猎手",
            STRATEGY_CITIZEN: "公民",
            STRATEGY_EXPLORER: "探索者",
        }

        # Extract semantic from genome_ids
        genome_ids_str = species_row.get("genome_ids", "")
        semantic = cls._extract_factor_semantic(genome_ids_str)

        # Also try semantic_label if available
        semantic_label = species_row.get("semantic_label", "")
        if semantic_label:
            semantic = semantic_label

        prefix = strategy_cn.get(strategy, strategy)
        return f"{prefix}-{semantic}"

    @classmethod
    def detect_extinction(
        cls, species_df: pl.DataFrame, market_regime: Optional[dict] = None
    ) -> bool:
        """检测是否进入灭绝状态 (NO_SPECIES)。

        当没有物种能在当前市场环境下存活时触发。

        Args:
            species_df: 物种DataFrame。
            market_regime: 当前市场环境信息 (可选)。

        Returns:
            True 表示进入灭绝状态。
        """
        if species_df.is_empty():
            logger.warning("No species exist — extinction detected")
            return True

        active = species_df.filter(pl.col("active") == True)  # noqa: E712
        if active.is_empty():
            logger.warning("No active species — extinction detected")
            return True

        # Check if any species can survive in current market
        if market_regime is not None:
            survivable = 0
            for row in active.iter_rows(named=True):
                if cls._can_survive_in_market(row, market_regime):
                    survivable += 1

            if survivable == 0:
                logger.warning(
                    "No species can survive in current market — extinction detected"
                )
                return True

        # Check aggregate survival score
        avg_survival = active["survival_score"].mean()
        if avg_survival is not None and avg_survival < _EXTINCTION_SURVIVAL_FLOOR:
            logger.warning(
                f"Average survival score too low ({avg_survival:.3f}) — extinction detected"
            )
            return True

        return False

    @classmethod
    def save_registry(cls, registry_df: pl.DataFrame) -> None:
        """保存物种注册表到parquet文件。

        Args:
            registry_df: 物种DataFrame。
        """
        path = PathGuard.get_species_path("species_registry.parquet")
        PathGuard.write_parquet(registry_df, path)
        logger.info(f"Species registry saved: {registry_df.height} species -> {path}")

    @classmethod
    def load_registry(cls) -> pl.DataFrame:
        """加载物种注册表。

        Returns:
            物种DataFrame，文件不存在时返回空DataFrame。
        """
        path = PathGuard.get_species_path("species_registry.parquet")
        if not PathGuard.exists(path):
            return pl.DataFrame(schema=SPECIES_PROFILE_SCHEMA)
        return PathGuard.read_parquet(path)

    @classmethod
    def stats(cls) -> dict:
        """返回物种发现统计信息。

        Returns:
            包含物种数量、策略分布等统计字典。
        """
        registry = cls.load_registry()
        if registry.is_empty():
            return {
                "total_species": 0,
                "active_species": 0,
                "strategy_distribution": {},
                "avg_survival_score": 0.0,
                "avg_performance_score": 0.0,
                "extinction_risk": True,
            }

        active = registry.filter(pl.col("active") == True)  # noqa: E712
        strategy_dist = (
            active.group_by("strategy_type")
            .agg(pl.len().alias("count"))
            .to_dict(as_series=False)
        )

        return {
            "total_species": registry.height,
            "active_species": active.height,
            "strategy_distribution": dict(
                zip(
                    strategy_dist.get("strategy_type", []),
                    strategy_dist.get("count", []),
                )
            ),
            "avg_survival_score": float(active["survival_score"].mean() or 0.0),
            "avg_performance_score": float(active["performance_score"].mean() or 0.0),
            "extinction_risk": cls.detect_extinction(registry),
        }

    # ------------------------------------------------------------------
    # Internal: similarity computation
    # ------------------------------------------------------------------

    @classmethod
    def _compute_feature_similarity(cls, embryo_df: pl.DataFrame) -> np.ndarray:
        """计算Feature Similarity (基因组语义特征相似度)。

        优先使用genome元数据（source_factor, semantic_label, combo_event因子组合）
        构建语义特征向量，计算cosine相似度。
        如果genome元数据不可用，退化为Jaccard相似度。
        """
        n = embryo_df.height

        # 尝试加载genome元数据构建语义特征
        semantic_features = cls._build_semantic_features(embryo_df)
        if semantic_features is not None and semantic_features.shape[1] >= 3:
            # 使用语义特征的cosine相似度
            norms = np.linalg.norm(semantic_features, axis=1, keepdims=True)
            norms = np.where(norms < 1e-10, 1.0, norms)
            normalized = semantic_features / norms
            sim = normalized @ normalized.T
            return np.clip(sim, 0, 1)

        # Fallback: genome Jaccard
        genome_sets = []
        genome_col = None
        for col in ["genome_list", "genome_ids"]:
            if col in embryo_df.columns:
                genome_col = col
                break

        if genome_col is None:
            return cls._fitness_based_similarity(embryo_df)

        raw_values = embryo_df[genome_col].to_list()
        for val in raw_values:
            if isinstance(val, list):
                genome_sets.append(set(str(v) for v in val))
            elif isinstance(val, str) and val:
                genome_sets.append(set(val.split(",")))
            else:
                genome_sets.append(set())

        # 尝试加载genome元数据丰富特征
        factor_types_map = cls._load_genome_factor_types()
        if factor_types_map:
            factor_sets = []
            for gs in genome_sets:
                ftypes = set()
                for gid in gs:
                    ft = factor_types_map.get(gid)
                    if ft:
                        ftypes.add(ft)
                factor_sets.append(ftypes)

            sim = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    g_inter = len(genome_sets[i] & genome_sets[j])
                    g_union = len(genome_sets[i] | genome_sets[j])
                    g_jaccard = g_inter / (g_union + 1e-10)

                    f_inter = len(factor_sets[i] & factor_sets[j])
                    f_union = len(factor_sets[i] | factor_sets[j])
                    f_jaccard = f_inter / (f_union + 1e-10)

                    combined = 0.3 * g_jaccard + 0.7 * f_jaccard
                    sim[i, j] = combined
                    sim[j, i] = combined
                sim[i, i] = 1.0
        else:
            sim = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    intersection = len(genome_sets[i] & genome_sets[j])
                    union = len(genome_sets[i] | genome_sets[j])
                    jaccard = intersection / (union + 1e-10)
                    sim[i, j] = jaccard
                    sim[j, i] = jaccard
                sim[i, i] = 1.0

        return sim

    @classmethod
    def _build_semantic_features(cls, embryo_df: pl.DataFrame) -> Optional[np.ndarray]:
        """从genome元数据构建语义特征向量。

        特征维度:
        - 因子族覆盖 (10个因子族: DMI/DXQR/ZLCC/RSI/KDJ/CCI/ADTM/VOL/BOLL/MACD)
        - 事件层级覆盖 (4层: L1+2/L3/L4)
        - 策略类型 one-hot (Guardian/Hunter/Citizen/Explorer)
        - SV/PV/fitness 数值特征

        Returns:
            特征矩阵 (n_embryos × n_features), 或 None
        """
        try:
            genome_path = PathGuard.get_genome_path("genome_registry.parquet")
            if not PathGuard.exists(genome_path):
                return None

            genome_df = PathGuard.read_parquet(genome_path)
            if genome_df.is_empty():
                return None

            # 构建 genome_id → 元数据映射
            genome_meta = {}
            factor_families = ["DMI", "DXQR", "ZLCC", "RSI", "KDJ", "CCI", "ADTM", "VOL", "BOLL", "MACD"]

            for row in genome_df.iter_rows(named=True):
                gid = row.get("genome_id", "")
                source = row.get("source_factor", "")
                expr = row.get("expression", "")
                sem_label = row.get("semantic_label", "")

                # 因子族覆盖向量
                family_vec = np.zeros(len(factor_families))
                for idx, fam in enumerate(factor_families):
                    if fam.lower() in source.lower() or fam.lower() in expr.lower():
                        family_vec[idx] = 1.0

                # 事件层级覆盖
                has_l3 = 1.0 if "L3_" in expr or "Critical" in sem_label else 0.0
                has_l4 = 1.0 if "L4_" in expr or "Propagation" in sem_label else 0.0
                has_l12 = 1.0 if has_l3 == 0 and has_l4 == 0 else 0.0

                # fitness
                fitness = float(row.get("fitness_score", 0))

                genome_meta[gid] = {
                    "family_vec": family_vec,
                    "has_l3": has_l3,
                    "has_l4": has_l4,
                    "has_l12": has_l12,
                    "fitness": fitness,
                }

            # 为每个embryo聚合其genome的语义特征
            genome_col = None
            for col in ["genome_list", "genome_ids"]:
                if col in embryo_df.columns:
                    genome_col = col
                    break

            if genome_col is None:
                return None

            features = []
            for val in embryo_df[genome_col].to_list():
                if isinstance(val, list):
                    gids = [str(v) for v in val]
                elif isinstance(val, str) and val:
                    gids = val.split(",")
                else:
                    gids = []

                # 聚合: family_vec取max, 层级取max, fitness取mean
                agg_family = np.zeros(len(factor_families))
                agg_l3, agg_l4, agg_l12 = 0.0, 0.0, 0.0
                fitness_vals = []

                for gid in gids:
                    meta = genome_meta.get(gid)
                    if meta:
                        agg_family = np.maximum(agg_family, meta["family_vec"])
                        agg_l3 = max(agg_l3, meta["has_l3"])
                        agg_l4 = max(agg_l4, meta["has_l4"])
                        agg_l12 = max(agg_l12, meta["has_l12"])
                        fitness_vals.append(meta["fitness"])

                mean_fitness = np.mean(fitness_vals) if fitness_vals else 0.0

                # 拼接特征: [family_vec(10), l3, l4, l12, fitness]
                feat = np.concatenate([
                    agg_family,
                    [agg_l3, agg_l4, agg_l12, mean_fitness]
                ])
                features.append(feat)

            result = np.array(features)
            logger.info(f"  Built semantic features: {result.shape}")
            return result

        except Exception as e:
            logger.warning(f"Failed to build semantic features: {e}")
            return None

    @classmethod
    def _load_genome_factor_types(cls) -> dict[str, str]:
        """从genome注册表加载 genome_id → factor_type 映射"""
        try:
            path = PathGuard.get_genome_path("genome_registry.parquet")
            if not PathGuard.exists(path):
                return {}
            df = PathGuard.read_parquet(path)
            if "genome_id" not in df.columns or "factor_type" not in df.columns:
                return {}
            return dict(df.select("genome_id", "factor_type").iter_rows())
        except Exception:
            return {}

    @classmethod
    def _fitness_based_similarity(cls, embryo_df: pl.DataFrame) -> np.ndarray:
        """基于fitness的高斯核相似度 (当无genome信息时的fallback)"""
        n = embryo_df.height
        if "fitness" not in embryo_df.columns:
            return np.eye(n)

        fitness = embryo_df["fitness"].fill_null(0).to_numpy().reshape(-1, 1)
        from scipy.spatial.distance import pdist, squareform
        dist = squareform(pdist(fitness, metric="euclidean"))
        sigma = np.median(dist[dist > 0]) if np.any(dist > 0) else 1.0
        sigma = max(sigma, 1e-10)
        sim = np.exp(-dist ** 2 / (2 * sigma ** 2))
        return np.clip(sim, 0, 1)

    @classmethod
    def _compute_prediction_similarity(cls, embryo_df: pl.DataFrame) -> np.ndarray:
        """计算Prediction Similarity (预测行为相似度)。

        基于fitness、survival_score、performance_score等指标。
        """
        n = embryo_df.height
        metric_cols = [c for c in ["ic_mean", "turnover", "stability", "fitness",
                                    "survival_score", "performance_score"]
                       if c in embryo_df.columns]

        if not metric_cols:
            return cls._fitness_based_similarity(embryo_df)

        metrics = embryo_df.select(metric_cols).fill_null(0).to_numpy()

        # 过滤掉全零列
        nonzero_mask = np.any(metrics != 0, axis=0)
        if nonzero_mask.sum() == 0:
            return cls._fitness_based_similarity(embryo_df)
        metrics = metrics[:, nonzero_mask]

        if metrics.shape[1] < 1 or n < 2:
            return cls._fitness_based_similarity(embryo_df)

        # Row-wise cosine similarity
        norms = np.linalg.norm(metrics, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        normalized = metrics / norms
        sim = normalized @ normalized.T
        return np.clip(sim, 0, 1)

    @classmethod
    def _compute_holding_similarity(cls, embryo_df: pl.DataFrame) -> np.ndarray:
        """计算Holding Similarity (持仓行为相似度)。

        基于fitness和stage的持仓模式相似度。
        """
        n = embryo_df.height
        holding_cols = [c for c in ["turnover", "stability", "concentration", "fitness"]
                        if c in embryo_df.columns]

        if not holding_cols:
            # Use fitness-based similarity as proxy
            return cls._fitness_based_similarity(embryo_df)

        holding = embryo_df.select(holding_cols).fill_null(0).to_numpy()

        # 过滤掉全零列
        nonzero_mask = np.any(holding != 0, axis=0)
        if nonzero_mask.sum() == 0:
            return cls._fitness_based_similarity(embryo_df)
        holding = holding[:, nonzero_mask]

        # Gaussian kernel similarity
        from scipy.spatial.distance import pdist, squareform

        dist = squareform(pdist(holding, metric="euclidean"))
        sigma = np.median(dist[dist > 0]) if np.any(dist > 0) else 1.0
        sigma = max(sigma, 1e-10)
        sim = np.exp(-dist ** 2 / (2 * sigma ** 2))
        return np.clip(sim, 0, 1)

    # ------------------------------------------------------------------
    # Internal: HDBSCAN clustering
    # ------------------------------------------------------------------

    @classmethod
    def _hdbscan_cluster(cls, distance_matrix: np.ndarray) -> np.ndarray:
        """使用HDBSCAN对距离矩阵进行聚类，自适应调整参数。

        如果默认参数聚类结果太少（<3个聚类），逐步降低min_cluster_size
        直到获得足够的物种多样性。

        Args:
            distance_matrix: n×n 距离矩阵。

        Returns:
            聚类标签数组，-1表示噪声。
        """
        n_points = distance_matrix.shape[0]

        # 自适应: 根据embryo数量调整min_cluster_size
        if n_points >= 400:
            min_cluster_size = max(5, n_points // 60)
        elif n_points >= 200:
            min_cluster_size = max(3, n_points // 50)
        else:
            min_cluster_size = _HDBSCAN_MIN_CLUSTER_SIZE

        min_samples = max(2, min_cluster_size // 2)

        # 尝试聚类，如果聚类太少则降低参数
        for attempt in range(4):
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                metric="precomputed",
                cluster_selection_method=_HDBSCAN_CLUSTER_SELECTION_METHOD,
                cluster_selection_epsilon=_HDBSCAN_CLUSTER_SELECTION_EPSILON,
            )
            clusterer.fit(distance_matrix)
            labels = clusterer.labels_
            n_clusters = len(set(labels) - {-1})

            logger.info(
                f"  HDBSCAN attempt {attempt+1}: min_cluster_size={min_cluster_size}, "
                f"min_samples={min_samples}, clusters={n_clusters}"
            )

            if n_clusters >= 3:
                return labels

            # 降低参数重试
            min_cluster_size = max(3, min_cluster_size - 2)
            min_samples = max(2, min_samples - 1)

        return labels

    # ------------------------------------------------------------------
    # Internal: species profile building
    # ------------------------------------------------------------------

    @classmethod
    def _build_species_profiles(
        cls, embryo_df: pl.DataFrame, cluster_labels: np.ndarray
    ) -> pl.DataFrame:
        """从聚类结果构建物种画像。

        Args:
            embryo_df: Embryo DataFrame。
            cluster_labels: HDBSCAN聚类标签。

        Returns:
            物种DataFrame (SpeciesProfile schema)。
        """
        unique_labels = sorted(set(cluster_labels) - {-1})
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")

        rows = []
        for idx, label in enumerate(unique_labels):
            mask = cluster_labels == label
            member_indices = np.where(mask)[0]
            members = embryo_df.slice(0).filter(
                pl.Series("_mask", mask.tolist())
            )

            # Aggregate genome_ids
            genome_ids_list = []
            if "genome_ids" in members.columns:
                for gids in members["genome_ids"].to_list():
                    if gids and isinstance(gids, str):
                        genome_ids_list.extend(gids.split(","))

            # Compute scores
            survival_score = 0.0
            performance_score = 0.0
            if "fitness" in members.columns:
                fitness_vals = members["fitness"].drop_nulls().to_numpy()
                if len(fitness_vals) > 0:
                    performance_score = float(np.mean(fitness_vals))
                    # SV 衡量稳定性: fitness 变异系数的逆
                    # CV = std/mean, SV = 1 - min(CV, 1)
                    mean_fit = float(np.mean(fitness_vals))
                    std_fit = float(np.std(fitness_vals))
                    if mean_fit > 0:
                        cv = std_fit / mean_fit
                        survival_score = max(0.0, 1.0 - min(cv, 1.0))
                    else:
                        survival_score = 0.0

            # Era signature (placeholder — filled by niche discovery)
            era_signature = ""

            # Niche signature: 从成员genome的regime_context推导
            # 物种擅长在哪种市场形态下存活
            niche_signature = cls._infer_niche_from_genomes(members)

            # Niche performance: 从成员genome在不同regime下的fitness推导
            niche_performance = cls._compute_niche_performance(members)
            niche_distribution = cls._compute_niche_distribution(members)
            niche_confidence = cls._compute_niche_confidence(members)

            # Vitality distribution
            vitality = cls._compute_vitality_distribution(members)

            species_id = f"SP_{idx + 1:03d}"
            rows.append({
                "species_id": species_id,
                "species_name": "",  # filled later by auto_name
                "semantic_label": cls._extract_semantic_label(genome_ids_list),
                "semantic_description": f"Species {species_id} with {len(member_indices)} members",
                "genome_ids": ",".join(genome_ids_list),
                "strategy_type": STRATEGY_CITIZEN,  # filled later by classify_strategy_type
                "species_type": "discovery",  # Pipeline A 产物
                "survival_score": survival_score,
                "performance_score": performance_score,
                "era_signature": era_signature,
                "niche_signature": niche_signature,
                "niche_distribution": json.dumps(niche_distribution, ensure_ascii=False),
                "niche_performance": json.dumps(niche_performance, ensure_ascii=False),
                "niche_confidence": json.dumps(niche_confidence, ensure_ascii=False),
                "vitality_distribution": json.dumps(vitality, ensure_ascii=False),
                "birth_date": today_str,
                "survival_days": 0,
                "reality_score": 0.0,
                "active": True,
            })

        if not rows:
            return pl.DataFrame(schema=SPECIES_PROFILE_SCHEMA)

        return pl.DataFrame(rows, schema=SPECIES_PROFILE_SCHEMA)

    @classmethod
    def _compute_vitality_distribution(cls, members: pl.DataFrame) -> dict:
        """计算物种的SV/PV分布。

        Returns:
            包含 sv_mean, sv_std, pv_mean, pv_std, diversity 的字典。
        """
        result = {"sv_mean": 0.0, "sv_std": 0.0, "pv_mean": 0.0, "pv_std": 0.0, "diversity": 0.5}

        if members.is_empty():
            return result

        if "fitness" in members.columns:
            fitness_vals = members["fitness"].drop_nulls().to_numpy()
            if len(fitness_vals) > 0:
                result["pv_mean"] = float(np.mean(fitness_vals))
                result["pv_std"] = float(np.std(fitness_vals)) if len(fitness_vals) > 1 else 0.0
                result["sv_mean"] = float(np.mean(fitness_vals > 0))
                result["diversity"] = float(np.std(fitness_vals) / (np.mean(np.abs(fitness_vals)) + 1e-10))

        return result

    @classmethod
    def _infer_niche_from_genomes(cls, members: pl.DataFrame) -> str:
        """从成员genome的regime_context推导物种的niche_signature。

        通过genome_ids回查genome_registry获取regime/theme/style context，
        统计成员genome在不同regime下的分布，取最多的regime作为niche。
        格式: "{regime}|{theme}|{style}|"

        Returns:
            niche_signature 字符串。
        """
        # 从genome_registry加载context信息
        genome_context_map = cls._load_genome_context_map(members)
        if not genome_context_map:
            return "unknown|mixed|balanced|"

        # 统计regime/theme/style分布
        from collections import Counter
        regimes = [v["regime"] for v in genome_context_map.values() if v["regime"] not in ("", "unknown")]
        themes = [v["theme"] for v in genome_context_map.values() if v["theme"] not in ("", "unknown")]
        styles = [v["style"] for v in genome_context_map.values() if v["style"] not in ("", "unknown")]

        best_regime = Counter(regimes).most_common(1)[0][0] if regimes else "unknown"
        best_theme = Counter(themes).most_common(1)[0][0] if themes else "mixed"
        best_style = Counter(styles).most_common(1)[0][0] if styles else "balanced"

        return f"{best_regime}|{best_theme}|{best_style}|"

    @classmethod
    def _load_genome_context_map(cls, members: pl.DataFrame) -> dict:
        """从genome_registry加载成员genome的context信息。

        支持两种genome列格式:
          - genome_ids: 逗号分隔字符串 (species profile格式)
          - genome_list: List(String) (embryo格式)

        Returns:
            {genome_id: {regime, theme, style, cap, fitness}} 字典。
        """
        # 收集所有genome_ids
        all_gids = set()

        # 格式1: genome_ids (逗号分隔字符串)
        if "genome_ids" in members.columns:
            for gids_str in members["genome_ids"].drop_nulls().to_list():
                if gids_str and isinstance(gids_str, str):
                    all_gids.update(gids_str.split(","))

        # 格式2: genome_list (List(String))
        if "genome_list" in members.columns:
            for gids_list in members["genome_list"].drop_nulls().to_list():
                if gids_list and isinstance(gids_list, list):
                    all_gids.update(gids_list)

        if not all_gids:
            return {}

        # 加载genome_registry
        genome_path = PathGuard.get_project_root() / "storage" / "genome" / "genome_registry.parquet"
        if not PathGuard.exists(genome_path):
            return {}

        genome_df = PathGuard.read_parquet(genome_path)
        if genome_df.is_empty() or "genome_id" not in genome_df.columns:
            return {}

        # 过滤到成员genome
        member_genomes = genome_df.filter(pl.col("genome_id").is_in(list(all_gids)))

        result = {}
        for row in member_genomes.iter_rows(named=True):
            gid = row["genome_id"]
            result[gid] = {
                "regime": row.get("regime_context", ""),
                "theme": row.get("theme_context", ""),
                "style": row.get("style_context", ""),
                "cap": row.get("cap_context", ""),
                "fitness": row.get("fitness_score", 0.0),
            }
        return result

    @classmethod
    def _compute_niche_performance(cls, members: pl.DataFrame) -> dict:
        """计算物种在不同regime下的fitness表现。

        通过genome_ids回查genome_registry，统计不同regime下genome的fitness。

        Returns:
            {regime: mean_fitness} 字典。
        """
        genome_context_map = cls._load_genome_context_map(members)
        if not genome_context_map:
            return {}

        # 按regime分组计算平均fitness
        regime_fitness = {}
        for gid, ctx in genome_context_map.items():
            regime = ctx["regime"]
            fitness = ctx["fitness"]
            if not regime or regime == "unknown":
                continue
            if regime not in regime_fitness:
                regime_fitness[regime] = []
            regime_fitness[regime].append(fitness)

        return {r: round(sum(fs) / len(fs), 4) for r, fs in regime_fitness.items() if fs}

    @classmethod
    def _compute_niche_distribution(cls, members: pl.DataFrame) -> dict:
        """计算物种在不同regime下的成员分布。

        Returns:
            {regime: member_count} 字典。
        """
        genome_context_map = cls._load_genome_context_map(members)
        if not genome_context_map:
            return {}

        from collections import Counter
        regimes = [v["regime"] for v in genome_context_map.values() if v["regime"] not in ("", "unknown")]
        return dict(Counter(regimes))

    @classmethod
    def _compute_niche_confidence(cls, members: pl.DataFrame) -> dict:
        """计算物种在不同regime下的置信度（成员比例）。

        Returns:
            {regime: confidence_ratio} 字典。
        """
        dist = cls._compute_niche_distribution(members)
        total = sum(dist.values())
        if total == 0:
            return {}
        return {r: round(c / total, 3) for r, c in dist.items()}

    # ------------------------------------------------------------------
    # Internal: naming & semantics
    # ------------------------------------------------------------------

    @classmethod
    def _extract_factor_semantic(cls, genome_ids_str: str) -> str:
        """从genome_ids提取因子语义关键词。"""
        if not genome_ids_str:
            return "Unknown"

        # Factor family keyword mapping
        family_keywords = {
            "dmi": "趋势", "pdi": "趋势", "mdi": "趋势", "adx": "趋势",
            "dxqr": "动量", "qd": "动量", "sd": "动量", "zd": "动量",
            "zlcc": "主力", "zl": "主力",
            "rsi": "超买超卖",
            "kdj": "随机", "k_": "随机", "d_": "随机",
            "cci": "商品通道",
            "adtm": "动量",
            "vol": "成交量", "mavol": "成交量",
            "boll": "布林", "ub": "布林", "lb": "布林", "bb": "布林",
            "macd": "MACD", "dif": "MACD", "dea": "MACD",
        }

        gids = genome_ids_str.split(",")
        scores = {}
        for gid in gids:
            gid_lower = gid.strip().lower()
            for kw, label in family_keywords.items():
                if kw in gid_lower:
                    scores[label] = scores.get(label, 0) + 1

        if not scores:
            # Use first genome id as fallback
            return gids[0].strip()[:8] if gids else "Unknown"

        top = max(scores, key=scores.get)
        return top

    @classmethod
    def _extract_semantic_label(cls, genome_ids_list: list[str]) -> str:
        """从genome_id列表提取语义标签。"""
        if not genome_ids_list:
            return ""

        # Take top 3 most representative genome families
        family_keywords = {
            "dmi": "Trend", "pdi": "Trend", "mdi": "Trend", "adx": "Trend",
            "dxqr": "Momentum", "qd": "Momentum", "sd": "Momentum",
            "zlcc": "SmartMoney", "zl": "SmartMoney",
            "rsi": "Reversion",
            "kdj": "Stochastic",
            "cci": "CCI",
            "adtm": "ADTM",
            "vol": "Volume", "mavol": "Volume",
            "boll": "Bollinger",
            "macd": "MACD",
        }

        scores = {}
        for gid in genome_ids_list:
            gid_lower = gid.strip().lower()
            for kw, label in family_keywords.items():
                if kw in gid_lower:
                    scores[label] = scores.get(label, 0) + 1

        if not scores:
            return "Mixed"

        sorted_labels = sorted(scores, key=scores.get, reverse=True)
        return "+".join(sorted_labels[:3])

    # ------------------------------------------------------------------
    # Internal: survival check
    # ------------------------------------------------------------------

    @classmethod
    def _can_survive_in_market(cls, species_row: dict, market_regime: dict) -> bool:
        """检查物种是否能在给定市场环境下存活。

        Args:
            species_row: 单条物种记录。
            market_regime: 市场环境信息，包含 regime, volatility 等。

        Returns:
            True 表示可以存活。
        """
        sv = species_row.get("survival_score", 0.0) or 0.0
        strategy = species_row.get("strategy_type", STRATEGY_CITIZEN)

        # Guardian survives in bear/range/volatile
        # Hunter survives in bull
        # Citizen survives broadly
        # Explorer survives in transitional markets
        regime = market_regime.get("regime", "range")

        if sv < _EXTINCTION_SURVIVAL_FLOOR:
            return False

        strategy_regime_affinity = {
            STRATEGY_GUARDIAN: {"bear", "range", "volatile"},
            STRATEGY_HUNTER: {"bull", "euphoria"},
            STRATEGY_CITIZEN: {"bull", "bear", "range", "volatile"},
            STRATEGY_EXPLORER: {"range", "volatile", "transitional"},
        }

        affinity = strategy_regime_affinity.get(strategy, {"bull", "bear", "range"})
        return regime in affinity

    # ------------------------------------------------------------------
    # Internal: data loading
    # ------------------------------------------------------------------

    @classmethod
    def _load_embryo_registry(cls) -> Optional[pl.DataFrame]:
        """从文件加载Embryo Registry。"""
        path = PathGuard.get_embryo_path("embryo_registry.parquet")
        if not PathGuard.exists(path):
            logger.warning(f"Embryo registry not found: {path}")
            return None
        return PathGuard.read_parquet(path)

    # ------------------------------------------------------------------
    # Internal: utility
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_json_field(value) -> dict:
        """安全解析JSON字段。"""
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value:
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                return {}
        return {}
