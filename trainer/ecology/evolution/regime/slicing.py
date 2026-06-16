"""Regime Slicing - 市场状态碎片化切片。

多尺度碎片化: 超短碎片(5/10/20天) + 月级 + 季度 + 极端事件。
禁止单纯按年份切分，必须按regime类型切片。

Fragment Pool存储结构:
storage/evolution/regime_pool/
├── short/          (5/10/20天碎片)
├── monthly/        (月级碎片)
├── quarterly/      (季度碎片)
├── panic/          (恐慌事件)
├── bear/           (熊市)
├── bull/           (牛市)
├── sideways/       (震荡)
├── volatility_expansion/  (波动扩张)
└── liquidity_crisis/      (流动性危机)
"""
import polars as pl
from typing import Dict, List, Tuple, Optional
from trainer.ecology.evolution.regime.detector import RegimeDetector
from core.path_guard import PathGuard
from core.logger import Logger

logger = Logger.get_logger("regime_slicing", "trainhub")


class RegimeSlicer:
    """市场状态碎片化切片器"""

    # 多尺度碎片大小
    SHORT_SIZES = [5, 10, 20]
    MONTHLY_SIZE = 20  # ~1个月交易日
    QUARTERLY_SIZE = 60  # ~1个季度交易日

    @classmethod
    def slice_fragments(cls, cs_df: pl.DataFrame,
                        regime_map: Dict[str, str] = None) -> Dict[str, List[pl.DataFrame]]:
        """将CS数据按regime切片。

        Args:
            cs_df: CS数据
            regime_map: 日期→regime映射 (如未提供则自动检测)

        Returns:
            {regime_type: [fragment_df1, fragment_df2, ...]}
        """
        if cs_df.is_empty():
            return {}

        # 检测regime
        if regime_map is None:
            regime_map = RegimeDetector.detect(cs_df)

        if not regime_map:
            return {"full": [cs_df]}

        dates = sorted(cs_df["date"].unique().to_list())
        fragments = {}

        # 1. 按regime类型分组
        regime_dates = {}
        for date in dates:
            date_str = str(date)
            regime = regime_map.get(date_str, "sideways")
            if regime not in regime_dates:
                regime_dates[regime] = []
            regime_dates[regime].append(date)

        # 2. 为每个regime创建多尺度fragment
        for regime, regime_date_list in regime_dates.items():
            regime_fragments = []

            # 超短碎片 (5/10/20天)
            for size in cls.SHORT_SIZES:
                frags = cls._create_fixed_fragments(cs_df, regime_date_list, size)
                regime_fragments.extend(frags)

            # 月级碎片 (20天)
            monthly_frags = cls._create_fixed_fragments(cs_df, regime_date_list, cls.MONTHLY_SIZE)
            regime_fragments.extend(monthly_frags)

            # 季度碎片 (60天)
            quarterly_frags = cls._create_fixed_fragments(cs_df, regime_date_list, cls.QUARTERLY_SIZE)
            regime_fragments.extend(quarterly_frags)

            fragments[regime] = regime_fragments

        # 3. 额外创建时间维度碎片 (月级/季度，不区分regime)
        fragments["monthly"] = cls._create_fixed_fragments(cs_df, dates, cls.MONTHLY_SIZE)
        fragments["quarterly"] = cls._create_fixed_fragments(cs_df, dates, cls.QUARTERLY_SIZE)

        # 4. 超短碎片 (不区分regime)
        short_frags = []
        for size in cls.SHORT_SIZES:
            short_frags.extend(cls._create_fixed_fragments(cs_df, dates, size))
        fragments["short"] = short_frags

        total = sum(len(frags) for frags in fragments.values())
        logger.info(f"Sliced {len(dates)} dates into {total} fragments across {len(fragments)} categories")

        return fragments

    @classmethod
    def _create_fixed_fragments(cls, cs_df: pl.DataFrame, dates: list,
                                 size: int, min_size: int = 3) -> List[pl.DataFrame]:
        """创建固定大小的fragment"""
        fragments = []
        for i in range(0, len(dates), size):
            chunk_dates = dates[i:i + size]
            if len(chunk_dates) >= min_size:
                fragment = cs_df.filter(pl.col("date").is_in(chunk_dates))
                if not fragment.is_empty():
                    fragments.append(fragment)
        return fragments

    @classmethod
    def build_regime_pool(cls, cs_df: pl.DataFrame = None,
                          regime_map: Dict[str, str] = None) -> Dict:
        """预构建Regime Fragment Pool到storage/evolution/regime_pool/

        必须在evolution之前预构建，禁止evolve时实时切片。

        Args:
            cs_df: CS数据 (如未提供则自动加载)
            regime_map: regime映射 (如未提供则自动检测)

        Returns:
            构建统计 {regime_type: n_fragments}
        """
        # 加载CS数据
        if cs_df is None:
            cs_df = cls._load_cs_data()

        if cs_df.is_empty():
            logger.error("No CS data available for regime pool building")
            return {}

        # 移除分区列
        drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
        if drop_cols:
            cs_df = cs_df.drop(drop_cols)

        # 切片
        fragments = cls.slice_fragments(cs_df, regime_map)

        # 保存到pool
        pool_root = PathGuard.get_project_root() / "storage" / "evolution" / "regime_pool"
        stats = {}

        for regime, frags in fragments.items():
            regime_dir = pool_root / regime
            PathGuard.ensure_dir(regime_dir)

            # 清除旧fragment
            import os
            for f in os.listdir(regime_dir):
                if f.endswith(".parquet"):
                    os.remove(regime_dir / f)

            for i, frag in enumerate(frags):
                path = regime_dir / f"fragment_{i:04d}.parquet"
                PathGuard.write_parquet(frag, path)

            stats[regime] = len(frags)

        total = sum(stats.values())
        logger.info(f"Regime pool built: {total} fragments across {len(stats)} categories")
        logger.info(f"  Distribution: {stats}")

        return stats

    @classmethod
    def load_fragment_pool(cls, regimes: List[str] = None) -> Dict[str, List[pl.DataFrame]]:
        """加载预构建的Fragment Pool"""
        pool_root = PathGuard.get_project_root() / "storage" / "evolution" / "regime_pool"

        if regimes is None:
            regimes = RegimeDetector.REGIME_TYPES + ["short", "monthly", "quarterly"]

        result = {}
        for regime in regimes:
            regime_dir = pool_root / regime
            if not regime_dir.exists():
                continue

            fragments = []
            for f in sorted(regime_dir.glob("fragment_*.parquet")):
                frag = PathGuard.read_parquet(f)
                if not frag.is_empty():
                    fragments.append(frag)

            if fragments:
                result[regime] = fragments

        total = sum(len(frags) for frags in result.values())
        logger.info(f"Loaded fragment pool: {total} fragments from {len(result)} regimes")

        return result

    @classmethod
    def sample_fragments(cls, pool: Dict[str, List[pl.DataFrame]],
                         config: Dict = None) -> List[pl.DataFrame]:
        """从pool中随机抽取fragment (Blind Evolution)

        每个Epoch随机抽取不同regime的fragment，然后随机打乱顺序。
        Alpha无法学习时间顺序，只能学习市场结构本身。

        Args:
            pool: fragment pool
            config: 抽样配置 (e.g., {"bull": 2, "bear": 2, "sideways": 3, "panic": 1})

        Returns:
            随机抽取并打乱的fragment列表
        """
        import random

        if config is None:
            config = {"bull": 2, "bear": 2, "sideways": 3, "panic": 1}

        sampled = []
        for regime, n in config.items():
            if regime in pool and pool[regime]:
                n_sample = min(n, len(pool[regime]))
                sampled.extend(random.sample(pool[regime], n_sample))

        # 随机打乱顺序 (Blind Evolution核心)
        random.shuffle(sampled)

        return sampled

    @classmethod
    def _load_cs_data(cls) -> pl.DataFrame:
        """加载CS数据"""
        try:
            from trainer.loader import load_cs
            cs_df = load_cs("daily")
            if cs_df is not None and not cs_df.is_empty():
                drop_cols = [c for c in ["year", "month"] if c in cs_df.columns]
                if drop_cols:
                    cs_df = cs_df.drop(drop_cols)
                logger.info(f"Loaded CS data for regime pool: {cs_df.shape[0]} rows")
                return cs_df
            return pl.DataFrame()
        except Exception as e:
            logger.error(f"Failed to load CS data: {e}")
            return pl.DataFrame()
