from typing import Dict, List
from core.logger import Logger
from trainer.loader import REGISTERED_FACTORS

logger = Logger.get_logger("feature_groups", "trainhub")


class FeatureGroups:

    FACTOR_FAMILIES = {
        "volume": ["vol", "mavol5", "mavol35"],
        "momentum": ["dif", "dea", "macd", "qd", "sd", "zd", "jqd", "jsd", "jzd"],
        "trend": ["pdi", "mdi", "adx"],
        "volatility": ["ub", "lb", "mb", "band_width", "bb", "cci"],
        "reversion": ["rsi1", "rsi2", "rsi3", "k", "d", "j", "adtm"],
        "microstructure": ["zl1", "zl2", "zl3", "zl6", "zl12"],
    }

    M60_SUFFIXES = ["_mean", "_last", "_max", "_std", "_trend", "_range", "_slope", "_accel"]
    CS_SUFFIXES = ["_rank", "_pctrank", "_zscore", "_decile"]
    DECAY_WINDOWS = ["_5", "_10", "_20"]

    def build_groups(self, df_columns: List[str]) -> Dict[str, List[str]]:
        col_set = set(df_columns)
        groups = {}

        for family_name, base_factors in self.FACTOR_FAMILIES.items():
            members = []
            for factor in base_factors:
                if factor in col_set:
                    members.append(factor)

                for suffix in self.M60_SUFFIXES:
                    m60_col = f"m60_{factor}{suffix}"
                    if m60_col in col_set:
                        members.append(m60_col)

                for suffix in self.CS_SUFFIXES:
                    cs_col = f"cs_{factor}{suffix}"
                    if cs_col in col_set:
                        members.append(cs_col)

                for w in self.DECAY_WINDOWS:
                    decay_col = f"decay_{factor}{w}"
                    if decay_col in col_set:
                        members.append(decay_col)

            if members:
                groups[family_name] = members

        signal_cols = [c for c in df_columns if c.startswith("sig_")]
        if signal_cols:
            groups["signals"] = signal_cols

        fresh_cols = [c for c in df_columns if c.startswith("fresh_")]
        if fresh_cols:
            groups["freshness"] = fresh_cols

        combo_cols = [c for c in df_columns if c.startswith("combo_")]
        if combo_cols:
            groups["combinations"] = combo_cols

        ev_cols = [c for c in df_columns if c.startswith("ev_")]
        if ev_cols:
            groups["events"] = ev_cols

        inter_cols = [c for c in df_columns if c.startswith("inter_")]
        if inter_cols:
            groups["interactions"] = inter_cols

        regime_cols = [c for c in df_columns if c.startswith("regime_") or c.startswith("mkt_")]
        regime_feature_cols = [c for c in regime_cols if c not in {"regime_trend", "regime_vol"}]
        if regime_feature_cols:
            groups["regime"] = regime_feature_cols

        cross_count_cols = [c for c in df_columns if "_cross_count" in c]
        if cross_count_cols:
            groups.setdefault("microstructure", []).extend(cross_count_cols)

        logger.info(f"Built {len(groups)} feature groups:")
        for name, members in groups.items():
            logger.info(f"  {name}: {len(members)} features")

        return groups

    def get_group_weights(self, groups: Dict[str, List[str]], ic_results: Dict) -> Dict[str, float]:
        import numpy as np

        group_ics = {}
        for name, members in groups.items():
            ics = []
            for feat in members:
                stats = ic_results.get(feat, {})
                ic_mean = stats.get("ic_mean", 0)
                if stats.get("n_days", 0) > 0:
                    ics.append(abs(ic_mean))
            if ics:
                group_ics[name] = np.mean(ics)
            else:
                group_ics[name] = 0.0

        total_ic = sum(group_ics.values())
        if total_ic > 0:
            weights = {k: v / total_ic for k, v in group_ics.items()}
        else:
            n = len(groups)
            weights = {k: 1.0 / n for k in groups}

        logger.info(f"Group weights: {', '.join(f'{k}={v:.3f}' for k, v in sorted(weights.items(), key=lambda x: -x[1]))}")
        return weights

    def build_groups_from_manifest(self, feature_names: List[str]) -> Dict[str, List[str]]:
        groups = {}
        for feat in feature_names:
            family = self._classify_feature(feat)
            groups.setdefault(family, []).append(feat)

        logger.info(f"Built {len(groups)} feature groups from manifest:")
        for name, members in groups.items():
            logger.info(f"  {name}: {len(members)} features")

        return groups

    def _classify_feature(self, feat: str) -> str:
        if feat.startswith("m60_"):
            base = feat[4:]
            for family_name, base_factors in self.FACTOR_FAMILIES.items():
                for factor in base_factors:
                    if base.startswith(factor):
                        return family_name
            return "m60_other"

        if feat.startswith("cs_"):
            base = feat[3:]
            for family_name, base_factors in self.FACTOR_FAMILIES.items():
                for factor in base_factors:
                    if base.startswith(factor):
                        return family_name
            return "cs_other"

        if feat.startswith("decay_"):
            base = feat[6:]
            for family_name, base_factors in self.FACTOR_FAMILIES.items():
                for factor in base_factors:
                    if base.startswith(factor):
                        return family_name
            return "decay_other"

        if feat.startswith("sig_"):
            return "signals"
        if feat.startswith("fresh_"):
            return "freshness"
        if feat.startswith("combo_"):
            return "combinations"
        if feat.startswith("ev_"):
            return "events"
        if feat.startswith("inter_"):
            return "interactions"
        if feat.startswith("regime_") or feat.startswith("mkt_"):
            return "regime"

        for family_name, base_factors in self.FACTOR_FAMILIES.items():
            if feat in base_factors:
                return family_name

        return "other"

    def select_by_groups(
        self,
        groups: Dict[str, List[str]],
        ic_results: Dict,
        min_ic: float = 0.003,
        min_stability: float = 0.5,
        stability_results: Dict = None,
    ) -> List[str]:
        selected = []

        for group_name, members in groups.items():
            group_selected = []
            for feat in members:
                stats = ic_results.get(feat, {})
                ic_mean = stats.get("ic_mean", 0)
                n_days = stats.get("n_days", 0)

                if n_days < 10:
                    continue

                # 只选择正IC特征（做多信号）
                if ic_mean <= 0:
                    continue

                if ic_mean < min_ic:
                    continue

                if stability_results and feat in stability_results:
                    if stability_results[feat] < min_stability:
                        continue

                group_selected.append(feat)

            selected.extend(group_selected)
            logger.info(f"  {group_name}: {len(members)} → {len(group_selected)} (after positive-IC filter)")

        logger.info(f"Group-aware selection: total {len(selected)} features (positive IC only)")
        return selected
