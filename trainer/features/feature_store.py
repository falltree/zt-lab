import gc
import polars as pl
from typing import Dict, List, Optional
from pathlib import Path
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("feature_store", "trainhub")

STORE_ROOT = PathGuard.get_cache_path() / "features"


class FeatureStore:

    def __init__(self, root_dir: Path = None):
        self.root = Path(root_dir) if root_dir else STORE_ROOT
        self.manifest_path = self.root / "manifest.parquet"
        self._manifest: Optional[pl.DataFrame] = None

    def save_group(self, group_name: str, df: pl.DataFrame) -> Path:
        feature_cols = [c for c in df.columns if c not in {"symbol", "date", "future_return", "rank_bin", "rank_label_norm"}]
        if not feature_cols:
            logger.info(f"  Skipped empty feature group '{group_name}' (no feature columns)")
            return self.root / group_name / "data.parquet"

        group_dir = self.root / group_name
        PathGuard.ensure_dir(group_dir)
        output_path = group_dir / "data.parquet"

        cols_to_save = [c for c in df.columns if c not in {"future_return", "rank_bin", "rank_label_norm"}]
        PathGuard.write_parquet(df.select(cols_to_save), output_path)

        logger.info(f"  Saved feature group '{group_name}': {len(cols_to_save)} cols, {len(df):,} rows → {output_path}")
        return output_path

    def load_group(self, group_name: str, columns: Optional[List[str]] = None,
                   filter_symbols: set = None) -> Optional[pl.DataFrame]:
        group_path = self.root / group_name / "data.parquet"
        if not group_path.exists():
            logger.warning(f"Feature group '{group_name}' not found at {group_path}")
            return None

        if columns:
            base_cols = ["symbol", "date"]
            select_cols = base_cols + [c for c in columns if c not in base_cols]
            select_cols = [c for c in select_cols if c in self._scan_columns(group_path)]
            lf = pl.scan_parquet(group_path).select(select_cols)
        else:
            lf = pl.scan_parquet(group_path)

        if filter_symbols:
            lf = lf.filter(pl.col("symbol").is_in(filter_symbols))

        df = lf.collect(streaming=True)

        logger.info(f"  Loaded feature group '{group_name}': {len(df):,} rows, {len(df.columns)} cols"
                     + (f" (filtered to {len(filter_symbols)} symbols)" if filter_symbols else ""))
        return df

    def load_features(self, feature_names: List[str],
                      filter_symbols: set = None,
                      label_df: pl.DataFrame = None) -> Optional[pl.DataFrame]:
        manifest = self.get_manifest()
        if manifest is None:
            return None

        groups_needed = {}
        for feat in feature_names:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) > 0:
                group = matches["group"][0]
                groups_needed.setdefault(group, []).append(feat)

        if not groups_needed:
            logger.warning("No features found in manifest")
            return None

        use_predicate = label_df is not None and not label_df.is_empty()

        result_df = None
        for group_name, feats in groups_needed.items():
            if use_predicate:
                group_df = self.load_group_filtered(group_name, feats, label_df)
            else:
                group_df = self.load_group(group_name, columns=feats, filter_symbols=filter_symbols)
            if group_df is None or group_df.is_empty():
                logger.info(f"  Skipped empty feature group '{group_name}'")
                continue

            if result_df is None:
                result_df = group_df
            else:
                dup_cols = [c for c in group_df.columns if c in result_df.columns and c not in ("symbol", "date")]
                if dup_cols:
                    group_df = group_df.drop(dup_cols)
                result_df = result_df.join(group_df, on=["symbol", "date"], how="inner")
            del group_df
            gc.collect()

        return result_df

    def update_manifest(self, group_name: str, df: pl.DataFrame):
        feature_cols = [c for c in df.columns if c not in {"symbol", "date"}]
        if not feature_cols:
            return
        rows = []
        for feat in feature_cols:
            rows.append({
                "feature": feat,
                "group": group_name,
                "path": str(self.root / group_name / "data.parquet"),
                "dtype": str(df[feat].dtype),
            })

        new_manifest = pl.DataFrame(rows)

        existing = self._load_manifest_file()
        if existing is not None:
            existing = existing.filter(pl.col("group") != group_name)
            if new_manifest.is_empty():
                new_manifest = existing
            else:
                new_manifest = pl.concat([existing, new_manifest])

        PathGuard.ensure_dir(self.root)
        PathGuard.write_parquet(new_manifest, self.manifest_path)
        self._manifest = new_manifest

    def get_manifest(self) -> Optional[pl.DataFrame]:
        if self._manifest is not None:
            return self._manifest
        return self._load_manifest_file()

    def get_all_feature_names(self) -> List[str]:
        manifest = self.get_manifest()
        if manifest is None:
            return []
        return manifest["feature"].to_list()

    def get_group_features(self, group_name: str) -> List[str]:
        manifest = self.get_manifest()
        if manifest is None:
            return []
        filtered = manifest.filter(pl.col("group") == group_name)
        return filtered["feature"].to_list()

    def get_groups(self) -> Dict[str, List[str]]:
        manifest = self.get_manifest()
        if manifest is None:
            return {}
        groups = {}
        for row in manifest.iter_rows(named=True):
            g = row["group"]
            f = row["feature"]
            groups.setdefault(g, []).append(f)
        return groups

    def _load_manifest_file(self) -> Optional[pl.DataFrame]:
        if self.manifest_path.exists():
            return pl.scan_parquet(self.manifest_path).collect(streaming=True)
        return None

    @staticmethod
    def _scan_columns(path: Path) -> List[str]:
        return pl.scan_parquet(path).collect_schema().names()

    def load_normalized_features(
        self,
        feature_names: List[str],
        label_df: Optional[pl.DataFrame] = None,
    ) -> Optional[pl.DataFrame]:
        manifest = self.get_manifest()
        if manifest is None:
            return None

        norm_groups = {}
        for feat in feature_names:
            matches = manifest.filter(pl.col("feature") == feat)
            if len(matches) > 0:
                orig_group = matches["group"][0]
                norm_group = f"norm_{orig_group}" if not orig_group.startswith("norm_") else orig_group
                norm_groups.setdefault(norm_group, []).append(feat)

        if not norm_groups:
            logger.warning("No normalized features found in manifest")
            return None

        use_predicate = label_df is not None and len(label_df) > 0

        result_df = None
        for norm_group, feats in norm_groups.items():
            if use_predicate:
                group_df = self.load_group_filtered(norm_group, feats, label_df)
            else:
                group_df = self.load_group(norm_group, columns=feats)
            if group_df is None or group_df.is_empty():
                continue

            if result_df is None:
                result_df = group_df
            else:
                dup_cols = [c for c in group_df.columns if c in result_df.columns and c not in ("symbol", "date")]
                if dup_cols:
                    group_df = group_df.drop(dup_cols)
                result_df = result_df.join(group_df, on=["symbol", "date"], how="inner")
            del group_df
            gc.collect()

        return result_df

    def load_group_filtered(
        self,
        group_name: str,
        columns: List[str],
        label_df: pl.DataFrame,
    ) -> Optional[pl.DataFrame]:
        group_path = self.root / group_name / "data.parquet"
        if not group_path.exists():
            logger.warning(f"Feature group '{group_name}' not found at {group_path}")
            return None

        base_cols = ["symbol", "date"]
        select_cols = base_cols + [c for c in columns if c not in base_cols]
        available_cols = self._scan_columns(group_path)
        select_cols = [c for c in select_cols if c in available_cols]

        filter_dates = set(label_df["date"].unique().to_list())

        lf = pl.scan_parquet(group_path).select(select_cols)
        lf = lf.filter(pl.col("date").is_in(filter_dates))
        df = lf.collect(streaming=True)

        join_cols = [c for c in label_df.columns if c not in select_cols or c in ("symbol", "date")]
        df = df.join(label_df.select(join_cols), on=["symbol", "date"], how="inner")

        logger.info(f"  Loaded feature group '{group_name}' (filtered): {len(df):,} rows, {len(df.columns)} cols")
        return df

    def cleanup(self):
        if self.root.exists():
            import shutil
            shutil.rmtree(self.root)
        PathGuard.ensure_dir(self.root)
        logger.info("Feature store cleaned up")
