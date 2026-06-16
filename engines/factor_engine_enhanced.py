"""
增强版因子引擎 - 包含哈希检查和回滚功能
"""
import os
import shutil
import hashlib
import polars as pl
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

from engines.factors_46 import compute_all_factors, compute_all_factors_parallel
from engines.factors.registry.factor_registry import get_registry
from engines.symbol_map_manager import SymbolMapManager
from core.logger import Logger

logger = Logger.get_logger('factor_engine', 'datahub')


class FactorEngine:
    def __init__(self, config):
        self.config = config
        self.raw_path = Path(config['storage']['raw_path'])
        self.factors_path = Path(config['storage']['factors_path'])
        self.factor_snapshots_path = Path(config['storage']['factor_snapshots_path'] if 'factor_snapshots_path' in config['storage'] else '/home/falltree/zt-lab/storage/factor_snapshots')
        self.symbol_manager = SymbolMapManager(config)
        self.registry = get_registry()
        self.factor_snapshots_path.mkdir(parents=True, exist_ok=True)

    def _get_month_partitions(self, freq='daily'):
        """获取所有月份分区，按时间排序"""
        freq_path = self.raw_path / freq
        if not freq_path.exists():
            logger.error(f"Raw path not found: {freq_path}")
            return []

        partitions = []
        for year_dir in sorted(freq_path.glob("year=*")):
            year = int(year_dir.name.split("=")[1])
            for month_dir in sorted(year_dir.glob("month=*")):
                month = int(month_dir.name.split("=")[1])
                partitions.append((year, month))

        return partitions

    def _load_all_data(self, freq='daily'):
        """一次性加载所有raw数据"""
        freq_path = self.raw_path / freq
        if not freq_path.exists():
            logger.error(f"Raw path not found: {freq_path}")
            return None

        dfs = []
        for year_dir in sorted(freq_path.glob("year=*")):
            for month_dir in sorted(year_dir.glob("month=*")):
                parquet_file = month_dir / 'data.parquet'
                if parquet_file.exists():
                    try:
                        df = pl.read_parquet(parquet_file)
                        dfs.append(df)
                    except Exception as e:
                        logger.error(f"Error loading {parquet_file}: {e}")

        if not dfs:
            return None

        combined = pl.concat(dfs, rechunk=True)
        
        # min60数据用stock_code，需要转换为symbol_index
        if freq == 'min60' and 'stock_code' in combined.columns and 'symbol_index' not in combined.columns:
            stock_codes = combined['stock_code'].to_list()
            symbol_indices = [self.symbol_manager.get_index(code) for code in stock_codes]
            combined = combined.with_columns(
                pl.Series("symbol_index", symbol_indices).cast(pl.Int32)
            )
        
        # 确定时间列
        time_col = 'datetime' if 'datetime' in combined.columns else 'date'
        combined = combined.sort(['symbol_index', time_col])
        return combined

    def _check_factor_hashes(self, factor_names: List[str]) -> bool:
        """
        检查已冻结因子的哈希是否一致
        
        Args:
            factor_names: 需要检查的因子名称列表
            
        Returns:
            bool: 所有已冻结因子哈希是否一致
        """
        logger.info("="*80)
        logger.info("开始因子哈希检查")
        logger.info("="*80)
        
        all_valid = True
        
        for factor_name in factor_names:
            info = self.registry.get_factor_info(factor_name)
            
            if info is None:
                logger.warning(f"⚠️ 因子 {factor_name} 未注册，跳过检查")
                continue
                
            if not info.locked:
                logger.info(f"ℹ️ 因子 {factor_name} 未冻结，跳过哈希检查")
                continue
                
            # 检查哈希
            valid = self.registry.verify_factor(factor_name)
            if not valid:
                logger.error(f"❌ 因子 {factor_name} 哈希检查失败！因子可能被篡改")
                all_valid = False
            else:
                logger.info(f"✅ 因子 {factor_name} 哈希检查通过")
        
        logger.info("="*80)
        if all_valid:
            logger.info("✅ 所有已冻结因子哈希检查通过")
        else:
            logger.error("❌ 部分已冻结因子哈希检查失败")
        logger.info("="*80)
        
        return all_valid

    def create_snapshot(self, freq: str = 'daily', description: str = '') -> Optional[str]:
        """
        创建因子快照
        
        Args:
            freq: 频率 'daily' 或 'min60'
            description: 快照描述
            
        Returns:
            快照ID，失败返回None
        """
        snapshot_id = datetime.now().strftime(f"{freq}_%Y%m%d_%H%M%S")
        snapshot_dir = self.factor_snapshots_path / snapshot_id
        
        logger.info(f"📸 创建因子快照: {snapshot_id}")
        
        try:
            src_dir = self.factors_path / freq
            if not src_dir.exists():
                logger.error(f"❌ 因子目录不存在: {src_dir}")
                return None
                
            # 复制整个目录
            shutil.copytree(src_dir, snapshot_dir)
            
            # 保存快照元信息
            meta_file = snapshot_dir / "snapshot_meta.json"
            import json
            meta = {
                "id": snapshot_id,
                "created_at": datetime.now().isoformat(),
                "frequency": freq,
                "description": description,
                "source": str(src_dir)
            }
            with open(meta_file, 'w') as f:
                json.dump(meta, f, indent=2)
            
            logger.info(f"✅ 快照创建成功: {snapshot_id}")
            return snapshot_id
            
        except Exception as e:
            logger.error(f"❌ 创建快照失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def rollback_to_snapshot(self, snapshot_id: str, freq: str = 'daily') -> bool:
        """
        回滚到指定快照
        
        Args:
            snapshot_id: 快照ID
            freq: 频率 'daily' 或 'min60'
            
        Returns:
            是否成功回滚
        """
        snapshot_dir = self.factor_snapshots_path / snapshot_id
        
        logger.warning(f"⚠️ 回滚因子到快照: {snapshot_id}")
        
        try:
            if not snapshot_dir.exists():
                logger.error(f"❌ 快照不存在: {snapshot_dir}")
                return False
                
            # 验证快照匹配性
            meta_file = snapshot_dir / "snapshot_meta.json"
            import json
            if meta_file.exists():
                with open(meta_file, 'r') as f:
                    meta = json.load(f)
                    if meta['frequency'] != freq:
                        logger.error(f"❌ 快照频率不匹配: {meta['frequency']} != {freq}")
                        return False
            
            # 先创建当前状态的快照（安全网）
            backup_id = self.create_snapshot(freq, description=f"Auto-backup before rollback to {snapshot_id}")
            if backup_id:
                logger.info(f"🛡️ 已创建回滚前备份: {backup_id}")
            
            # 清空当前因子目录
            target_dir = self.factors_path / freq
            if target_dir.exists():
                for item in target_dir.glob("*"):
                    if item.is_dir():
                        shutil.rmtree(item)
                    else:
                        item.unlink()
            
            # 从快照恢复
            for item in snapshot_dir.glob("*"):
                if item.name == "snapshot_meta.json":
                    continue
                if item.is_dir():
                    shutil.copytree(item, target_dir / item.name)
                else:
                    shutil.copy2(item, target_dir / item.name)
            
            logger.info(f"✅ 成功回滚到快照: {snapshot_id}")
            return True
            
        except Exception as e:
            logger.error(f"❌ 回滚失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def list_snapshots(self, freq: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        列出所有快照
        
        Args:
            freq: 可选，按频率过滤
            
        Returns:
            快照信息列表
        """
        snapshots = []
        
        for snapshot_dir in sorted(self.factor_snapshots_path.glob("*_*_*"), reverse=True):
            if not snapshot_dir.is_dir():
                continue
                
            meta_file = snapshot_dir / "snapshot_meta.json"
            if meta_file.exists():
                try:
                    import json
                    with open(meta_file, 'r') as f:
                        meta = json.load(f)
                        if freq is None or meta['frequency'] == freq:
                            snapshots.append(meta)
                except:
                    pass
        
        return snapshots

    def rebuild_factors(self, freq='daily', confirm=True, skip_hash_check=False):
        """重建所有月份的因子（最高效版本：一次性计算所有）"""
        if not confirm:
            logger.info(f"Would rebuild factors for {freq}")
            return True

        # 1. 先创建快照（安全网）
        snapshot_id = self.create_snapshot(freq, description=f"Before rebuild {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if snapshot_id:
            logger.info(f"🛡️ 已创建重建前快照: {snapshot_id}")

        # 2. 检查已冻结因子哈希
        if not skip_hash_check:
            frozen_factors = [f.name for f in self.registry.list_factors(validated_only=True)]
            if frozen_factors:
                hash_ok = self._check_factor_hashes(frozen_factors)
                if not hash_ok:
                    logger.error("❌ 哈希检查失败，中止重建")
                    return False

        # Step 1: 一次性加载所有数据
        logger.info("Step 1/4: Loading all raw data...")
        df_full = self._load_all_data(freq)
        if df_full is None or len(df_full) == 0:
            logger.error("No data loaded")
            return False
        logger.info(f"✓ Loaded {len(df_full)} records")

        # Step 2: 一次性计算所有因子！
        logger.info("Step 2/4: Computing all factors in parallel (n_jobs=2)...")
        df_factor = compute_all_factors_parallel(df_full, freq, n_jobs=2)
        logger.info(f"✓ All factors computed, total {len(df_factor)} records")

        # Step 3: 获取所有月份
        partitions = self._get_month_partitions(freq)
        if not partitions:
            logger.error("No partitions found")
            return False
        logger.info(f"Found {len(partitions)} months to save")

        # Step 4: 按月份切片并保存
        logger.info("Step 3/4: Saving factor data by month...")
        time_col = 'datetime' if 'datetime' in df_factor.columns else 'date'
        success_count = 0
        for year, month in partitions:
            try:
                df_out = df_factor.filter(
                    (pl.col(time_col).dt.year() == year) &
                    (pl.col(time_col).dt.month() == month)
                )
                if len(df_out) > 0:
                    out_dir = self.factors_path / freq / f"year={year}" / f"month={month:02d}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / "data.parquet"
                    df_out.write_parquet(out_path, compression=self.config['storage']['compression'])
                    logger.info(f"Saved {len(df_out)} records for {year}-{month:02d}")
                    success_count += 1
            except Exception as e:
                logger.error(f"Error saving {year}-{month:02d}: {e}")
                import traceback
                traceback.print_exc()

        logger.info(f"Step 4/4: ✓ Factor calculation completed: {success_count}/{len(partitions)} months saved")
        return success_count > 0

    def load_factors(self, freq='daily', restore_symbols=False):
        """加载因子数据"""
        all_data = []
        factors_dir = self.factors_path / freq

        if not factors_dir.exists():
            logger.warning(f"Factors directory not found: {factors_dir}")
            return None

        parquet_files = []
        for root, dirs, files in os.walk(factors_dir):
            for file in files:
                if file == 'data.parquet':
                    parquet_files.append(os.path.join(root, file))

        for parquet_file in parquet_files:
            try:
                df = pd.read_parquet(parquet_file)
                all_data.append(df)
            except Exception as e:
                logger.error(f"Error loading parquet file {parquet_file}: {e}")

        if all_data:
            factor_df = pd.concat(all_data, ignore_index=True)
            factor_df = factor_df.sort_values(['date', 'symbol_index']).reset_index(drop=True)

            if restore_symbols:
                factor_df = self.symbol_manager.restore_symbols_in_dataframe(factor_df)

            logger.info(f"Loaded {len(factor_df)} factor records")
            return factor_df

        return None

    def update(self, data_type='daily', confirm=False, skip_hash_check=False):
        """增量更新因子"""
        from datetime import datetime
        
        logger.info(f"开始增量更新因子检查 {data_type}")
        
        # 检查已冻结因子哈希
        if not skip_hash_check:
            frozen_factors = [f.name for f in self.registry.list_factors(validated_only=True)]
            if frozen_factors:
                hash_ok = self._check_factor_hashes(frozen_factors)
                if not hash_ok:
                    logger.error("❌ 哈希检查失败，中止更新")
                    return False
        
        # Step 1: 检查现有因子的最新日期
        latest_factor_date = None
        factors_dir = self.factors_path / data_type
        if factors_dir.exists():
            latest_year, latest_month = None, None
            for year_dir in sorted(factors_dir.glob("year=*"), reverse=True):
                year = int(year_dir.name.split("=")[1])
                month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
                if month_dirs:
                    latest_month = int(month_dirs[0].name.split("=")[1])
                    latest_year = year
                    break
            
            if latest_year is not None and latest_month is not None:
                latest_file = factors_dir / f"year={latest_year}" / f"month={latest_month:02d}" / "data.parquet"
                if latest_file.exists():
                    df = pl.read_parquet(latest_file)
                    if len(df) > 0:
                        latest_factor_date = df['date'].max()
                        logger.info(f"现有因子最新日期: {latest_factor_date}")
        
        # Step 2: 检查raw数据的最新日期
        latest_raw_date = None
        raw_dir = Path(self.config['storage']['raw_path']) / data_type
        if raw_dir.exists():
            latest_year, latest_month = None, None
            for year_dir in sorted(raw_dir.glob("year=*"), reverse=True):
                year = int(year_dir.name.split("=")[1])
                month_dirs = sorted(year_dir.glob("month=*"), reverse=True)
                if month_dirs:
                    latest_month = int(month_dirs[0].name.split("=")[1])
                    latest_year = year
                    break
            
            if latest_year is not None and latest_month is not None:
                latest_file = raw_dir / f"year={latest_year}" / f"month={latest_month:02d}" / "data.parquet"
                if latest_file.exists():
                    df = pd.read_parquet(latest_file, columns=['date'])
                    if len(df) > 0:
                        latest_raw_date = df['date'].max()
                        logger.info(f"✅ raw数据最新日期: {latest_raw_date}")
        
        # Step 3: 检查是否需要更新
        if latest_factor_date is not None and latest_raw_date is not None and latest_factor_date >= latest_raw_date:
            logger.info("没有新增的raw数据，无需更新因子！")
            return True
        
        if not confirm:
            logger.info(f"检测到新的raw数据，如需更新请运行 dh.update(\"factor\", \"{data_type}\", confirm=True)")
            return True
        
        # 创建更新前快照
        snapshot_id = self.create_snapshot(data_type, description=f"Before update {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if snapshot_id:
            logger.info(f"🛡️ 已创建更新前快照: {snapshot_id}")
        
        logger.info("检测到新的raw数据，开始计算因子...")
        
        # Step 4: 加载所有raw数据并计算所有因子
        df_full = self._load_all_data(data_type)
        if df_full is None or len(df_full) == 0:
            logger.warning("无数据可处理")
            return False
        
        logger.info("计算所有因子...")
        df_factor = compute_all_factors(df_full, data_type)
        
        # Step 5: 确定需要保存的月份
        if latest_factor_date is None:
            logger.info("无现有因子，保存全量")
            partitions = self._get_month_partitions(data_type)
        else:
            partitions = []
            for year, month in self._get_month_partitions(data_type):
                mid_month = datetime(year, month, 15)
                if mid_month > latest_factor_date:
                    partitions.append((year, month))
                elif year == latest_factor_date.year and month == latest_factor_date.month:
                    if (year, month) not in partitions:
                        partitions.append((year, month))
            
            if partitions:
                logger.info(f"需要保存的月份: {len(partitions)} 个（包含最新月份以合并）")
        
        # Step 6: 保存
        success_count = 0
        total_records = 0
        for year, month in partitions:
            df_out = df_factor.filter(
                (pl.col("date").dt.year() == year) &
                (pl.col("date").dt.month() == month)
            )
            if len(df_out) > 0:
                total_records += len(df_out)
                out_dir = self.factors_path / data_type / f"year={year}" / f"month={month:02d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / "data.parquet"
                df_out.write_parquet(out_path, compression=self.config['storage']['compression'])
                logger.info(f"Saved {len(df_out)} records for {year}-{month:02d}")
                success_count += 1
        
        if success_count == 0:
            logger.info("无新增因子需要更新")
        else:
            logger.info("=" * 80)
            logger.info("✅ 因子增量更新完成！")
            logger.info(f"- 处理记录数: {total_records:,}")
            logger.info(f"- 保存月份数: {success_count}")
            logger.info("=" * 80)
        
        return True
