import os
import pandas as pd
import numpy as np
from engines.raw_engine import RawEngine
from engines.factor_engine import FactorEngine
from engines.cs_engine import CSEngine
from utils.logger import AlphaLogger
from utils.cache import LRUCache

logger = AlphaLogger('datahub')

class DataHub:
    """数据处理中心 - 双轨系统"""

    def __init__(self, config):
        self.config = config
        self.raw_engine = RawEngine(config)
        self.factor_engine = FactorEngine(config)
        self.cs_engine = CSEngine(config)
        self.cache = LRUCache(maxsize=config['storage']['cache_size'])

    def rebuild(self, target, data_type='daily', confirm=False):
        """调度重建接口

        Args:
            target: 重建目标 ('raw', 'factors', 'cs', 'all')
                    (支持别名 'factor', 'factor_engine', 'cs_engine')
            data_type: 数据类型 ('daily', 'minute')
            confirm: 是否确认执行
        """
        if not confirm:
            logger.info(f"Would rebuild {target} for {data_type}")
            return True

        import time
        start_all = time.time()
        logger.info(f"Starting rebuild: target={target}, data_type={data_type}")

        if target in ['raw', 'all']:
            start = time.time()
            logger.info("-"*60)
            logger.info("Step 1/3: Rebuilding Raw Layer...")
            logger.info("-"*60)
            stock_data = self.raw_engine.load_all_stocks(data_type, force_reload=True)
            if not stock_data:
                logger.warning("No stock data loaded")
                return False
            elapsed = time.time() - start
            logger.info(f"✅ Raw data rebuild completed in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")

        if target in ['factors', 'factor', 'all']:
            start = time.time()
            logger.info("-"*60)
            logger.info("Step 2/3: Rebuilding Factor Layer (One-Pass)...")
            logger.info("-"*60)
            success = self.factor_engine.rebuild_factors(data_type, confirm=True)
            if success:
                elapsed = time.time() - start
                logger.info(f"✅ Factors rebuild completed in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
            else:
                logger.error(f"Factors rebuild failed")
                return False

        if target in ['cs', 'all']:
            start = time.time()
            logger.info("-"*60)
            logger.info("Step 3/3: Rebuilding CS Layer (Yearly, Memory-Friendly)...")
            logger.info("-"*60)
            success = self.cs_engine.rebuild_cs_efficient(data_type, confirm=True)
            if success:
                elapsed = time.time() - start
                logger.info(f"✅ Cross-section rebuild completed in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")

        total_elapsed = time.time() - start_all
        logger.info("="*60)
        logger.info(f"✅ ALL Rebuild completed in {total_elapsed:.1f} seconds ({total_elapsed/60:.1f} minutes)!")
        logger.info("="*60)
        return True

    def repair(self, target, date_range=None, data_type='daily', confirm=False):
        """
        指定日期/月份区间修复数据（不是别名！）
        
        Args:
            target: 修复目标 ('raw', 'factor', 'cs', 'all')
            date_range: 日期/月份区间 (例如 '202504', '202504-202506')，如果为None则退化为全量rebuild
            data_type: 数据类型 ('daily', 'minute')
            confirm: 是否确认执行
        """
        if not confirm:
            if date_range:
                logger.info(f"Would repair {target} {date_range} for {data_type}")
            else:
                logger.info(f"Would repair {target} for {data_type}")
            return True
        
        if date_range is None:
            # 没有指定日期，退化为全量rebuild
            logger.info(f"未指定日期，执行全量rebuild")
            return self.rebuild(target, data_type, confirm=True)
        
        logger.info(f"开始修复 {target}，日期范围: {date_range}")
        
        success = True
        
        if target in ['raw', 'all']:
            logger.info("=" * 70)
            logger.info("修复 Raw...")
            success &= self.raw_engine.repair(date_range, data_type, confirm=True)
        
        if target in ['factor', 'factors', 'all']:
            logger.info("=" * 70)
            logger.info("修复 Factor...")
            success &= self.factor_engine.repair(date_range, data_type, confirm=True)
        
        if target in ['cs', 'all']:
            logger.info("=" * 70)
            logger.info("修复 CS...")
            success &= self.cs_engine.repair(date_range, data_type, confirm=True)
        
        logger.info("=" * 70)
        if success:
            logger.info("✅ 修复完成！")
        else:
            logger.warning("⚠️ 修复可能未完全成功！")
        
        return success
    
    def update(self, target='all', data_type='daily', confirm=False):
        """
        增量更新数据：只处理新增的通达信数据
        
        Args:
            target: 更新目标 ('raw', 'factor', 'cs', 'all')
            data_type: 数据类型 ('daily', 'minute')
            confirm: 是否确认执行
        """
        if confirm:
            logger.info("=" * 80)
            logger.info(f"🚀 开始全量增量更新: {target}")
            logger.info("=" * 80)
        
        success = True
        
        if target in ['raw', 'all']:
            if confirm:
                logger.info("\n" + "=" * 80)
                logger.info("Step 1/3: 更新 Raw数据...")
                logger.info("=" * 80)
            success &= self.raw_engine.update(data_type, confirm=confirm)
        
        if target in ['factor', 'factors', 'all']:
            if confirm:
                logger.info("\n" + "=" * 80)
                logger.info("Step 2/3: 更新 Factor数据...")
                logger.info("=" * 80)
            success &= self.factor_engine.update(data_type, confirm=confirm)
        
        if target in ['cs', 'all']:
            if confirm:
                logger.info("\n" + "=" * 80)
                logger.info("Step 3/3: 更新 CS数据...")
                logger.info("=" * 80)
            success &= self.cs_engine.update(data_type, confirm=confirm)
        
        if confirm:
            logger.info("\n" + "=" * 80)
            if success:
                logger.info("🎉 全量增量更新完成！")
            else:
                logger.warning("⚠️ 增量更新可能未完全成功！")
            logger.info("=" * 80)
        
        return success

    def load_raw_data(self, data_type='daily', restore_symbols=False):
        """
        加载原始数据

        Args:
            data_type: 数据类型 ('daily', 'min60')
            restore_symbols: 观测轨=True，计算轨=False
        """
        return self.raw_engine.load_all_stocks(data_type, restore_symbols=restore_symbols)

    def load_factor_data(self, data_type='daily', restore_symbols=False):
        """
        加载因子数据

        Args:
            data_type: 数据类型 ('daily', 'min60')
            restore_symbols: 观测轨=True，计算轨=False
        """
        return self.factor_engine.load_factors(data_type, restore_symbols=restore_symbols)

    def load_cs_data(self, data_type='daily', restore_symbols=False):
        """
        加载横截面数据

        Args:
            data_type: 数据类型 ('daily', 'min60')
            restore_symbols: 观测轨=True，计算轨=False
        """
        return self.cs_engine.load_cross_sections(data_type, restore_symbols=restore_symbols)