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
            data_type: 数据类型 ('daily', 'minute')
            confirm: 是否确认执行
        """
        if not confirm:
            logger.info(f"Would rebuild {target} for {data_type}")
            return True

        logger.info(f"Starting rebuild: target={target}, data_type={data_type}")

        if target in ['raw', 'all']:
            stock_data = self.raw_engine.load_all_stocks(data_type, force_reload=True)
            if not stock_data:
                logger.warning("No stock data loaded")
                return False
            logger.info(f"Raw data rebuild completed")

        if target in ['factors', 'all']:
            logger.info("Starting factors rebuild with sliding window mode...")
            success = self.factor_engine.rebuild_factors(data_type, confirm=True)
            if success:
                logger.info(f"Factors rebuild completed")
            else:
                logger.error(f"Factors rebuild failed")

        if target in ['cs', 'all']:
            factor_df = self.factor_engine.load_factors(data_type)
            if factor_df is not None:
                factor_df = self.factor_engine.preprocess_factors(factor_df)
                cs_df = self.cs_engine.build_all_cross_sections(factor_df)
                self.cs_engine.save_cross_sections(cs_df, data_type)
            logger.info(f"Cross-section rebuild completed")

        logger.info(f"Rebuild {target} completed")
        return True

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