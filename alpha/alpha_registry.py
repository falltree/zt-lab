"""
Alpha 注册器 - 管理和记录Alpha
"""

import pandas as pd
import os
from datetime import datetime
from pathlib import Path
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha.alpha_registry')


class AlphaRegistry:
    """Alpha注册器"""

    def __init__(self, config):
        self.config = config
        self.storage_path = Path(config['storage'].get('alpha_path', './storage/alpha'))
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.alpha_history = []

    def register(self, alpha, metadata):
        """注册一个Alpha"""
        timestamp = datetime.now().isoformat()
        record = {
            'timestamp': timestamp,
            'name': metadata.get('name', f'alpha_{len(self.alpha_history)}'),
            'metadata': metadata
        }

        self.alpha_history.append(record)

        # 保存
        self._save_alpha(alpha, record['name'])
        logger.info(f"Registered alpha: {record['name']}")
        return record['name']

    def load(self, alpha_name):
        """加载已保存的Alpha"""
        alpha_path = self.storage_path / 'final' / f'{alpha_name}.pkl'
        if alpha_path.exists():
            return pd.read_pickle(alpha_path)
        return None

    def _save_alpha(self, alpha, alpha_name):
        """保存Alpha到文件"""
        final_dir = self.storage_path / 'final'
        final_dir.mkdir(exist_ok=True)

        save_path = final_dir / f'{alpha_name}.pkl'
        alpha.to_pickle(save_path)
        logger.info(f"Saved alpha to {save_path}")

    def list_alphas(self):
        """列出所有可用Alpha"""
        final_dir = self.storage_path / 'final'
        if not final_dir.exists():
            return []
        return sorted([p.stem for p in final_dir.glob('*.pkl')])
