"""
Event Templates - 事件模板
预定义的事件模板库
"""
from typing import Dict, List, Callable


class EventTemplates:
    """
    事件模板库
    """
    
    TEMPLATES = {
        'breakout_20d': {
            'name': '20日突破',
            'description': '价格突破20日最高点',
            'params': {'window': 20, 'threshold': 0.0},
            'expected_return_horizon': 5
        },
        'breakout_60d': {
            'name': '60日突破',
            'description': '价格突破60日最高点',
            'params': {'window': 60, 'threshold': 0.0},
            'expected_return_horizon': 10
        },
        'volume_surge_3x': {
            'name': '成交量放大3倍',
            'description': '成交量超过20日均量的3倍',
            'params': {'window': 20, 'threshold': 3.0},
            'expected_return_horizon': 5
        },
        'reversal_5pct': {
            'name': '5%反弹',
            'description': '下跌超过5%后的反弹',
            'params': {'window': 5, 'threshold': -0.05},
            'expected_return_horizon': 5
        },
        'gap_up': {
            'name': '跳空上涨',
            'description': '开盘价高于前一日最高价',
            'params': {'gap_threshold': 0.01},
            'expected_return_horizon': 3
        },
        'gap_down': {
            'name': '跳空下跌',
            'description': '开盘价低于前一日最低价',
            'params': {'gap_threshold': -0.01},
            'expected_return_horizon': 3
        }
    }
    
    @classmethod
    def get_template(cls, name: str) -> Dict:
        """获取事件模板"""
        return cls.TEMPLATES.get(name)
    
    @classmethod
    def list_templates(cls) -> List[str]:
        """列出所有模板名称"""
        return list(cls.TEMPLATES.keys())
    
    @classmethod
    def get_all_templates(cls) -> Dict[str, Dict]:
        """获取所有模板"""
        return cls.TEMPLATES.copy()
