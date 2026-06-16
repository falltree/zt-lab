"""
State Learning - 状态学习
从历史数据学习市场状态转换概率
"""
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict

from core.logger import Logger

logger = Logger.get_logger("state_learning", "datahub")


class StateLearning:
    """
    市场状态学习器
    """
    
    def __init__(self):
        self.transition_matrix = None
        self.state_priors = None
        self.state_names = []
    
    def fit(self, states: List[str]) -> 'StateLearning':
        """
        学习状态转换概率
        
        Args:
            states: 市场状态序列
            
        Returns:
            self
        """
        if len(states) < 2:
            return self
        
        # 获取所有唯一状态
        self.state_names = sorted(set(states))
        n_states = len(self.state_names)
        
        # 初始化计数矩阵
        counts = np.zeros((n_states, n_states))
        state_to_idx = {s: i for i, s in enumerate(self.state_names)}
        
        # 统计转换次数
        for i in range(len(states) - 1):
            from_state = states[i]
            to_state = states[i + 1]
            counts[state_to_idx[from_state], state_to_idx[to_state]] += 1
        
        # 计算转换概率
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # 避免除零
        self.transition_matrix = counts / row_sums
        
        # 计算先验概率
        self.state_priors = np.zeros(n_states)
        for state in states:
            self.state_priors[state_to_idx[state]] += 1
        self.state_priors /= len(states)
        
        logger.info(f"Fitted state learning with {n_states} states")
        
        return self
    
    def predict_next_state(self, current_state: str) -> str:
        """
        预测下一个状态
        
        Args:
            current_state: 当前状态
            
        Returns:
            预测的下一个状态
        """
        if self.transition_matrix is None:
            return current_state
        
        if current_state not in self.state_names:
            # 随机选择一个状态
            idx = np.random.randint(len(self.state_names))
            return self.state_names[idx]
        
        idx = self.state_names.index(current_state)
        probs = self.transition_matrix[idx]
        next_idx = np.random.choice(len(probs), p=probs)
        
        return self.state_names[next_idx]
    
    def get_transition_prob(self, from_state: str, to_state: str) -> float:
        """
        获取状态转换概率
        
        Args:
            from_state: 起始状态
            to_state: 目标状态
            
        Returns:
            转换概率
        """
        if self.transition_matrix is None:
            return 0.0
        
        if from_state not in self.state_names or to_state not in self.state_names:
            return 0.0
        
        from_idx = self.state_names.index(from_state)
        to_idx = self.state_names.index(to_state)
        
        return float(self.transition_matrix[from_idx, to_idx])
    
    def get_stationary_distribution(self) -> Dict[str, float]:
        """
        获取平稳分布
        
        Returns:
            各状态的平稳概率
        """
        if self.transition_matrix is None:
            return {}
        
        # 计算特征值和特征向量
        eigenvalues, eigenvectors = np.linalg.eig(self.transition_matrix.T)
        
        # 找到特征值为1的特征向量
        idx = np.argmin(np.abs(eigenvalues - 1))
        stationary = np.abs(eigenvectors[:, idx])
        stationary = stationary / stationary.sum()
        
        return {
            state: float(prob) 
            for state, prob in zip(self.state_names, stationary)
        }
