import json
import os
import pickle
import shutil
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Dict, Any, List
from utils.logger import AlphaLogger

logger = AlphaLogger('state_manager')

class TrainState:
    IDLE = 'idle'
    LOADING = 'loading'
    IC_COMPUTING = 'ic_computing'
    MODEL_TRAINING = 'model_training'
    WALKFORWARD = 'walkforward'
    OUTPUTTING = 'outputting'
    COMPLETED = 'completed'
    FAILED = 'failed'
    INTERRUPTED = 'interrupted'

class StateManager:
    """训练状态管理器 - 支持断点恢复"""

    def __init__(self, config):
        self.config = config
        self.state_dir = Path('storage/models/state')
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / 'train_state.json'
        self.checkpoint_file = self.state_dir / 'checkpoint.pkl'
        self.history_file = self.state_dir / 'history.json'

        self.state = {
            'status': TrainState.IDLE,
            'current_task': None,
            'current_step': None,
            'progress': 0.0,
            'start_time': None,
            'end_time': None,
            'last_update': None,
            'train_date_range': {'start': None, 'end': None},
            'ic_results': None,
            'significant_factors': None,
            'model_paths': {},
            'walkforward_results': None,
            'incremental_date': None,
            'errors': [],
            'warnings': []
        }

        self.checkpoint_data = {
            'loader_state': None,
            'ic_state': None,
            'model_state': None,
            'walkforward_state': None,
            'data_loaded': False,
            'ic_computed': False,
            'models_trained': False,
            'walkforward_done': False
        }

        self.load_state()

    def load_state(self):
        """从文件加载状态"""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    self.state = json.load(f)
                logger.info(f"State loaded from {self.state_file}")
            except Exception as e:
                logger.warning(f"Failed to load state: {e}")

        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, 'rb') as f:
                    self.checkpoint_data = pickle.load(f)
                logger.info("Checkpoint data loaded")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}")

    def save_state(self):
        """保存状态到文件"""
        try:
            self.state['last_update'] = datetime.now().isoformat()
            with open(self.state_file, 'w', encoding='utf-8') as f:
                json.dump(self.state, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def save_checkpoint(self):
        """保存断点数据"""
        try:
            with open(self.checkpoint_file, 'wb') as f:
                pickle.dump(self.checkpoint_data, f)
            logger.debug("Checkpoint saved")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def update_status(self, status: str):
        """更新状态"""
        old_status = self.state['status']
        self.state['status'] = status
        self.state['last_update'] = datetime.now().isoformat()
        logger.info(f"Status: {old_status} -> {status}")
        self.save_state()

    def update_task(self, task: str, step: str = None):
        """更新当前任务"""
        self.state['current_task'] = task
        self.state['current_step'] = step
        self.state['start_time'] = datetime.now().isoformat()
        logger.info(f"Task: {task} | Step: {step}")
        self.save_state()

    def update_progress(self, progress: float, msg: str = None):
        """更新进度"""
        self.state['progress'] = progress
        if msg:
            logger.debug(f"Progress {progress:.1f}%: {msg}")
        if progress % 10 < 1:
            self.save_state()

    def set_date_range(self, start_date: str, end_date: str):
        """设置训练日期范围"""
        self.state['train_date_range'] = {'start': start_date, 'end': end_date}
        self.save_state()

    def set_incremental_date(self, incremental_date: str):
        """设置增量训练起始日期"""
        self.state['incremental_date'] = incremental_date
        self.save_state()

    def set_ic_results(self, ic_results: Dict):
        """保存IC计算结果"""
        self.state['ic_results'] = {
            'timestamp': datetime.now().isoformat(),
            'n_factors': len(ic_results) if ic_results else 0
        }
        self.checkpoint_data['ic_state'] = ic_results
        self.checkpoint_data['ic_computed'] = True
        self.save_state()
        self.save_checkpoint()

    def set_significant_factors(self, factors: List[str]):
        """保存显著因子列表"""
        self.state['significant_factors'] = factors
        self.save_state()

    def add_model_path(self, model_name: str, model_path: str):
        """添加模型路径"""
        self.state['model_paths'][model_name] = model_path
        self.save_state()

    def set_walkforward_results(self, results: Any):
        """保存WalkForward结果"""
        self.checkpoint_data['walkforward_state'] = results
        self.checkpoint_data['walkforward_done'] = True
        self.state['walkforward_results'] = {
            'timestamp': datetime.now().isoformat()
        }
        self.save_state()
        self.save_checkpoint()

    def mark_data_loaded(self):
        """标记数据已加载"""
        self.checkpoint_data['data_loaded'] = True
        self.save_checkpoint()

    def mark_models_trained(self):
        """标记模型已训练"""
        self.checkpoint_data['models_trained'] = True
        self.save_checkpoint()

    def add_error(self, error_msg: str):
        """添加错误"""
        self.state['errors'].append({
            'timestamp': datetime.now().isoformat(),
            'error': error_msg
        })
        logger.error(f"Training error: {error_msg}")
        self.save_state()

    def add_warning(self, warning_msg: str):
        """添加警告"""
        self.state['warnings'].append({
            'timestamp': datetime.now().isoformat(),
            'warning': warning_msg
        })
        logger.warning(f"Training warning: {warning_msg}")
        self.save_state()

    def complete_training(self):
        """完成训练"""
        self.state['status'] = TrainState.COMPLETED
        self.state['end_time'] = datetime.now().isoformat()
        self.state['progress'] = 100.0
        self.save_state()
        logger.info("Training completed successfully")

    def fail_training(self, error_msg: str):
        """训练失败"""
        self.state['status'] = TrainState.FAILED
        self.state['end_time'] = datetime.now().isoformat()
        self.add_error(error_msg)
        logger.error(f"Training failed: {error_msg}")

    def interrupt_training(self):
        """中断训练"""
        self.state['status'] = TrainState.INTERRUPTED
        self.state['end_time'] = datetime.now().isoformat()
        self.save_state()
        logger.warning("Training interrupted - can resume from checkpoint")

    def reset(self):
        """重置所有状态"""
        self.state = {
            'status': TrainState.IDLE,
            'current_task': None,
            'current_step': None,
            'progress': 0.0,
            'start_time': None,
            'end_time': None,
            'last_update': None,
            'train_date_range': {'start': None, 'end': None},
            'ic_results': None,
            'significant_factors': None,
            'model_paths': {},
            'walkforward_results': None,
            'incremental_date': None,
            'errors': [],
            'warnings': []
        }
        self.checkpoint_data = {
            'loader_state': None,
            'ic_state': None,
            'model_state': None,
            'walkforward_state': None,
            'data_loaded': False,
            'ic_computed': False,
            'models_trained': False,
            'walkforward_done': False
        }

        for f in [self.state_file, self.checkpoint_file]:
            if f.exists():
                f.unlink()
        logger.info("State reset complete")

    def get_state_summary(self) -> Dict[str, Any]:
        """获取状态摘要"""
        return {
            'status': self.state['status'],
            'current_task': self.state['current_task'],
            'current_step': self.state['current_step'],
            'progress': f"{self.state['progress']:.1f}%",
            'date_range': self.state['train_date_range'],
            'incremental_date': self.state['incremental_date'],
            'significant_factors_count': len(self.state.get('significant_factors') or []),
            'model_count': len(self.state.get('model_paths') or {}),
            'error_count': len(self.state['errors']),
            'start_time': self.state.get('start_time'),
            'last_update': self.state.get('last_update'),
            'can_resume': self.state['status'] == TrainState.INTERRUPTED,
            'data_loaded': self.checkpoint_data.get('data_loaded', False),
            'ic_computed': self.checkpoint_data.get('ic_computed', False),
            'models_trained': self.checkpoint_data.get('models_trained', False),
            'walkforward_done': self.checkpoint_data.get('walkforward_done', False)
        }

    def show_state(self):
        """显示详细状态"""
        summary = self.get_state_summary()
        print("\n" + "="*60)
        print("TrainHub 训练状态")
        print("="*60)
        print(f"状态:          {summary['status']}")
        print(f"当前任务:       {summary['current_task']}")
        print(f"当前步骤:       {summary['current_step']}")
        print(f"进度:          {summary['progress']}")
        print(f"日期范围:       {summary['date_range']}")
        print(f"增量训练日期:   {summary['incremental_date']}")
        print("-"*60)
        print(f"显著因子数:     {summary['significant_factors_count']}")
        print(f"模型数量:       {summary['model_count']}")
        print(f"错误数量:       {summary['error_count']}")
        print("-"*60)
        print(f"可断点恢复:     {summary['can_resume']}")
        print(f"数据已加载:     {summary['data_loaded']}")
        print(f"IC已计算:       {summary['ic_computed']}")
        print(f"模型已训练:     {summary['models_trained']}")
        print(f"WalkForward完成: {summary['walkforward_done']}")
        print("-"*60)
        print(f"开始时间:       {summary['start_time']}")
        print(f"最后更新:       {summary['last_update']}")
        print("="*60 + "\n")

        if self.state['errors']:
            print("最近错误:")
            for err in self.state['errors'][-3:]:
                print(f"  [{err['timestamp']}] {err['error']}")

        return summary

    def get_checkpoint(self) -> Dict:
        """获取断点数据"""
        return self.checkpoint_data

    def update_checkpoint(self, key: str, value: Any):
        """更新断点数据"""
        self.checkpoint_data[key] = value
        self.save_checkpoint()

    def load_history(self) -> List[Dict]:
        """加载训练历史"""
        if self.history_file.exists():
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def save_to_history(self, run_info: Dict):
        """保存到训练历史"""
        history = self.load_history()
        history.append({
            'timestamp': datetime.now().isoformat(),
            **run_info
        })
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    def rollback_to(self, checkpoint_name: str):
        """回滚到指定检查点"""
        checkpoint_path = self.state_dir / f'{checkpoint_name}.pkl'
        if checkpoint_path.exists():
            try:
                with open(checkpoint_path, 'rb') as f:
                    self.checkpoint_data = pickle.load(f)
                logger.info(f"Rolled back to {checkpoint_name}")
                return True
            except Exception as e:
                logger.error(f"Rollback failed: {e}")
                return False
        return False
