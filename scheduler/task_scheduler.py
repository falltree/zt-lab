import time
from multiprocessing import Pool
from utils.logger import AlphaLogger
from trainer.state_manager import StateManager

logger = AlphaLogger('task_scheduler')

class TaskScheduler:
    """任务调度器"""
    
    def __init__(self, config):
        self.config = config
        self.task_queue = []
        self.completed_tasks = set()
        self.state_manager = StateManager(config)
        self.num_processes = config['engines']['num_processes']
    
    def add_task(self, task_name, func, dependencies=[], priority=1):
        """添加任务"""
        self.task_queue.append({
            'name': task_name,
            'func': func,
            'dependencies': dependencies,
            'priority': priority,
            'status': 'pending'
        })
        logger.info(f"Added task: {task_name} (priority: {priority})")
    
    def _execute_task(self, task):
        """执行单个任务"""
        try:
            self.state_manager.set_task(task['name'])
            result = task['func']()
            return {'task': task['name'], 'success': True, 'result': result}
        except Exception as e:
            logger.error(f"Task {task['name']} failed: {e}")
            self.state_manager.add_error(e)
            return {'task': task['name'], 'success': False, 'error': str(e)}
    
    def run(self):
        """运行所有任务"""
        logger.info("Starting task scheduler...")
        self.state_manager.set_status('running')
        
        while self.task_queue:
            ready_tasks = [
                t for t in self.task_queue
                if t['status'] == 'pending'
                and set(t['dependencies']).issubset(self.completed_tasks)
            ]
            
            if not ready_tasks:
                pending_tasks = [t for t in self.task_queue if t['status'] == 'pending']
                if pending_tasks:
                    logger.warning(f"Deadlock detected or all tasks blocked: {[t['name'] for t in pending_tasks]}")
                break
            
            ready_tasks.sort(key=lambda x: -x['priority'])
            
            with Pool(processes=min(self.num_processes, len(ready_tasks))) as pool:
                results = pool.map(self._execute_task, ready_tasks)
            
            for result in results:
                if result['success']:
                    self.completed_tasks.add(result['task'])
                    self.state_manager.add_result(result['task'], result.get('result'))
                    
                    task_idx = next((i for i, t in enumerate(self.task_queue) if t['name'] == result['task']), -1)
                    if task_idx != -1:
                        self.task_queue[task_idx]['status'] = 'completed'
                    
                    logger.info(f"Task completed: {result['task']}")
                else:
                    task_idx = next((i for i, t in enumerate(self.task_queue) if t['name'] == result['task']), -1)
                    if task_idx != -1:
                        self.task_queue[task_idx]['status'] = 'failed'
        
        self.state_manager.complete_task()
        self.state_manager.save_state()
        
        logger.info(f"Scheduler completed. {len(self.completed_tasks)}/{len(self.task_queue)} tasks succeeded")
        
        if self.state_manager.state['errors']:
            logger.error(f"Errors occurred: {len(self.state_manager.state['errors'])}")
        
        return self.state_manager.get_state_summary()
    
    def get_status(self):
        """获取当前状态"""
        return self.state_manager.get_state_summary()