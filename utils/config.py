import yaml
import os

def load_config(config_path=None):
    """加载配置文件（优先读取根目录的config.yaml）"""
    if config_path is None:
        # 优先检查根目录的config.yaml
        root_config = 'config.yaml'
        if os.path.exists(root_config):
            config_path = root_config
        else:
            config_path = 'config/config.yaml'
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config

def get_project_root():
    """获取项目根目录"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))