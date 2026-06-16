import os 
from pathlib import Path 
from datahub import DataHub 
from utils.config import load_config 
from utils.logger import AlphaLogger 

logger = AlphaLogger('AUTO_FIX_REBUILD') 

print("=" * 80) 
print("自动修复并开始60分钟全量重建...") 
print("=" * 80) 

# 步骤1: 修改配置文件 
project_root = Path("/home/falltree/zt-lab") 
config_path = project_root / "config" / "config.yaml" 

logger.info("\n[1/4] 修改配置文件...") 
if config_path.exists(): 
    with open(config_path, 'r', encoding='utf-8') as f: 
        content = f.read() 
    
    if 'recursive: false' in content: 
        content = content.replace('recursive: false', 'recursive: true') 
        with open(config_path, 'w', encoding='utf-8') as f: 
            f.write(content) 
        logger.info("✅ recursive: false -> true") 
    else: 
        logger.info("ℹ️ recursive已经是true") 
else: 
    logger.error("❌ 配置文件不存在！") 
    exit(1) 

# 步骤2: 初始化DataHub 
logger.info("\n[2/4] 初始化DataHub...") 
config = load_config() 
dh = DataHub(config) 
logger.info("✅ DataHub初始化成功") 

# 步骤3: 开始全量重建 
logger.info("\n[3/4] 开始60分钟全量重建...") 
logger.info("=" * 80) 
result = dh.rebuild('all', 'min60', confirm=True) 

# 步骤4: 完成 
logger.info("\n[4/4] 任务完成...") 
print("\n" + "=" * 80) 
if result: 
    print("✅ 60分钟全量数据重建成功完成！") 
    print("✅ Raw层 + 因子层 + CS层，全部完成！") 
else: 
    print("❌ 重建失败！") 
print("=" * 80)
