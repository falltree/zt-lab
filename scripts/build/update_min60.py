from pathlib import Path
from datahub import DataHub
from utils.config import load_config
from utils.logger import AlphaLogger

logger = AlphaLogger('update_min60')

print("=" * 80)
print("执行 min60 数据增量更新")
print("=" * 80)

config = load_config()
dh = DataHub(config)

result = dh.update('all', 'min60', confirm=True)

print("\n" + "=" * 80)
if result:
    print("✅ min60 数据增量更新成功！")
else:
    print("❌ min60 数据增量更新失败！")
print("=" * 80)
