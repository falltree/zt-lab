import sys
import os
sys.path.insert(0, os.getcwd())
import pandas as pd
import time
import shutil
from utils.config import load_config
from engines.factor_engine import FactorEngine
config = load_config()
factor_engine = FactorEngine(config)
# 先备份原来的min60 factor数据
factors_dir = "storage/factors/min60"
if os.path.exists(factors_dir):
    print("Backing up existing min60 factors...")
    shutil.move(factors_dir, factors_dir + ".backup")
# 现在要只生成一个月，我先修改一下rebuild_factors，临时只做一个月
print("\n=== 测试一个月因子计算 ===")
# 复制一个临时的raw数据到单独的目录，只保留2022-01
import tempfile
import polars as pl
temp_dir = tempfile.mkdtemp()
try:
    print(f"Copying test month to {temp_dir}")
    test_month_path = "storage/raw/min60/year=2022/month=01"
    shutil.copytree(test_month_path, os.path.join(temp_dir, "year=2022", "month=01"))
    # 临时修改raw_path，指向temp_dir
    original_raw_path = config['storage']['raw_path']
    config['storage']['raw_path'] = temp_dir
    # 调用rebuild_factors
    t0 = time.time()
    success = factor_engine.rebuild_factors('min60', confirm=True)
    t1 = time.time()
    print(f"\n=== Complete ===")
    print(f"Time: {t1 - t0:.2f} seconds")
    print(f"Success: {success}")
    # 检查生成的结果
    import glob
    generated = glob.glob("storage/factors/min60/*/*/data.parquet")
    print(f"Generated files: {len(generated)}")
    if generated:
        df = pd.read_parquet(generated[0])
        print(f"Records: {len(df)}")
        print(f"Columns: {df.columns[:10]}...")
finally:
    # 恢复
    config['storage']['raw_path'] = original_raw_path
    import shutil
    shutil.rmtree(temp_dir)
print("\n✅ Done!")
