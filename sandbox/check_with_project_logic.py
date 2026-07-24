"""
使用项目自带逻辑检查数据 - 回答用户的三个问题
1. update的检查逻辑：对比通达信源数据最新日期 vs 系统存储数据日期
2. StateManager的控制流程
3. 使用项目自带验证程序
"""

import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from datetime import date
from pathlib import Path
import polars as pl

from core.state_manager import StateManager
from core.path_guard import PathGuard
from core.logger import Logger
from engines.factors.factor_validator import FactorValidator
from engines.raw.incremental_loader import get_latest_date_in_storage

logger = Logger.get_logger("data_check", "datahub")

print("=" * 80)
print("使用项目自带逻辑检查数据")
print("=" * 80)

# ==================== 问题1：update的检查逻辑 ====================
print("\n[1] update的检查逻辑")
print("-" * 60)

# 获取通达信源数据路径
tdx_daily_path = Path(PathGuard.get_tdx_raw_path("daily"))
print(f"通达信源数据路径: {tdx_daily_path}")

if tdx_daily_path.exists():
    # 读取一个通达信源文件，获取最新日期
    txt_files = sorted(tdx_daily_path.glob("*.txt"))
    print(f"找到 {len(txt_files)} 个通达信源文件")
    
    if txt_files:
        # 读取第一个文件，解析获取所有日期
        from engines.raw.parser_tdx import parse_daily_txt_file
        df = parse_daily_txt_file(txt_files[0])
        if df is not None and len(df) > 0:
            tdx_latest_date = df['date'].max()
            print(f"通达信源数据最新日期: {tdx_latest_date}")

# 获取系统存储的raw_daily最新日期
print("\n系统存储raw_daily:")
raw_latest = get_latest_date_in_storage("daily")
print(f"  latest: {raw_latest}")

# ==================== 问题2：StateManager的控制流程 ====================
print("\n[2] StateManager的控制流程")
print("-" * 60)

StateManager.load()
print(f"当前状态:")
print(f"  raw_daily:      {StateManager.get_last_update('raw_daily')}")
print(f"  factor_daily:   {StateManager.get_last_update('factor_daily')}")
print(f"  cs_daily:       {StateManager.get_last_update('cs_daily')}")
print(f"  datahub:        {StateManager.get_last_update('datahub')}")

print("\nStateManager的更新点:")
print("  1. raw_daily: 在 engines/raw/incremental_loader.py 第231行更新")
print("  2. factor_daily: 在 engines/factors/factor_engine.py 第556行更新")
print("  3. cs_daily: 在 engines/cs/cs_engine.py 第191行更新")
print("  4. datahub: 在 datahub.py 第224行更新")

# ==================== 问题3：使用项目自带验证程序 ====================
print("\n[3] 使用项目自带验证程序FactorValidator")
print("-" * 60)

result = FactorValidator.validate_storage("daily")
print(f"验证结果: {'✓' if result['valid'] else '✗'}")
if result['errors']:
    print(f"错误: {result['errors']}")
if result['warnings']:
    print(f"警告: {result['warnings']}")
if result['stats']:
    print(f"统计: {result['stats']}")

print("\n" + "=" * 80)
print("问题总结")
print("=" * 80)
print("""
问题1：update的检查逻辑
  正确逻辑：检查通达信源数据最新日期 vs 系统存储raw_daily最新日期
  对比两者是否一致，不一致则执行增量更新

问题2：StateManager的控制流程
  各个模块在完成处理后分别更新自己的状态：
  - raw_daily: incremental_loader.py 更新
  - factor_daily: factor_engine.py 更新
  - cs_daily: cs_engine.py 更新
  - datahub: datahub.py 最后更新
  
  当前状态缺失的原因：可能是之前的rebuild流程某个环节没有成功调用save()

问题3：验证程序
  项目自带：FactorValidator.validate_storage("daily")
  位置：engines/factors/factor_validator.py
""")
