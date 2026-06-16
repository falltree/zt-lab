import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import load_config
from datahub import DataHub
from engines.debug_engine import DebugEngine

def main():
    print("=" * 60)
    print("双轨系统测试")
    print("=" * 60)
    
    config = load_config()
    
    print("\n1. 测试DataHub")
    dh = DataHub(config)
    
    print("\n2. 测试DebugEngine")
    debug = DebugEngine(config)
    
    print("\n3. 获取股票列表")
    symbols = debug.get_symbol_list()
    print(f"共发现 {len(symbols)} 只股票")
    if len(symbols) > 0:
        print(f"前5只: {symbols[:5]}")
    
    print("\n4. 测试计算轨（不恢复symbol）")
    try:
        raw_data = dh.load_raw_data(restore_symbols=False)
        if raw_data:
            print(f"原始数据: {len(raw_data)} 只股票")
            for key, df in list(raw_data.items())[:1]:
                print(f"示例数据: {len(df)} 条记录")
                print(f"列名: {df.columns.tolist()}")
                print(df.head())
    except Exception as e:
        print(f"加载原始数据失败: {e}")
    
    print("\n5. 测试观测轨（恢复symbol）")
    try:
        raw_data_with_symbol = dh.load_raw_data(restore_symbols=True)
        if raw_data_with_symbol:
            print(f"原始数据（带symbol）: {len(raw_data_with_symbol)} 只股票")
            for key, df in list(raw_data_with_symbol.items())[:1]:
                print(f"示例数据: {len(df)} 条记录")
                print(f"列名: {df.columns.tolist()}")
                print(df.head())
    except Exception as e:
        print(f"加载原始数据（带symbol）失败: {e}")
    
    print("\n6. 测试数据质量检查")
    try:
        quality_report = debug.inspect_data_quality()
        print("数据质量报告:")
        for key, value in quality_report.items():
            print(f"  {key}: {value}")
    except Exception as e:
        print(f"数据质量检查失败: {e}")
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)

if __name__ == "__main__":
    main()
