#!/usr/bin/env python3
"""
测试修复后的60分钟raw数据单位转换
"""
import polars as pl
import sys
sys.path.insert(0, '/home/falltree/zt-lab')

from engines.raw.raw_engine import RawEngine

# 测试单个股票的转换
tdx_min5_path = "/home/falltree/tdxraw/5min"
test_file = f"{tdx_min5_path}/SH#600000.txt"

print("=" * 80)
print(f"{'测试60分钟数据单位转换修复':^78}")
print("=" * 80)
print(f"\n测试文件: {test_file}")

if __name__ == '__main__':
    result = RawEngine._process_single_stock_min60(test_file)
    
    if result is not None:
        print(f"\n✅ 处理成功！生成了 {len(result)} 条60分钟K线")
        
        # 查看某一天的数据
        sample_day = result.filter(result["datetime"].dt.date() == pl.date(2026, 4, 10))
        
        print(f"\n📅 2026年4月10日的60分钟K线 ({len(sample_day)}根):")
        print("-" * 90)
        print(f"{'时间':<18s} {'开盘':>10s} {'最高':>10s} {'最低':>10s} {'收盘':>10s} {'成交量(手)':>15s} {'成交额(万)':>15s}")
        print("-" * 90)
        
        for row in sample_day.sort("datetime").to_dicts():
            dt = row["datetime"]
            time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
            print(f"{time_str:<18s} {row['open']:>10.2f} {row['high']:>10.2f} {row['low']:>10.2f} {row['close']:>10.2f} {row['volume']:>15,} {row['amount']:>15,.2f}")
        
        # 验证总和
        total_volume = sample_day["volume"].sum()
        total_amount = sample_day["amount"].sum()
        print(f"\n📊 当日汇总:")
        print(f"   总成交量: {total_volume:,} 手")
        print(f"   总成交额: {total_amount:,.2f} 万元")
        
        # 检查单位是否合理
        avg_volume = result["volume"].mean()
        avg_amount = result["amount"].mean()
        
        print(f"\n📈 统计信息:")
        print(f"   平均每根K线成交量: {avg_volume:,.0f} 手")
        print(f"   平均每根K线成交额: {avg_amount:,.2f} 万元")
        
        # 验证单位转换是否正确
        if avg_volume < 1000000 and avg_amount < 100000:
            print(f"\n✅ 单位转换正确！数值范围合理")
        else:
            print(f"\n❌ 单位转换可能有问题，数值过大")
        
    else:
        print("\n❌ 处理失败")

print("\n" + "=" * 80)
