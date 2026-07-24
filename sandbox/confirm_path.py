"""确认数据路径"""
import sys
sys.path.insert(0, '/home/falltree/zt-lab')
from core.path_guard import PathGuard

print("=" * 80)
print("确认数据路径")
print("=" * 80)

# 检查PathGuard返回的路径
raw_path = PathGuard.get_raw_path("daily")
print(f"\nPathGuard.get_raw_path('daily') = {raw_path}")

# 检查这个路径是否存在
from pathlib import Path
p = Path(raw_path)
print(f"\n路径存在: {p.exists()}")
print(f"是目录: {p.is_dir()}")

# 列出year目录
if p.exists():
    print(f"\nyear目录列表:")
    for year_dir in sorted(p.glob("year=*"))[:5]:
        print(f"  {year_dir.name}")
        # 列出month子目录
        for month_dir in sorted(year_dir.glob("month=*"))[:3]:
            print(f"    {month_dir.name}")
    
    # 检查2025年1月的数据文件
    print(f"\n检查2025年1月的数据文件:")
    data_file = p / "year=2025" / "month=01" / "data.parquet"
    print(f"文件路径: {data_file}")
    print(f"文件存在: {data_file.exists()}")
    if data_file.exists():
        print(f"文件大小: {data_file.stat().st_size / 1024:.2f} KB")
