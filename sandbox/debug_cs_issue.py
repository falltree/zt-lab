"""
调试 CS 问题
"""
import sys
from pathlib import Path
import polars as pl

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def debug_cs():
    test_dir = PROJECT_ROOT / "sandbox" / "test_min60_quick"

    cs_file = test_dir / "min60_cs_2022.parquet"
    if not cs_file.exists():
        print("❌ CS 文件不存在")
        return

    cs_df = pl.read_parquet(cs_file)
    print(f"✅ 读取 CS 数据: {len(cs_df)} 条")
    print()

    # 查看单一天的数据
    sample_date = cs_df['date'].unique()[0]
    print(f"🔍 检查单一天: {sample_date}")

    one_day_df = cs_df.filter(pl.col('date') == sample_date)
    print(f"   这一天的数据量: {len(one_day_df)}")
    print(f"   这一天的 session: {one_day_df['session'].unique()}")
    print()

    # 按 date 和 session 分组查看应该有多少股票
    for session in sorted(one_day_df['session'].unique()):
        session_df = one_day_df.filter(pl.col('session') == session)
        print(f"   Session {session}: {len(session_df)} 只股票")

    print()
    print("💡 问题找到了！")
    print("   CS 标准化只按 date 分组，但对于分钟数据，")
    print("   同一天有 4 个 session，应该按 ['date', 'session'] 分组！")


if __name__ == "__main__":
    debug_cs()
