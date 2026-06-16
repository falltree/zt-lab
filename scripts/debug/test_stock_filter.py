"""
快速测试股票过滤功能
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import AlphaLogger
from utils.config import load_config
from engines.stock_filter import StockFilter

logger = AlphaLogger('test_filter')


def test_filter():
    """测试过滤器"""
    logger.info("Testing stock filter...")
    
    config = load_config()
    
    # 创建过滤器
    filter = StockFilter(config)
    
    # 加载股票信息
    filter.load_stock_info()
    
    logger.info(f"Loaded {len(filter.stock_info_cache)} stock info")
    
    # 打印一些示例
    count = 0
    st_count = 0
    bj_count = 0
    
    print("\nSample stocks:")
    print("-" * 60)
    
    for code, info in list(filter.stock_info_cache.items())[:20]:
        if len(code) != 8:  # 只打印完整代码
            continue
        
        count += 1
        
        status = []
        if info['is_st']:
            status.append("ST")
            st_count += 1
        if info['is_bj']:
            status.append("BEIJING")
            bj_count += 1
        
        status_str = f"[{', '.join(status)}]" if status else "[OK]"
        
        print(f"{count:2d}. {code} - {info['stock_name']:10s} {status_str}")
    
    print("-" * 60)
    print(f"\nTotal: {count} samples")
    print(f"ST stocks found: {st_count}")
    print(f"Beijing stocks found: {bj_count}")
    
    # 测试过滤
    filtered = filter.get_filtered_stock_list()
    print(f"\nFiltered valid stocks: {len(filtered)}")
    
    # 打印几个过滤后的
    print("\nTop 10 filtered stocks:")
    print("-" * 60)
    for i, code in enumerate(filtered[:10]):
        info = filter.get_stock_info(code)
        if info:
            print(f"{i+1:2d}. {code} - {info['stock_name']}")
    
    print("\n" + "=" * 60)
    print("Filter test completed!")
    print("=" * 60)
    
    return True


if __name__ == "__main__":
    test_filter()
