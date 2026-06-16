
"""
生成60分钟全量数据：raw数据、因子缓存、cs缓存
执行完整的 dh.rebuild('all', 'min60', confirm=True)
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from utils.logger import AlphaLogger
from utils.config import load_config
from datahub import DataHub

def main():
    logger = AlphaLogger('build_min60')
    
    logger.info("=" * 80)
    logger.info("60分钟全量数据重建开始")
    logger.info("=" * 80)
    
    # 加载配置
    config = load_config()
    
    # 检查通达信数据目录
    tdx_path = Path(config['data_source']['tdx_path'])
    logger.info(f"通达信数据路径: {tdx_path}")
    
    if not tdx_path.exists():
        logger.error(f"⚠️ 通达信数据路径不存在: {tdx_path}")
        return False
    
    # 检查是否有5分钟数据文件
    files = list(tdx_path.glob("*5min*")) + list(tdx_path.glob("*5分钟*"))
    logger.info(f"找到 {len(files)} 个5分钟数据文件")
    
    if not files:
        logger.warning("⚠️ 没有找到5分钟数据文件，可能无法生成60分钟数据")
    
    # 创建DataHub实例
    logger.info("\n初始化DataHub...")
    dh = DataHub(config)
    
    # 执行完整的重建流程
    logger.info("\n" + "=" * 80)
    logger.info("执行完整重建: dh.rebuild('all', 'min60', confirm=True)")
    logger.info("=" * 80)
    
    success = dh.rebuild('all', 'min60', confirm=True)
    
    if success:
        logger.info("\n" + "=" * 80)
        logger.info("🎉 60分钟全量数据重建成功完成！")
        logger.info("=" * 80)
        
        # 验证输出目录
        raw_path = Path(config['storage']['raw_path']) / 'min60'
        factors_path = Path(config['storage']['factors_path']) / 'min60'
        cs_path = Path(config['storage']['cs_path']) / 'min60'
        
        logger.info(f"\n数据目录验证:")
        logger.info(f"  raw数据: {raw_path} {'✓' if raw_path.exists() else '✗'}")
        logger.info(f"  因子缓存: {factors_path} {'✓' if factors_path.exists() else '✗'}")
        logger.info(f"  cs缓存: {cs_path} {'✓' if cs_path.exists() else '✗'}")
        
        return True
    else:
        logger.error("\n❌ 60分钟全量数据重建失败")
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger = AlphaLogger('build_min60')
        logger.error(f"执行失败: {e}", exc_info=True)
        sys.exit(1)
