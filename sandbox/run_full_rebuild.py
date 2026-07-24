#!/usr/bin/env python3
"""
完整的min60数据重建流程，严格计时
"""
import sys
import time
import subprocess
from datetime import datetime

def run_command(cmd, description):
    """运行命令并计时"""
    print(f"\n{'='*80}")
    print(f"🚀 {description}")
    print(f"{'='*80}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"执行命令: {cmd}")
    
    start = time.time()
    
    result = subprocess.run(cmd, shell=True, cwd="/home/falltree/zt-lab")
    
    elapsed = time.time() - start
    minutes, seconds = divmod(elapsed, 60)
    
    print(f"\n✅ {description} 完成!")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"耗时: {elapsed:.2f} 秒 ({minutes:.0f} 分 {seconds:.1f} 秒)")
    
    if result.returncode != 0:
        print(f"\n❌❌❌ 命令执行失败! 返回码: {result.returncode}")
        return False, elapsed
    return True, elapsed

def main():
    print("="*80)
    print("完整的min60数据重建流程")
    print(f"开始总时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    overall_start = time.time()
    all_passed = True
    timings = {}
    
    # 1. 重建 min60 raw
    success, elapsed = run_command("python3 datahub.py rebuild raw min60", "重建min60 raw数据")
    if not success:
        all_passed = False
    timings["raw"] = elapsed
    
    if not all_passed:
        print("\n❌ raw重建失败,终止流程")
        return 1
    
    # 2. 验证 50个股票
    print(f"\n{'='*80}")
    print("🔍 验证50个股票与5分钟源数据一致性")
    print(f"{'='*80}")
    verify_start = time.time()
    # 使用我们的验证脚本
    verify_cmd = "python3 sandbox/verify_production_min60.py"
    success, verify_elapsed = run_command(verify_cmd, "验证50个股票100%一致性")
    if not success:
        all_passed = False
    timings["verify"] = verify_elapsed
    
    if not all_passed:
        print("\n❌ 验证失败,终止流程")
        return 1
    
    # 3. 重建 min60 factor
    success, elapsed = run_command("python3 datahub.py rebuild factor min60", "重建min60 factor数据")
    if not success:
        all_passed = False
    timings["factor"] = elapsed
    
    if not all_passed:
        print("\n❌ factor重建失败,终止流程")
        return 1
    
    # 4. 重建 min60 cs
    success, elapsed = run_command("python3 datahub.py rebuild cs min60", "重建min60 cs数据")
    if not success:
        all_passed = False
    timings["cs"] = elapsed
    
    # 统计总耗时
    overall_elapsed = time.time() - overall_start
    total_minutes, total_seconds = divmod(overall_elapsed, 60)
    hours, remaining_minutes = divmod(total_minutes, 60)
    
    print(f"\n{'='*80}")
    print(f"✅✅✅ 完整重建流程完成!")
    print(f"结束总时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print(f"各步骤耗时:")
    for name, t in timings.items():
        m, s = divmod(t, 60)
        print(f"  {name:10s}: {t:.2f} 秒 ({m:.0f} 分 {s:.1f} 秒)")
    
    print(f"\n总耗时: {overall_elapsed:.2f} 秒 ({hours:.0f} 小时 {remaining_minutes:.0f} 分 {total_seconds:.1f} 秒)")
    print(f"="*80)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
