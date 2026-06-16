"""Alpha审计系统集成测试"""

import pandas as pd
import numpy as np
import polars as pl
import random
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from alpha_audit import audit_alpha, print_audit_summary, AUDIT_CONFIG

logger = AlphaLogger("alpha_audit_test")


def get_raw_factors():
    """获取原始因子列表"""
    return [
        "zl1", "zl2", "zl3", "zl6", "zl12",
        "qd", "sd", "zd", "jqd", "jsd", "jzd",
        "mb", "ub", "lb", "bb", "band_width",
        "ma5", "ma10", "ma20", "ma30", "ma60", "ma135",
        "vol", "mavol5", "mavol35",
        "dif", "dea", "macd",
        "mtm", "mtmma",
        "cci",
        "pdi", "mdi", "adx",
        "br", "ar",
        "cr",
        "vr",
        "psy",
        "adtm",
        "k", "d", "j",
        "rsi1", "rsi2", "rsi3"
    ]


def generate_simple_alphas(factor_df, num_alphas=50):
    """生成简单的Alpha候选（仅add/sub）"""
    alphas = []
    factor_names = factor_df.columns.tolist()

    for i in range(num_alphas):
        # 随机选择2个因子
        if len(factor_names) < 2:
            continue

        names = random.sample(factor_names, 2)
        f1 = factor_df[names[0]]
        f2 = factor_df[names[1]]

        # 简单组合
        if random.random() < 0.5:
            alpha = f1 + f2
        else:
            alpha = f1 - f2

        alphas.append({
            "alpha": alpha,
            "name": f"Alpha_{i}",
            "structure": {
                "depth": 2,
                "n_factors": 2,
                "n_ops": 1
            }
        })

    return alphas


def run_audit_test():
    """运行完整的Alpha审计系统测试"""
    print("=" * 80)
    print("Alpha 审计系统集成测试")
    print("=" * 80)

    # 1. 加载数据
    print("\n【Step 1】加载数据...")
    config = load_config()
    loader = Loader(config)

    df = loader._load_single_period("daily", years=[2024])
    if df is None:
        print("无法加载数据，测试终止")
        return

    # 只取前6个月
    df = df.with_columns([
        pl.col("date").cast(pl.String).str.slice(0, 7).alias("year_month")
    ])
    months = sorted(df["year_month"].unique())[:6]
    df = df.filter(pl.col("year_month").is_in(months))

    df = df.with_columns([
        (pl.col("close").shift(-20) / pl.col("close") - 1.0)
        .over("symbol_index")
        .alias("future_return")
    ])

    print(f"数据量: {len(df):,}，月份: {len(months)}")

    # 2. 准备数据
    print("\n【Step 2】准备因子数据...")
    raw_factors = get_raw_factors()

    pdf = df.select(["date", "symbol_index"] + raw_factors + ["future_return"]).to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf = pdf.set_index(["date", "symbol_index"]).sort_index()

    factor_df = pdf[raw_factors]
    ret_series = pdf["future_return"]

    common_idx = factor_df.index.intersection(ret_series.index)
    factor_df = factor_df.loc[common_idx]
    ret_series = ret_series.loc[common_idx]

    print(f"有效样本: {len(factor_df):,}，日期数: {factor_df.index.get_level_values(0).nunique()}")

    # 3. 生成Alpha
    print("\n【Step 3】生成候选Alpha...")
    alpha_candidates = generate_simple_alphas(factor_df, num_alphas=50)
    print(f"生成Alpha数: {len(alpha_candidates)}")

    # 4. 审计
    print("\n【Step 4】执行Alpha审计...")
    audited_results = []
    passed_alphas = []
    total_time = 0

    for i, candidate in enumerate(alpha_candidates):
        alpha = candidate["alpha"]
        structure = candidate["structure"]

        # 计算IC序列
        try:
            ic_series = alpha.groupby(level=0).corr(ret_series)
        except:
            continue

        # 审计
        start = pd.Timestamp.now()
        audit_result = audit_alpha(
            alpha=alpha,
            ret=ret_series,
            ic_series=ic_series,
            structure_info=structure
        )
        elapsed = (pd.Timestamp.now() - start).total_seconds()
        total_time += elapsed

        result = {
            "name": candidate["name"],
            "alpha": alpha,
            "audit": audit_result,
            "ic": audit_result["perm"]["real_ic"]
        }
        audited_results.append(result)

        if audit_result["pass"]:
            passed_alphas.append(result)

        # 打印前5个的审计详情
        if i < 5:
            print(f"\n--- {candidate['name']} ---")
            print_audit_summary(audit_result, indent=1)

    # 5. 审计结果统计
    print("\n" + "=" * 80)
    print("【审计统计报告】")
    print("=" * 80)

    total = len(audited_results)
    passed = len(passed_alphas)
    pass_rate = passed / total if total > 0 else 0

    print(f"\n总Alpha数: {total}")
    print(f"通过审计: {passed} ({pass_rate:.1%})")
    print(f"被否决: {total - passed} ({1-pass_rate:.1%})")
    print(f"审计总耗时: {total_time:.1f}s")

    if passed_alphas:
        # 对通过的Alpha按IC排序
        passed_alphas.sort(key=lambda x: x["ic"], reverse=True)

        print(f"\n【通过审计的Alpha】(Top {min(10, passed)})")
        for i, pa in enumerate(passed_alphas[:10]):
            ar = pa["audit"]
            print(f"\n{i+1:2d}. {pa['name']}")
            print_audit_summary(ar, indent=2)

        # 分析审计前后的对比
        all_ics = [r["ic"] for r in audited_results]
        passed_ics = [r["ic"] for r in passed_alphas]

        print("\n【审计前后对比】")
        print(f"未审计前平均IC: {np.mean(all_ics):+.4f}")
        print(f"审计后平均IC: {np.mean(passed_ics):+.4f}")

        # 分析被拒绝的原因
        if total > passed:
            print("\n【被拒绝的Alpha分析】")
            rejected = [r for r in audited_results if not r["audit"]["pass"]]

            reasons = {
                "leak": sum(1 for r in rejected if r["audit"]["leak"]["leakage_flag"]),
                "perm": sum(1 for r in rejected if not r["audit"]["perm"]["pass"]),
                "stability": sum(1 for r in rejected if not r["audit"]["stability"]["pass"]),
                "cv": sum(1 for r in rejected if r["audit"]["cv"]["cv_mean"] <= 0),
                "score": sum(1 for r in rejected if r["audit"]["final_score"] < 5)
            }

            print(f"  数据泄露: {reasons['leak']}")
            print(f"  Permutation Test失败: {reasons['perm']}")
            print(f"  稳定性测试失败: {reasons['stability']}")
            print(f"  CV IC<=0: {reasons['cv']}")
            print(f"  综合评分不足: {reasons['score']}")

    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    run_audit_test()
