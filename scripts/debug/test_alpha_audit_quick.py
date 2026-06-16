"""Alpha审计系统快速测试 - 减小规模"""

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

logger = AlphaLogger("alpha_audit_quick_test")


def get_raw_factors():
    """获取原始因子列表 - 只取前15个"""
    return [
        "zl1", "zl2", "zl3", "zl6", "zl12",
        "qd", "sd", "zd", "jqd", "jsd", "jzd",
        "mb", "ub", "lb", "bb"
    ]


def generate_simple_alphas(factor_df, num_alphas=20):
    """生成简单的Alpha候选（仅add/sub）"""
    alphas = []
    factor_names = factor_df.columns.tolist()

    for i in range(num_alphas):
        if len(factor_names) < 2:
            continue

        names = random.sample(factor_names, 2)
        f1 = factor_df[names[0]]
        f2 = factor_df[names[1]]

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


def run_quick_test():
    """运行快速的Alpha审计系统测试"""
    print("=" * 80)
    print("Alpha 审计系统快速测试")
    print("=" * 80)

    config = load_config()
    loader = Loader(config)

    df = loader._load_single_period("daily", years=[2024])
    if df is None:
        print("无法加载数据，测试终止")
        return

    # 只取前2个月（更小的数据量）
    df = df.with_columns([
        pl.col("date").cast(pl.String).str.slice(0, 7).alias("year_month")
    ])
    months = sorted(df["year_month"].unique())[:2]
    df = df.filter(pl.col("year_month").is_in(months))

    df = df.with_columns([
        (pl.col("close").shift(-20) / pl.col("close") - 1.0)
        .over("symbol_index")
        .alias("future_return")
    ])

    print(f"数据量: {len(df):,}，月份: {len(months)}")

    # 准备数据
    print("\n【准备数据】")
    raw_factors = get_raw_factors()

    pdf = df.select(["date", "symbol_index"] + raw_factors + ["future_return"]).to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf = pdf.set_index(["date", "symbol_index"]).sort_index()

    factor_df = pdf[raw_factors]
    ret_series = pdf["future_return"]

    common_idx = factor_df.index.intersection(ret_series.index)
    factor_df = factor_df.loc[common_idx]
    ret_series = ret_series.loc[common_idx]

    print(f"有效样本: {len(factor_df):,}")

    # 生成Alpha
    print("\n【生成Alpha】")
    alpha_candidates = generate_simple_alphas(factor_df, num_alphas=20)
    print(f"生成Alpha数: {len(alpha_candidates)}")

    # 审计
    print("\n【执行审计】")
    audited_results = []
    passed_alphas = []

    for i, candidate in enumerate(alpha_candidates):
        alpha = candidate["alpha"]
        structure = candidate["structure"]

        # 计算IC序列
        try:
            ic_series = alpha.groupby(level=0).corr(ret_series)
        except:
            continue

        # 审计
        audit_result = audit_alpha(
            alpha=alpha,
            ret=ret_series,
            ic_series=ic_series,
            structure_info=structure
        )

        result = {
            "name": candidate["name"],
            "alpha": alpha,
            "audit": audit_result,
            "ic": audit_result["perm"]["real_ic"]
        }
        audited_results.append(result)

        if audit_result["pass"]:
            passed_alphas.append(result)

        print(f"{candidate['name']}: {'✅' if audit_result['pass'] else '❌'} IC={audit_result['perm']['real_ic']:+.4f}")

    # 统计
    print("\n" + "=" * 80)
    print("【审计统计】")
    print("=" * 80)

    total = len(audited_results)
    passed = len(passed_alphas)
    pass_rate = passed / total if total > 0 else 0

    print(f"\n总Alpha数: {total}")
    print(f"通过审计: {passed} ({pass_rate:.1%})")
    print(f"被否决: {total - passed} ({1-pass_rate:.1%})")

    if passed_alphas:
        passed_alphas.sort(key=lambda x: x["ic"], reverse=True)
        print(f"\n【通过的Alpha】(Top {min(5, passed)})")
        for i, pa in enumerate(passed_alphas[:5]):
            print(f"\n{i+1}. {pa['name']}")
            print_audit_summary(pa["audit"], indent=2)

        all_ics = [r["ic"] for r in audited_results]
        passed_ics = [r["ic"] for r in passed_alphas]
        print(f"\n【效果对比】")
        print(f"未审计前平均IC: {np.mean(all_ics):+.4f}")
        print(f"审计后平均IC: {np.mean(passed_ics):+.4f}")

    print("\n" + "=" * 80)
    print("快速测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    run_quick_test()
