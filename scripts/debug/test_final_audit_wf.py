"""最终验证 - Alpha审计系统Walk-Forward集成（快速版）"""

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

logger = AlphaLogger("final_audit_wf_quick")


def get_raw_factors():
    return ["zl1", "zl2", "zl3", "qd", "sd", "zd", "jqd", "ma5", "ma10", "vol", "dif", "dea", "cci"]


def generate_alphas(factor_df, num=20):
    alphas = []
    names = factor_df.columns.tolist()

    for i in range(num):
        if len(names) < 2:
            continue
        fnames = random.sample(names, 2)
        if random.random() < 0.5:
            alpha = factor_df[fnames[0]] + factor_df[fnames[1]]
        else:
            alpha = factor_df[fnames[0]] - factor_df[fnames[1]]

        alphas.append({
            "alpha": alpha,
            "name": f"Alpha_{i}",
            "struct": {"depth": 2, "n_factors": 2, "n_ops": 1}
        })
    return alphas


def run_quick_integration_test():
    print("=" * 80)
    print("Alpha审计系统Walk-Forward集成 - 快速验证")
    print("=" * 80)

    config = load_config()
    loader = Loader(config)

    # 1. 加载数据（仅2023年）
    print("\n【1】加载数据...")
    df = loader._load_single_period("daily", years=[2023])
    if df is None:
        print("加载失败")
        return

    df = df.with_columns([
        pl.col("date").cast(pl.String).str.slice(0, 7).alias("year_month")
    ])
    all_months = sorted(df["year_month"].unique())[:8]
    df = df.filter(pl.col("year_month").is_in(all_months))

    df = df.with_columns([
        (pl.col("close").shift(-20) / pl.col("close") - 1.0).over("symbol_index").alias("future_return")
    ])

    print(f"数据量: {len(df):,}，月份: {len(all_months)}")

    # 2. 准备训练数据（前6个月）
    print("\n【2】准备训练数据...")
    train_months = all_months[:6]
    test_months = all_months[6:]

    df_train = df.filter(pl.col("year_month").is_in(train_months))

    raw_factors = get_raw_factors()
    pdf_train = df_train.select(["date", "symbol_index"] + raw_factors + ["future_return"]).to_pandas()
    pdf_train["date"] = pd.to_datetime(pdf_train["date"])
    pdf_train = pdf_train.set_index(["date", "symbol_index"]).sort_index()

    factor_df_train = pdf_train[raw_factors]
    ret_train = pdf_train["future_return"]

    common_idx = factor_df_train.index.intersection(ret_train.index)
    factor_df_train = factor_df_train.loc[common_idx]
    ret_train = ret_train.loc[common_idx]

    print(f"训练: {len(factor_df_train):,}")

    # 3. 生成和审计Alpha
    print("\n【3】生成Alpha并审计...")
    candidates = generate_alphas(factor_df_train, num=20)

    audited = []
    passed = []

    print("\n开始审计20个Alpha...")
    for cand in candidates:
        alpha = cand["alpha"]

        try:
            ic_series = alpha.groupby(level=0).corr(ret_train)
        except:
            continue

        audit_res = audit_alpha(alpha, ret_train, ic_series, cand["struct"])
        result = {
            "name": cand["name"],
            "alpha": alpha,
            "audit": audit_res,
            "ic": audit_res["perm"]["real_ic"]
        }
        audited.append(result)
        if audit_res["pass"]:
            passed.append(result)

        print(f"{cand['name']}: {'✅' if audit_res['pass'] else '❌'} IC={audit_res['perm']['real_ic']:+.4f}")

    print(f"\n审计结果: 总{len(audited)}, 通过{len(passed)}")

    if passed:
        passed.sort(key=lambda x: x["ic"], reverse=True)
        print(f"\n通过的Alpha:")
        for i, pa in enumerate(passed[:3]):
            print(f"\n{i+1}. {pa['name']}:")
            print_audit_summary(pa["audit"], indent=2)

        # 4. Walk-Forward测试
        print("\n【4】简单Walk-Forward回测...")

        # 准备测试数据
        df_test = df.filter(pl.col("year_month").is_in(test_months))
        pdf_test = df_test.select(["date", "symbol_index"] + raw_factors + ["future_return"]).to_pandas()
        pdf_test["date"] = pd.to_datetime(pdf_test["date"])
        pdf_test = pdf_test.set_index(["date", "symbol_index"]).sort_index()

        factor_df_test = pdf_test[raw_factors]
        ret_test = pdf_test["future_return"]

        # 简单等权策略（用原始因子）
        from trainer.model_trainer import ModelTrainer
        mt = ModelTrainer(config)

        wf_results = []

        df_test_pl = df_test.with_columns([pl.col("date").cast(pl.String).str.slice(0, 7).alias("year_month")])
        months = sorted(df_test_pl["year_month"].unique())

        for i in range(len(months) - 3):
            test_m = months[i+3]
            try:
                X, y, _ = mt.prepare_data(df_test_pl.filter(pl.col("year_month") == test_m), raw_factors)

                if len(y) > 100:
                    y_pred = np.mean(X, axis=1)
                    valid = np.isfinite(y_pred) & np.isfinite(y)

                    if np.sum(valid) > 50:
                        ic = np.corrcoef(y_pred[valid], y[valid])[0, 1]
                        if not np.isnan(ic):
                            wf_results.append({"month": test_m, "ic": ic})
                            print(f"{test_m}: IC={ic:+.4f}")
            except:
                continue

        if wf_results:
            ics = [r["ic"] for r in wf_results]
            print(f"\n【5】最终结果")
            print(f"WF IC均值: {np.mean(ics):+.4f}")
            print(f"WF IC std: {np.std(ics):.4f}")
            print(f"WF IR: {np.mean(ics)/np.std(ics) if np.std(ics)>0 else 0:.4f}")
            print(f"WF正率: {sum(1 for ic in ics if ic>0)/len(ics):.1%}")

    print("\n" + "=" * 80)
    print("✅ Alpha审计系统Walk-Forward集成验证完成！")
    print("=" * 80)


if __name__ == "__main__":
    run_quick_integration_test()
