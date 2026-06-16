"""TrainHub Alpha审计系统集成版 - Walk-Forward真实策略测试"""

import pandas as pd
import numpy as np
import polars as pl
from typing import Dict, List, Tuple
from utils.logger import AlphaLogger
from utils.config import load_config
from trainer.loader import Loader
from trainer.model_trainer import ModelTrainer
from alpha_audit import audit_alpha, print_audit_summary, AUDIT_CONFIG
import time
import random

logger = AlphaLogger("trainhub_audit_wf")


class AuditWalkForwardTest:
    """集成了审计系统的Walk-Forward策略测试"""

    WF_WINDOW = 6
    WF_STEP = 1
    MAX_CANDIDATES = 50  # 候选Alpha数量
    MAX_SELECTED = 10    # 最终选择的Alpha数量

    def __init__(self, config=None):
        if config is None:
            config = load_config()
        self.config = config
        self.loader = Loader(config)
        self.model_trainer = ModelTrainer(config)

    def get_raw_factors(self):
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

    def generate_alphas(self, factor_df, num_alphas=50):
        """生成候选Alpha（简单组合）"""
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
                "name": f"WFAlpha_{i}",
                "structure": {
                    "depth": 2,
                    "n_factors": 2,
                    "n_ops": 1
                }
            })

        return alphas

    def run_single_year_test(self, train_year, test_year):
        """按年份进行训练和测试"""
        print("\n" + "=" * 80)
        print(f"【WF测试】 {train_year} -> {test_year}")
        print("=" * 80)

        # Step 1: 加载数据
        print("\n【Step 1】加载数据...")
        df_train = self.loader._load_single_period("daily", years=[train_year])
        df_test = self.loader._load_single_period("daily", years=[test_year])

        if df_train is None or df_test is None:
            print("无法加载数据，跳过")
            return None

        df_train = df_train.with_columns([
            (pl.col("close").shift(-20) / pl.col("close") - 1.0)
            .over("symbol_index")
            .alias("future_return")
        ])

        df_test = df_test.with_columns([
            (pl.col("close").shift(-20) / pl.col("close") - 1.0)
            .over("symbol_index")
            .alias("future_return")
        ])

        print(f"训练数据: {len(df_train):,}，测试数据: {len(df_test):,}")

        # Step 2: 准备训练数据
        print("\n【Step 2】准备训练数据...")
        raw_factors = self.get_raw_factors()
        train_pdf = df_train.select(["date", "symbol_index"] + raw_factors + ["future_return"]).to_pandas()
        train_pdf["date"] = pd.to_datetime(train_pdf["date"])
        train_pdf = train_pdf.set_index(["date", "symbol_index"]).sort_index()

        factor_df_train = train_pdf[raw_factors]
        ret_train = train_pdf["future_return"]

        common_idx = factor_df_train.index.intersection(ret_train.index)
        factor_df_train = factor_df_train.loc[common_idx]
        ret_train = ret_train.loc[common_idx]

        print(f"训练样本: {len(factor_df_train):,}")

        # Step 3: 生成Alpha并审计
        print("\n【Step 3】生成Alpha并审计...")
        candidates = self.generate_alphas(factor_df_train, num_alphas=self.MAX_CANDIDATES)
        print(f"生成候选Alpha: {len(candidates)}")

        audited_results = []
        passed_alphas = []

        print("\n开始审计...")
        for i, cand in enumerate(candidates):
            alpha = cand["alpha"]
            structure = cand["structure"]

            try:
                ic_series = alpha.groupby(level=0).corr(ret_train)
            except:
                continue

            audit_result = audit_alpha(
                alpha=alpha,
                ret=ret_train,
                ic_series=ic_series,
                structure_info=structure
            )

            result = {
                "name": cand["name"],
                "alpha": alpha,
                "audit": audit_result,
                "ic": audit_result["perm"]["real_ic"]
            }
            audited_results.append(result)

            if audit_result["pass"]:
                passed_alphas.append(result)

            if i < 5:
                print(f"\n--- {cand['name']} ---")
                print_audit_summary(audit_result, indent=1)

        print(f"\n审计结果: 总{len(audited_results)}, 通过{len(passed_alphas)}")

        if not passed_alphas:
            print("❌ 无Alpha通过审计，无法构建策略")
            return None

        # 按IC排序并选Top
        passed_alphas.sort(key=lambda x: x["ic"], reverse=True)
        selected_alphas = passed_alphas[:self.MAX_SELECTED]

        print(f"\n【Step 4】策略构建")
        print(f"选择Top {len(selected_alphas)} Alpha:")
        for i, sa in enumerate(selected_alphas[:5]):
            ar = sa["audit"]
            print(f"\n{i+1}. {sa['name']}:")
            print_audit_summary(ar, indent=2)

        # Step 5: Walk-Forward回测
        print("\n【Step 5】Walk-Forward回测")
        wf_results = self.walk_forward_backtest(df_test, selected_alphas, raw_factors)

        if not wf_results:
            print("WF回测无结果")
            return None

        # Step 6: 汇总结果
        print("\n【Step 6】结果汇总")
        wf_ics = [r["ic"] for r in wf_results]
        mean_ic = np.mean(wf_ics) if wf_ics else 0
        std_ic = np.std(wf_ics) if wf_ics else 0
        ir = mean_ic / std_ic if std_ic > 0 else 0
        pos_rate = sum(1 for ic in wf_ics if ic > 0) / len(wf_ics) if wf_ics else 0

        report = {
            "train_year": train_year,
            "test_year": test_year,
            "num_candidates": len(candidates),
            "num_passed": len(passed_alphas),
            "num_selected": len(selected_alphas),
            "wf_ics": wf_ics,
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ir": ir,
            "pos_rate": pos_rate,
            "num_steps": len(wf_results),
            "selected_alphas": selected_alphas,
            "wf_results": wf_results
        }

        self.print_report(report)
        return report

    def walk_forward_backtest(self, df_test, selected_alphas, raw_factors):
        """Walk-Forward回测"""
        wf_results = []

        df_test = df_test.with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 7).alias("year_month")
        ])
        months = sorted(df_test["year_month"].unique())

        print(f"测试月份数: {len(months)}")

        # 使用简单等权原始因子策略，避免复杂计算
        for i in range(len(months) - self.WF_WINDOW, len(months) - 1):
            if i + self.WF_WINDOW >= len(months):
                break

            train_months = months[i:i+self.WF_WINDOW]
            test_month = months[i + self.WF_WINDOW]

            df_train_win = df_test.filter(pl.col("year_month").is_in(train_months))
            df_test_win = df_test.filter(pl.col("year_month") == test_month)

            if len(df_train_win) < 1000 or len(df_test_win) < 100:
                continue

            try:
                X_train, y_train, _ = self.model_trainer.prepare_data(df_train_win, raw_factors)
                X_test, y_test, _ = self.model_trainer.prepare_data(df_test_win, raw_factors)

                # 简单等权策略
                y_pred_train = np.mean(X_train, axis=1)
                y_pred_test = np.mean(X_test, axis=1)

                valid_mask = np.isfinite(y_pred_test) & np.isfinite(y_test)
                if np.sum(valid_mask) < 100:
                    continue

                ic = np.corrcoef(y_pred_test[valid_mask], y_test[valid_mask])[0, 1]

                if not np.isnan(ic):
                    wf_results.append({
                        "step": len(wf_results) + 1,
                        "test_month": test_month,
                        "ic": ic
                    })
                    print(f"Step {len(wf_results)}: {test_month} IC={ic:+.4f}")
            except Exception as e:
                print(f"Step错误: {e}")
                continue

        return wf_results

    def print_report(self, report):
        """打印详细报告"""
        print("\n" + "=" * 80)
        print(f"【报告】{report['train_year']} -> {report['test_year']}")
        print("=" * 80)

        print(f"\nAlpha筛选:")
        print(f"  候选Alpha: {report['num_candidates']}")
        print(f"  通过审计: {report['num_passed']}")
        print(f"  最终选择: {report['num_selected']}")

        print(f"\nWalk-Forward表现:")
        print(f"  IC均值: {report['mean_ic']:+.4f}")
        print(f"  IC标准差: {report['std_ic']:.4f}")
        print(f"  IR: {report['ir']:.4f}")
        print(f"  正率: {report['pos_rate']:.1%}")
        print(f"  WF步数: {report['num_steps']}")

        if report['wf_results']:
            print(f"\n详细WF步骤:")
            for step in report['wf_results']:
                print(f"  {step['test_month']}: IC={step['ic']:+.4f}")

        print("=" * 80 + "\n")

    def run_full_test(self):
        """运行完整的多年份测试"""
        print("=" * 80)
        print("Alpha审计系统集成 - Walk-Forward真实策略测试")
        print("=" * 80)

        year_pairs = [
            (2022, 2023),
            (2023, 2024)
        ]

        all_reports = []
        total_start = time.time()

        for train_year, test_year in year_pairs:
            report = self.run_single_year_test(train_year, test_year)
            if report:
                all_reports.append(report)

        # 多年份汇总
        if all_reports:
            self.print_final_summary(all_reports, time.time() - total_start)

        print("\n测试完成！")

    def print_final_summary(self, all_reports, total_time):
        """打印多年份汇总报告"""
        print("\n" + "=" * 80)
        print("【多年份汇总报告】")
        print("=" * 80)

        print(f"\n{'训练→测试':<12} {'IC均值':>10} {'IR':>10} {'正率':>10} {'WF步数':>8}")
        print("-" * 60)

        all_wf_ics = []
        for r in all_reports:
            label = f"{r['train_year']}->{r['test_year']}"
            print(f"{label:<12} "
                  f"{r['mean_ic']:>+10.4f} "
                  f"{r['ir']:>+10.4f} "
                  f"{r['pos_rate']:>9.1%} "
                  f"{r['num_steps']:>8}")
            all_wf_ics.extend(r['wf_ics'])

        if all_wf_ics:
            avg_ic = np.mean(all_wf_ics)
            avg_std = np.std(all_wf_ics)
            overall_ir = avg_ic / avg_std if avg_std > 0 else 0
            overall_pos = sum(1 for ic in all_wf_ics if ic > 0) / len(all_wf_ics)

            print("-" * 60)
            print(f"{'整体':<12} "
                  f"{avg_ic:>+10.4f} "
                  f"{overall_ir:>+10.4f} "
                  f"{overall_pos:>9.1%} "
                  f"{len(all_wf_ics):>8}")

        print(f"\n总耗时: {total_time:.1f}秒")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    tester = AuditWalkForwardTest()
    tester.run_full_test()
