"""物种反馈评估模块 — 评估各物种的 T+3/T+5/T+10 真实收益表现

核心功能:
  1. 读取各物种的 top20.parquet 预测记录
  2. 加载真实收盘价, 计算 T+3/T+5/T+10 收益
  3. 按评估窗口 (5日/10日/20日) 聚合统计
  4. 输出评估报告, 找出表现最差的物种

评估指标:
  - 胜率 (win_rate): T+N 收益 > 0 的比例
  - 平均收益 (mean_ret): T+N 平均收益
  - big_dn 率 (big_dn_rate): T+N 收益 <= -5% 的比例
  - big_up 率 (big_up_rate): T+N 收益 >= 8% 的比例
  - 样本数 (n): 评估窗口内的预测样本数
  - 覆盖天数 (days): 评估窗口内有预测的天数

用法:
  from sandbox.experiments.species_feedback import SpeciesFeedbackEvaluator
  evaluator = SpeciesFeedbackEvaluator()
  report = evaluator.evaluate_all_species(windows=[5, 10, 20], horizons=[3, 5, 10])
  evaluator.save_report(report, "species_feedback_report.txt")
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import warnings
warnings.filterwarnings("ignore")

import gc
from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

PROJECT_ROOT = Path("/home/falltree/zt-lab")
EXPERIMENT_DIR = PROJECT_ROOT / "sandbox" / "experiments"
RAW_DAILY_DIR = PROJECT_ROOT / "storage" / "raw" / "daily"
REPORT_DIR = EXPERIMENT_DIR / "july_reversal_v4"

# 所有物种配置
SPECIES_CONFIG = {
    "vtype": {
        "file": "vtype_top20.parquet",
        "name": "V型反转物种 V3",
    },
    "reversal": {
        "file": "reversal_top20.parquet",
        "name": "逆势物种 V6d",
    },
    "cross_mp": {
        "file": "cross_mp_top20.parquet",
        "name": "跨周期物种 V2",
    },
    "range_v11": {
        "file": "range_v11_top20.parquet",
        "name": "震荡物种 v1.1",
    },
    "smart_gated": {
        "file": "smart_gated_top20.parquet",
        "name": "智能门控物种 V6",
    },
    "vanguard": {
        "file": "vanguard_top20.parquet",
        "name": "先锋物种",
    },
    "v2": {
        "file": "acos21_mp_top20.parquet",
        "name": "ACOS 2.1 多周期增强",
    },
    "v4": {
        "file": "hunter_v4_top20.parquet",
        "name": "Hunter V4 事件硬过滤",
    },
    "v8": {
        "file": "hunter_v8_top20.parquet",
        "name": "Hunter V8 突破前夜",
    },
    "v21": {
        "file": "acos21_mp_top20.parquet",
        "name": "ACOS 2.1 多物种动态分配",
    },
}


def _list_parquet_files(start: date, end: date, base_dir: Path) -> list:
    """列出 [start, end] 月份范围内的 parquet 文件"""
    files = []
    cur_y, cur_m = start.year, start.month
    end_y, end_m = end.year, end.month
    while (cur_y, cur_m) <= (end_y, end_m):
        f = base_dir / f"year={cur_y}" / f"month={cur_m:02d}" / "data.parquet"
        if f.exists():
            files.append(str(f))
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1
    return files


class SpeciesFeedbackEvaluator:
    """物种反馈评估器"""

    def __init__(self):
        self.raw_close_cache = None  # {symbol: {date: close}}

    def _load_raw_close(self, start_date: date, end_date: date) -> pl.DataFrame:
        """加载日线 raw close"""
        # 额外加载 15 天用于 T+10 收益计算
        extended_end = end_date + timedelta(days=20)
        files = _list_parquet_files(start_date, extended_end, RAW_DAILY_DIR)
        if not files:
            return pl.DataFrame()
        df = pl.read_parquet(files, columns=["symbol", "date", "close"])
        df = df.filter(
            (pl.col("date") >= start_date) & (pl.col("date") <= extended_end)
        )
        return df

    def _load_species_top20(self, species_key: str) -> Optional[pl.DataFrame]:
        """加载物种 top20 parquet"""
        cfg = SPECIES_CONFIG.get(species_key)
        if not cfg:
            return None
        path = EXPERIMENT_DIR / cfg["file"]
        if not path.exists():
            return None
        df = pl.read_parquet(str(path))
        if df["date"].dtype == pl.String:
            df = df.with_columns(pl.col("date").str.strptime(pl.Date, '%Y-%m-%d').alias("date"))
        return df

    def _compute_horizon_returns(
        self,
        predictions: pl.DataFrame,
        close_df: pl.DataFrame,
        horizons: List[int] = [3, 5, 10],
    ) -> pl.DataFrame:
        """计算每条预测的 T+N 收益

        Args:
            predictions: [date, symbol, score, ...]
            close_df: [symbol, date, close]
            horizons: [3, 5, 10]

        Returns:
            predictions with ret_3d, ret_5d, ret_10d columns
        """
        if predictions.is_empty() or close_df.is_empty():
            return predictions

        # 删除 predictions 中可能已存在的 ret_Nd 列 (避免 join 时列名冲突)
        cols_to_drop = [f"ret_{h}d" for h in horizons if f"ret_{h}d" in predictions.columns]
        if cols_to_drop:
            predictions = predictions.drop(cols_to_drop)

        # 按 symbol 分组, 按 date 排序
        close_df = close_df.sort(["symbol", "date"])

        # 为每个 horizon 计算未来收益
        result = predictions
        for h in horizons:
            col_name = f"ret_{h}d"
            # close.shift(-h) 在 polars 中是向前看 h 行
            close_df = close_df.with_columns(
                pl.col("close").shift(-h).over("symbol").alias(f"_fwd_close_{h}")
            )
            close_df = close_df.with_columns(
                ((pl.col(f"_fwd_close_{h}") / pl.col("close")) - 1.0)
                .cast(pl.Float32).alias(col_name)
            )

        # Join predictions with close data to get returns
        close_subset = close_df.select(["symbol", "date"] + [f"ret_{h}d" for h in horizons])
        result = result.join(close_subset, on=["symbol", "date"], how="left")

        return result

    def _compute_stats(self, df: pl.DataFrame, horizon: int) -> Dict:
        """计算单个物种单个周期的统计指标"""
        col = f"ret_{horizon}d"
        valid = df.filter(pl.col(col).is_not_null())
        if len(valid) == 0:
            return {
                "n": 0, "days": 0, "mean_ret": None, "win_rate": None,
                "big_up_rate": None, "big_dn_rate": None,
            }

        n = len(valid)
        days = valid["date"].n_unique()
        rets = valid[col]
        mean_ret = float(rets.mean())
        win_rate = float((rets > 0).mean())
        big_up_rate = float((rets >= 0.08).mean())
        big_dn_rate = float((rets <= -0.05).mean())

        return {
            "n": n,
            "days": days,
            "mean_ret": mean_ret,
            "win_rate": win_rate,
            "big_up_rate": big_up_rate,
            "big_dn_rate": big_dn_rate,
        }

    def evaluate_species(
        self,
        species_key: str,
        windows: List[int] = [5, 10, 20],
        horizons: List[int] = [3, 5, 10],
        reference_date: Optional[date] = None,
    ) -> Dict:
        """评估单个物种

        Args:
            species_key: 物种key (如 "vtype")
            windows: 评估窗口列表 (最近N个交易日)
            horizons: T+N周期列表
            reference_date: 参考日期 (默认最新日期)

        Returns:
            {
                "species": "vtype",
                "name": "V型反转物种 V3",
                "windows": {
                    5: {"horizons": {3: {...}, 5: {...}, 10: {...}}, "overall": {...}},
                    10: {...},
                    20: {...},
                }
            }
        """
        cfg = SPECIES_CONFIG.get(species_key)
        if not cfg:
            return {"error": f"Unknown species: {species_key}"}

        # 加载预测记录
        predictions = self._load_species_top20(species_key)
        if predictions is None or predictions.is_empty():
            return {"error": f"No predictions for {species_key}"}

        # 确定参考日期
        if reference_date is None:
            reference_date = predictions["date"].max()

        # 加载真实收盘价 (覆盖预测日期 + T+10 缓冲)
        min_pred_date = predictions["date"].min()
        close_df = self._load_raw_close(min_pred_date, reference_date)
        if close_df.is_empty():
            return {"error": f"No close data for {species_key}"}

        # 计算 T+N 收益
        predictions = self._compute_horizon_returns(predictions, close_df, horizons)

        # 按评估窗口统计
        result = {
            "species": species_key,
            "name": cfg["name"],
            "reference_date": reference_date.isoformat(),
            "total_predictions": len(predictions),
            "date_range": f"{predictions['date'].min()} ~ {predictions['date'].max()}",
            "windows": {},
        }

        for window in windows:
            window_start = reference_date - timedelta(days=window * 2)  # 自然日 * 2 确保足够交易日
            window_preds = predictions.filter(pl.col("date") >= window_start)

            window_result = {"horizons": {}}
            for h in horizons:
                stats = self._compute_stats(window_preds, h)
                window_result["horizons"][h] = stats

            # 整体指标 (用 T+5 作为主要指标)
            overall = window_result["horizons"].get(5, {})
            window_result["overall"] = overall
            result["windows"][window] = window_result

        return result

    def evaluate_all_species(
        self,
        windows: List[int] = [5, 10, 20],
        horizons: List[int] = [3, 5, 10],
        reference_date: Optional[date] = None,
    ) -> Dict:
        """评估所有物种"""
        results = {}
        for species_key in SPECIES_CONFIG:
            print(f"  评估 {species_key}...")
            result = self.evaluate_species(species_key, windows, horizons, reference_date)
            results[species_key] = result
        return results

    def find_worst_species(
        self,
        results: Dict,
        window: int = 20,
        horizon: int = 5,
        top_n: int = 2,
    ) -> List[Tuple[str, Dict]]:
        """找出表现最差的N个物种

        排序标准: mean_ret (平均收益) 升序
        """
        species_stats = []
        for key, result in results.items():
            if "error" in result:
                continue
            window_data = result.get("windows", {}).get(window, {})
            horizon_data = window_data.get("horizons", {}).get(horizon, {})
            if horizon_data.get("n", 0) == 0:
                continue
            species_stats.append((key, horizon_data))

        # 按 mean_ret 升序排序 (最差的在前)
        species_stats.sort(key=lambda x: x[1].get("mean_ret", 0))
        return species_stats[:top_n]

    def save_report(self, results: Dict, output_path: str = None):
        """保存评估报告"""
        if output_path is None:
            output_path = REPORT_DIR / "species_feedback_report.txt"

        lines = []
        lines.append("=" * 120)
        lines.append("物种反馈评估报告 — T+3/T+5/T+10 真实收益表现")
        lines.append("=" * 120)
        lines.append("")

        # 找出表现最差的物种
        worst_5d = self.find_worst_species(results, window=5, horizon=5, top_n=3)
        worst_10d = self.find_worst_species(results, window=10, horizon=5, top_n=3)
        worst_20d = self.find_worst_species(results, window=20, horizon=5, top_n=3)

        for window in [5, 10, 20]:
            lines.append("=" * 120)
            lines.append(f"评估窗口: 最近 {window} 个交易日")
            lines.append("=" * 120)
            lines.append("")

            for h in [3, 5, 10]:
                lines.append(f"  --- T+{h} 收益 ---")
                lines.append(f"  {'物种':<12} {'名称':<25} {'n':>6} {'days':>6} {'mean_ret':>10} {'win_rate':>10} {'big_up':>10} {'big_dn':>10}")
                lines.append("  " + "-" * 110)

                # 按 mean_ret 升序排序
                species_list = []
                for key, result in results.items():
                    if "error" in result:
                        continue
                    w_data = result.get("windows", {}).get(window, {})
                    h_data = w_data.get("horizons", {}).get(h, {})
                    if h_data.get("n", 0) == 0:
                        continue
                    species_list.append((key, result["name"], h_data))

                species_list.sort(key=lambda x: x[2].get("mean_ret", 0))

                for key, name, stats in species_list:
                    lines.append(
                        f"  {key:<12} {name:<25} {stats['n']:>6} {stats['days']:>6} "
                        f"{stats['mean_ret']:>+10.4f} {stats['win_rate']:>10.4f} "
                        f"{stats['big_up_rate']:>10.4f} {stats['big_dn_rate']:>10.4f}"
                    )
                lines.append("")

            lines.append("")

        # 关键发现
        lines.append("=" * 120)
        lines.append("关键发现: 表现最差的物种 (按 T+5 平均收益排序)")
        lines.append("=" * 120)
        lines.append("")

        for window, worst in [(5, worst_5d), (10, worst_10d), (20, worst_20d)]:
            lines.append(f"  最近 {window} 日最差物种:")
            for key, stats in worst:
                name = SPECIES_CONFIG.get(key, {}).get("name", key)
                lines.append(
                    f"    {key:<12} ({name}): n={stats['n']}, mean_ret={stats['mean_ret']:+.4f}, "
                    f"win_rate={stats['win_rate']:.4f}, big_dn={stats['big_dn_rate']:.4f}"
                )
            lines.append("")

        report_text = "\n".join(lines)
        Path(output_path).write_text(report_text, encoding="utf-8")
        print(f"\n报告已保存: {output_path}")
        return report_text


def main():
    """命令行入口: 评估所有物种"""
    print("=" * 80)
    print("物种反馈评估 — 评估所有物种的 T+3/T+5/T+10 真实收益表现")
    print("=" * 80)

    evaluator = SpeciesFeedbackEvaluator()
    results = evaluator.evaluate_all_species(
        windows=[5, 10, 20],
        horizons=[3, 5, 10],
    )

    # 保存报告
    evaluator.save_report(results)

    # 找出表现最差的2个物种
    worst = evaluator.find_worst_species(results, window=20, horizon=5, top_n=2)
    print("\n" + "=" * 80)
    print("表现最差的2个物种 (最近20日, T+5):")
    print("=" * 80)
    for key, stats in worst:
        name = SPECIES_CONFIG.get(key, {}).get("name", key)
        print(f"  {key} ({name}):")
        print(f"    n={stats['n']}, mean_ret={stats['mean_ret']:+.4f}, win_rate={stats['win_rate']:.4f}")
        print(f"    big_up={stats['big_up_rate']:.4f}, big_dn={stats['big_dn_rate']:.4f}")

    return results, worst


if __name__ == "__main__":
    main()
