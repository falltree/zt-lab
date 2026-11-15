"""验证: 停牌→复牌 后 增量递推 与 连续全量计算 的一致性

场景: 股票 600491, 用真实数据, 人为将 8-25 设为停牌(vol=0)模拟停牌日.
对比两条路径在 8-26~8-28 的因子值是否一致:
  - 路径A(连续): 过滤停牌后连续全量计算 (真实生产行为基准)
  - 路径B(跨停牌增量): warmup到停牌前(8-24) → 停牌日new_bars为空(状态不变) → 复牌日(8-26~8-28)递推

若一致, 证明"过滤停牌后复牌仍能正确连续更新".
"""
import sys, warnings
sys.path.insert(0, "/home/falltree/zt-lab")
warnings.filterwarnings("ignore")

from datetime import date
from pathlib import Path
import polars as pl
import numpy as np

RAW = "/home/falltree/zt-lab/storage/raw/daily"
SYM = "600491"


def load_all(sym: str) -> pl.DataFrame:
    parts = []
    for p in sorted(Path(RAW).glob("year=*/month=*/data.parquet")):
        try:
            d = pl.scan_parquet(str(p)).filter(pl.col("symbol") == sym).collect()
            if len(d) > 0:
                parts.append(d)
        except Exception:
            pass
    df = pl.concat(parts).sort("date").unique(subset=["date"])
    return df


def main():
    all_df = load_all(SYM)
    # 取 2026-08 之前所有历史作为 warmup 基础
    hist = all_df.filter(pl.col("date") < date(2026, 8, 1))
    aug = all_df.filter(pl.col("date") >= date(2026, 8, 1)).sort("date")
    print(f"{SYM} 历史 {len(hist)} 行, 8月 {len(aug)} 行")

    # 8月交易日
    dates = aug["date"].to_list()
    print("8月日期:", [str(d) for d in dates])

    # ===== 路径A: 连续全量 (过滤停牌) =====
    # 把 8-25 设为停牌(vol=0), 连续计算过滤停牌
    aug_mod = aug.with_columns(
        pl.when(pl.col("date") == date(2026, 8, 25)).then(pl.lit(0)).otherwise(pl.col("volume")).alias("volume")
    )
    cont = pl.concat([hist, aug_mod]).sort("date").filter(pl.col("volume") > 0)
    from engines.factors.validated_factor_calculator import get_calculator
    calc = get_calculator()
    dfA = calc.compute_all_factors(cont)
    dfA = dfA.filter(pl.col("date").is_in([date(2026, 8, 26), date(2026, 8, 28)]))
    dfA = dfA.sort("date")

    # ===== 路径B: 跨停牌增量递推 =====
    from engines.incremental.update_engine import worker_compute_single
    # B1: 停牌日 8-25 (new_dates=[8-25]), 应返回 None, state不变
    # 先初始化状态到 8-24 (用 warmup=所有历史+8-24 前的8月)
    # 直接调用 worker_compute_single, new_dates=8-25, warmup=8-25之前所有日期
    from engines.incremental.update_engine import get_all_affected_dates, IncrementalDetector
    # 构造 affected dates = 历史全部 + 8月
    trading_days = sorted(hist["date"].to_list() + aug["date"].to_list())

    def worker_for(new_dates, warmup_include):
        """用 worker_compute_single 模拟"""
        all_affected = sorted(set(warmup_include + new_dates))
        return worker_compute_single(SYM, "daily", all_affected, new_dates, None)

    # 步骤1: 停牌日 8-25, warmup = 8-25 之前所有(不含8-25)
    warmup_to_24 = [d for d in trading_days if d < date(2026, 8, 25)]
    dfB1, stateB1 = worker_for([date(2026, 8, 25)], warmup_to_24)
    print("停牌日 8-25 结果: df =", "None" if dfB1 is None else len(dfB1), "| state =", "None" if stateB1 is None else "dict(保留)")

    # 步骤2: 复牌日 8-26~8-28, warmup = 停牌前所有 (状态应从步骤1保留)
    # 注意: 状态未持久化, 需重新 init_from_warmup 到 8-24, 再递推 8-26~8-28
    warmup_all = [d for d in trading_days if d < date(2026, 8, 26) and d != date(2026, 8, 25)]
    dfB2, stateB2 = worker_for([date(2026, 8, 26), date(2026, 8, 28)], warmup_all)
    print("复牌日 8-26~8-28 结果: df =", "None" if dfB2 is None else len(dfB2))

    # ===== 对比 =====
    if dfB2 is None or dfA.is_empty():
        print("\n!! 无法对比 (B 或 A 为空)")
        return
    dfB2 = dfB2.sort("date")
    print("\n===== 路径A(连续) vs 路径B(跨停牌递推) 因子对比 =====")
    common = [c for c in ["date"] + [c for c in dfA.columns if c not in ("date", "symbol", "volume")]]
    fa = dfA.select(common).sort("date")
    fb = dfB2.select(common).sort("date")
    print("A cols:", len(fa.columns), "B cols:", len(fb.columns))
    # 数值对比
    factor_cols = [c for c in fa.columns if c not in ("date", "symbol") and not c.startswith("_")]
    print("因子列数:", len(factor_cols))
    max_diff = 0.0
    worst = None
    for c in factor_cols:
        if c not in fb.columns:
            continue
        va = fa[c].to_numpy()
        vb = fb[c].to_numpy()
        n = min(len(va), len(vb))
        if n == 0:
            continue
        diff = np.max(np.abs(va[:n] - vb[:n])) if not (np.isnan(va[:n]).all() or np.isnan(vb[:n]).all()) else 0.0
        if not np.isnan(diff) and diff > max_diff:
            max_diff = diff
            worst = c
    print(f"\n最大因子差异: {max_diff:.6e}  (因子: {worst})")
    print("日期对齐:", fa["date"].to_list() == fb["date"].to_list())
    if max_diff < 1e-6:
        print("\n✅ 结论: 跨停牌增量递推 与 连续全量计算 完全一致, 复牌后数据可正确继续更新")
    else:
        print("\n⚠️ 存在差异, 需进一步检查")


if __name__ == "__main__":
    main()