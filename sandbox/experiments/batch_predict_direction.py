"""batch_predict_direction — 用 v2 丰富特征(426列) LGB 模型预计算每日方向预测

按日生成 storage/predictions/direction_pred/{YYYYMMDD}.parquet
  列: [date, symbol, up, flat, down, dir, dir_p]

逻辑 (与 export_direction_training 同源):
  按月分块 → 全市场 symbols → load_cs_min60_close(含warmup) → add_pattern_features
  → 对块内每个交易日过滤当日行 → predict_direction_batch → 写当日 parquet
  覆盖全市场 (非仅上榜池), 保证 Web 历史回放/买入候选/个股分析均可查询.

用法:
  cd /home/falltree/zt-lab && python3 sandbox/experiments/batch_predict_direction.py [start_yyyy-mm-dd] [end_yyyy-mm-dd]
"""
import sys
sys.path.insert(0, "/home/falltree/zt-lab")

import gc
from collections import defaultdict
from datetime import date

import polars as pl

from core.path_guard import PathGuard
from sandbox.experiments import pattern_advisor as pa
from sandbox.experiments.direction_model import predict_direction_batch, available

PRED_ROOT = PathGuard.get_predictions_path("direction_pred")


def _norm_date(x: str) -> date:
    x = x.replace("-", "")
    return date(int(x[:4]), int(x[4:6]), int(x[6:8]))


def main():
    args = sys.argv[1:]
    s_arg = args[0] if len(args) > 0 else "2026-01-01"
    e_arg = args[1] if len(args) > 1 else "2026-09-30"
    S, E = _norm_date(s_arg), _norm_date(e_arg)

    if not available():
        print("模型不可用 (storage/models/direction_pred 缺失)", flush=True)
        return

    # 交易日扫描 (复用 export_direction_training 逻辑)
    cs_files = pa._list_parquet_files(date(2022, 1, 1), date(2026, 12, 31), pa.CS_DAILY_DIR)
    all_dates = set()
    for f in cs_files:
        try:
            for d in pl.read_parquet(f, columns=["date"])["date"].unique().to_list():
                all_dates.add(d)
        except Exception:
            pass
    all_dates = sorted(d for d in all_dates if S <= d <= E)
    if not all_dates:
        print("无交易日"); return
    month_to_dates = defaultdict(list)
    for d in all_dates:
        month_to_dates[(d.year, d.month)].append(d)

    PathGuard.ensure_dir(PRED_ROOT)
    total_days = 0
    total_rows = 0
    for (yr, mo), chunk_dates in sorted(month_to_dates.items()):
        chunk_start, chunk_end = chunk_dates[0], chunk_dates[-1]
        # 全市场: 不传 symbols 限制, 加载当月全部个股 (含 300 日 warmup)
        df = pa.load_cs_min60_close(chunk_start, chunk_end, pa.WARMUP_DAYS, symbols=None)
        if df.is_empty():
            del df; gc.collect(); continue
        df = pa.add_pattern_features(df)
        df = df.filter((pl.col("date") >= chunk_start) & (pl.col("date") <= chunk_end))
        if df.is_empty():
            del df; gc.collect(); continue

        for d in chunk_dates:
            day_df = df.filter(pl.col("date") == d)
            if day_df.is_empty():
                continue
            rows = day_df.to_dicts()
            preds = predict_direction_batch(rows)
            valid = [(r, p) for r, p in zip(rows, preds) if p is not None]
            if not valid:
                continue
            out = pl.DataFrame([{
                "date": d, "symbol": r["symbol"],
                "up": p["up"], "flat": p["flat"], "down": p["down"],
                "dir": p["dir"], "dir_p": p["dir_p"],
            } for r, p in valid])
            p_out = PRED_ROOT / f"{d.strftime('%Y%m%d')}.parquet"
            PathGuard.write_parquet(out, p_out)
            total_days += 1
            total_rows += out.height
            print(f"[{d}] {out.height:,} 只预测 -> {p_out.name}", flush=True)
        del df; gc.collect()

    print(f"完成 {total_days} 个交易日, 共 {total_rows:,} 行, 输出目录: {PRED_ROOT}", flush=True)


if __name__ == "__main__":
    main()
