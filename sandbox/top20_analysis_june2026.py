"""
2026年6月 Top20 预测盈亏分析
- 每个股票 T+3/T+5/T+10 收益率
- 首次上榜股票单独统计
"""
import polars as pl
from core.path_guard import PathGuard
from datetime import date
import os


def load_predictions() -> pl.DataFrame:
    """加载6月所有top20预测"""
    pred_dirs = [
        '20260601', '20260602', '20260603', '20260604', '20260605',
        '20260608', '20260609', '20260610', '20260611', '20260612',
    ]
    all_preds = []
    for d in pred_dirs:
        pred_path = PathGuard.get_predictions_path(d, 'top20.parquet')
        if PathGuard.exists(pred_path):
            df = PathGuard.read_parquet(pred_path).with_columns(
                pl.lit(d).alias('pred_date')
            )
            all_preds.append(df)
    return pl.concat(all_preds)


def load_raw_daily() -> pl.DataFrame:
    """加载raw日线数据（5月+6月，用于获取T+N收盘价）"""
    raw_files = [
        '/home/falltree/zt-lab/storage/raw/daily/year=2026/month=05/data.parquet',
        '/home/falltree/zt-lab/storage/raw/daily/year=2026/month=06/data.parquet',
    ]
    dfs = []
    for f in raw_files:
        if os.path.exists(f):
            dfs.append(PathGuard.read_parquet(f))
    return pl.concat(dfs).select(['date', 'symbol', 'close'])


def get_trading_dates(raw: pl.DataFrame) -> list[date]:
    """获取交易日列表"""
    return sorted(raw['date'].unique().to_list())


def compute_returns(pred_df: pl.DataFrame, raw: pl.DataFrame, trading_dates: list[date]):
    """计算每条预测的T+3/T+5/T+10收益率"""

    # 构建日期→索引映射
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    # 只保留有足够后续交易日的预测（T+3至少需要3个交易日）
    # 6月9日是最后一个有T+3的日期
    last_valid_date = date(2026, 6, 9)

    # 为每条预测计算收益率
    results = []
    for row in pred_df.iter_rows(named=True):
        pred_date_str = row['pred_date']  # '20260601'
        pred_date = date(
            int(pred_date_str[:4]),
            int(pred_date_str[4:6]),
            int(pred_date_str[6:8]),
        )

        if pred_date > last_valid_date:
            continue

        symbol = row['symbol']
        pred_idx = date_to_idx.get(pred_date)
        if pred_idx is None:
            continue

        # 获取预测日收盘价（买入价）
        pred_close_rows = raw.filter(
            (pl.col('symbol') == symbol) & (pl.col('date') == pred_date)
        )
        if pred_close_rows.is_empty():
            continue
        pred_close = pred_close_rows['close'][0]

        # 计算T+3/T+5/T+10收益率
        ret = {
            'pred_date': pred_date_str,
            'symbol': symbol,
            'name': row['name'],
            'rank': row['rank'],
            'score': row['score'],
            'is_new': row.get('is_new', False),
            'total_days': row.get('total_days', 1),
            'pred_close': pred_close,
        }

        for n, label in [(3, 'T3'), (5, 'T5'), (10, 'T10')]:
            target_idx = pred_idx + n
            if target_idx < len(trading_dates):
                target_date = trading_dates[target_idx]
                target_rows = raw.filter(
                    (pl.col('symbol') == symbol) & (pl.col('date') == target_date)
                )
                if not target_rows.is_empty():
                    target_close = target_rows['close'][0]
                    ret[f'ret_{label}'] = round((target_close / pred_close - 1) * 100, 2)
                    ret[f'date_{label}'] = target_date.strftime('%Y%m%d')
                else:
                    ret[f'ret_{label}'] = None
                    ret[f'date_{label}'] = None
            else:
                ret[f'ret_{label}'] = None
                ret[f'date_{label}'] = None

        results.append(ret)

    return pl.DataFrame(results)


def identify_first_appearances(pred_df: pl.DataFrame) -> set:
    """识别6月首次上榜的股票（在6月之前从未出现过的）"""
    # 按 pred_date 排序，找每个股票第一次出现的日期
    first_dates = (
        pred_df.sort('pred_date')
        .group_by('symbol')
        .agg(pl.col('pred_date').min().alias('first_date'))
    )
    # 所有股票都是6月首次出现（因为replay刚做完），所以用 is_new 字段
    # 或者用更精确的逻辑：在6月1日首次出现的
    first_day = '20260601'
    first_appear = set(
        pred_df.filter(
            (pl.col('is_new') == True) & (pl.col('pred_date') == first_day)
        )['symbol'].to_list()
    )

    # 更好的方式：每只股票在6月内第一次上榜
    first_dates_map = {}
    for row in pred_df.sort('pred_date').iter_rows(named=True):
        s = row['symbol']
        if s not in first_dates_map:
            first_dates_map[s] = row['pred_date']

    return first_dates_map


def generate_report(results_df: pl.DataFrame, first_dates_map: dict):
    """生成报告"""

    print("=" * 100)
    print("2026年6月 Top20 预测盈亏分析报告")
    print("=" * 100)

    # === 1. 总表 ===
    print("\n## 一、全量预测盈亏总表")
    print("-" * 100)

    # 按预测日期分组统计
    daily_stats = []
    for pred_date in sorted(results_df['pred_date'].unique().to_list()):
        day_df = results_df.filter(pl.col('pred_date') == pred_date)
        row = {
            'pred_date': pred_date,
            'count': day_df.height,
        }
        for label in ['T3', 'T5', 'T10']:
            col = f'ret_{label}'
            valid = day_df.filter(pl.col(col).is_not_null())
            if not valid.is_empty():
                rets = valid[col]
                row[f'{label}_mean'] = round(rets.mean(), 2)
                row[f'{label}_median'] = round(rets.median(), 2)
                row[f'{label}_win_rate'] = round((rets > 0).sum() / len(rets) * 100, 1)
                row[f'{label}_max'] = round(rets.max(), 2)
                row[f'{label}_min'] = round(rets.min(), 2)
                row[f'{label}_valid'] = len(rets)
            else:
                row[f'{label}_mean'] = None
                row[f'{label}_median'] = None
                row[f'{label}_win_rate'] = None
                row[f'{label}_max'] = None
                row[f'{label}_min'] = None
                row[f'{label}_valid'] = 0
        daily_stats.append(row)

    daily_stats_df = pl.DataFrame(daily_stats)
    print(str(daily_stats_df))

    # === 2. 汇总统计 ===
    print("\n\n## 二、全量汇总统计")
    print("-" * 100)
    for label in ['T3', 'T5', 'T10']:
        col = f'ret_{label}'
        valid = results_df.filter(pl.col(col).is_not_null())
        if not valid.is_empty():
            rets = valid[col]
            print(f"\n{label} ({len(rets)} 条有效数据):")
            print(f"  平均收益: {rets.mean():.2f}%")
            print(f"  中位收益: {rets.median():.2f}%")
            print(f"  胜率:     {(rets > 0).sum() / len(rets) * 100:.1f}%")
            print(f"  最大收益: {rets.max():.2f}%")
            print(f"  最大亏损: {rets.min():.2f}%")
            # 分位数
            q25 = rets.quantile(0.25)
            q75 = rets.quantile(0.75)
            print(f"  25/75分位: {q25:.2f}% / {q75:.2f}%")

    # === 3. 首次上榜统计 ===
    print("\n\n## 三、首次上榜股票盈亏统计")
    print("-" * 100)

    # 标记首次上榜
    first_date_list = []
    for row in results_df.iter_rows(named=True):
        s = row['symbol']
        pd_str = row['pred_date']
        is_first = (first_dates_map.get(s) == pd_str)
        first_date_list.append(is_first)

    results_df = results_df.with_columns(
        pl.Series('is_first_appear', first_date_list)
    )

    first_df = results_df.filter(pl.col('is_first_appear') == True)
    print(f"\n首次上榜股票数: {first_df['symbol'].n_unique()}")
    print(f"首次上榜记录数: {first_df.height}")

    for label in ['T3', 'T5', 'T10']:
        col = f'ret_{label}'
        valid = first_df.filter(pl.col(col).is_not_null())
        if not valid.is_empty():
            rets = valid[col]
            print(f"\n首次上榜 {label} ({len(rets)} 条有效数据):")
            print(f"  平均收益: {rets.mean():.2f}%")
            print(f"  中位收益: {rets.median():.2f}%")
            print(f"  胜率:     {(rets > 0).sum() / len(rets) * 100:.1f}%")
            print(f"  最大收益: {rets.max():.2f}%")
            print(f"  最大亏损: {rets.min():.2f}%")

    # === 4. 首次上榜明细 ===
    print("\n\n## 四、首次上榜股票明细")
    print("-" * 100)

    first_detail = first_df.select([
        'pred_date', 'symbol', 'name', 'pred_close',
        'ret_T3', 'ret_T5', 'ret_T10',
    ]).sort('pred_date', 'symbol')

    print(str(first_detail))

    # === 5. 每日top20盈亏明细 ===
    print("\n\n## 五、每日top20盈亏明细")
    print("-" * 100)

    for pred_date in sorted(results_df['pred_date'].unique().to_list()):
        day_df = results_df.filter(pl.col('pred_date') == pred_date).sort('rank')
        print(f"\n--- {pred_date} ---")
        cols = ['rank', 'symbol', 'name', 'pred_close', 'ret_T3', 'ret_T5', 'ret_T10']
        avail_cols = [c for c in cols if c in day_df.columns]
        print(str(day_df.select(avail_cols)))

    # === 6. 对比：首次上榜 vs 非首次 ===
    print("\n\n## 六、首次上榜 vs 非首次上榜 对比")
    print("-" * 100)

    non_first_df = results_df.filter(pl.col('is_first_appear') == False)
    print(f"{'指标':<20} {'首次上榜':>12} {'非首次上榜':>12} {'差值':>12}")
    print("-" * 60)
    for label in ['T3', 'T5', 'T10']:
        col = f'ret_{label}'
        f_valid = first_df.filter(pl.col(col).is_not_null())
        nf_valid = non_first_df.filter(pl.col(col).is_not_null())
        if not f_valid.is_empty() and not nf_valid.is_empty():
            f_mean = f_valid[col].mean()
            nf_mean = nf_valid[col].mean()
            f_wr = (f_valid[col] > 0).sum() / len(f_valid) * 100
            nf_wr = (nf_valid[col] > 0).sum() / len(nf_valid) * 100
            print(f"{label}_平均收益%    {f_mean:>12.2f} {nf_mean:>12.2f} {f_mean-nf_mean:>12.2f}")
            print(f"{label}_胜率%        {f_wr:>12.1f} {nf_wr:>12.1f} {f_wr-nf_wr:>12.1f}")

    return results_df


def main():
    print("加载预测数据...")
    pred_df = load_predictions()
    print(f"  预测记录: {pred_df.height}")

    print("加载日线数据...")
    raw = load_raw_daily()
    print(f"  日线记录: {raw.height}")

    trading_dates = get_trading_dates(raw)
    print(f"  交易日数: {len(trading_dates)}")
    print(f"  日期范围: {trading_dates[0]} ~ {trading_dates[-1]}")

    print("计算收益率...")
    results_df = compute_returns(pred_df, raw, trading_dates)
    print(f"  有效记录: {results_df.height}")

    print("识别首次上榜...")
    first_dates_map = identify_first_appearances(pred_df)
    print(f"  独立股票数: {len(first_dates_map)}")

    print("生成报告...\n")
    results_df = generate_report(results_df, first_dates_map)

    # 保存结果
    output_path = '/home/falltree/zt-lab/sandbox/top20_june2026_analysis.parquet'
    PathGuard.write_parquet(results_df, output_path)
    print(f"\n结果已保存: {output_path}")


if __name__ == '__main__':
    main()
