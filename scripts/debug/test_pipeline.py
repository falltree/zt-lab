import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import polars as pl
from datetime import datetime
from glob import glob
from engines.raw_engine import RawEngine
from engines.factors_46 import compute_all_factors
from engines.cs_engine import CSEngine
from utils.config import load_config
from utils.logger import AlphaLogger

logger = AlphaLogger('test_pipeline')

TDX_PATH = r"D:\TDX_data\TDXraw"
STORAGE_PATH = r"d:\Trae\alphamine\storage"
NUM_STOCKS = 100

def parse_first_n_stocks():
    logger.info(f"Step 1: Parsing first {NUM_STOCKS} stocks from TDX data...")

    config = {
        'storage': {
            'raw_path': f'{STORAGE_PATH}/raw',
            'factors_path': f'{STORAGE_PATH}/factors',
            'cs_path': f'{STORAGE_PATH}/cs',
            'compression': 'snappy'
        },
        'data_source': {
            'tdx_path': TDX_PATH,
            'file_pattern': '*.txt',
            'recursive': False
        }
    }

    engine = RawEngine(config)

    txt_files = glob(os.path.join(TDX_PATH, '*.txt'))[:NUM_STOCKS]

    all_data = {}
    for i, file_path in enumerate(txt_files):
        filename = os.path.basename(file_path)
        df = engine.parse_txt_file(file_path)
        if df is not None and len(df) > 0:
            stock_code = df['stock_code'].iloc[0]
            all_data[stock_code] = df
            if (i + 1) % 10 == 0:
                logger.info(f"Parsed {i + 1}/{NUM_STOCKS} stocks")

    logger.info(f"Total parsed: {len(all_data)} stocks")

    if all_data:
        all_dfs = []
        for stock_code, df in all_data.items():
            df = df.copy()
            df['stock_code'] = stock_code
            all_dfs.append(df)

        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df = combined_df.sort_values(['stock_code', 'date']).reset_index(drop=True)

        year, month = 2024, 1
        output_dir = f"{STORAGE_PATH}/raw/daily/year={year}/month={month:02d}"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'data.parquet')
        combined_df.to_parquet(output_path, compression='snappy')
        logger.info(f"Saved raw data to {output_path}")

    return all_data

def calculate_factors(all_data):
    logger.info(f"Step 2: Calculating factors for {len(all_data)} stocks...")

    all_dfs = []
    for stock_code, df in all_data.items():
        df = df.copy()
        df['stock_code'] = stock_code
        all_dfs.append(df)

    combined_df = pd.concat(all_dfs, ignore_index=True)

    df_pl = pl.from_pandas(combined_df)
    df_pl = df_pl.rename({'date': 'datetime'})

    logger.info(f"Input DataFrame rows: {len(df_pl)}")

    factor_df = compute_all_factors(df_pl, data_type='daily')

    logger.info(f"Factor calculation completed. Output rows: {len(factor_df)}")

    factor_pd = factor_df.to_pandas()

    year, month = 2024, 1
    output_dir = f"{STORAGE_PATH}/factors/daily/year={year}/month={month:02d}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'data.parquet')
    factor_pd.to_parquet(output_path, compression='snappy')
    logger.info(f"Saved factors data to {output_path}")

    return factor_df

def build_cross_section(factor_df):
    logger.info("Step 3: Building cross-section data...")

    config = {
        'storage': {
            'cs_path': f'{STORAGE_PATH}/cs',
        }
    }

    cs_engine = CSEngine(config)

    cs_df = cs_engine.build_cross_section(factor_df)

    if cs_df is not None:
        year, month = 2024, 1
        output_dir = f"{STORAGE_PATH}/cs/daily/year={year}/month={month:02d}"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'data.parquet')
        cs_df.to_parquet(output_path, compression='snappy')
        logger.info(f"Saved CS data to {output_path}")
        logger.info(f"CS DataFrame rows: {len(cs_df)}")
    else:
        logger.warning("CS DataFrame is None")

    return cs_df

def main():
    logger.info("=" * 60)
    logger.info("Starting Full Pipeline Test")
    logger.info("=" * 60)

    start_time = datetime.now()

    all_data = parse_first_n_stocks()

    if not all_data:
        logger.error("No data parsed, aborting")
        return

    factor_df = calculate_factors(all_data)

    if factor_df is None or len(factor_df) == 0:
        logger.error("Factor calculation failed, aborting")
        return

    cs_df = build_cross_section(factor_df)

    end_time = datetime.now()
    elapsed = (end_time - start_time).total_seconds()

    logger.info("=" * 60)
    logger.info(f"Pipeline completed in {elapsed:.2f} seconds")
    logger.info(f"Stocks processed: {len(all_data)}")
    logger.info(f"Factor rows: {len(factor_df) if factor_df else 0}")
    logger.info(f"CS rows: {len(cs_df) if cs_df is not None else 0}")
    logger.info("=" * 60)

if __name__ == '__main__':
    main()