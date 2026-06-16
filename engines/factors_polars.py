"""
因子定义模块 - 纯 Polars 版本
所有因子使用 Polars 表达式计算，无 numba 依赖
"""
import polars as pl


class FactorsPolars:
    """纯 Polars 因子计算类"""
    
    @staticmethod
    def compute_zlcc(df: pl.DataFrame) -> pl.DataFrame:
        """主力筹码因子"""
        return df.with_columns([
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3).alias("jj"),
            pl.when(pl.col("high") == pl.col("low")).then(4.0).otherwise(pl.col("high") - pl.col("low")).alias("spread"),
            (pl.col("amount") / pl.col("spread")).alias("qj0"),
            pl.min_horizontal(["open", "close"]).alias("min_oc"),
            pl.max_horizontal(["open", "close"]).alias("max_oc"),
            (pl.col("qj0") * (pl.col("min_oc") - pl.col("low"))).alias("buy1"),
            (pl.col("qj0") * (pl.col("jj") - pl.col("min_oc"))).alias("buy2"),
            (pl.col("qj0") * (pl.col("max_oc") - pl.col("jj"))).alias("sell1"),
            (pl.col("qj0") * (pl.col("high") - pl.col("max_oc"))).alias("sell2"),
            ((pl.col("buy1") + pl.col("buy2") - pl.col("sell1") - pl.col("sell2")) / 10000).alias("dt"),
            pl.col("dt").rolling_sum(22, min_periods=1).alias("zl1"),
            pl.col("dt").rolling_sum(44, min_periods=1).alias("zl2"),
            pl.col("dt").rolling_sum(66, min_periods=1).alias("zl3"),
            pl.col("dt").rolling_sum(135, min_periods=1).alias("zl6"),
            pl.col("dt").rolling_sum(250, min_periods=1).alias("zl12"),
        ])
    
    @staticmethod
    def compute_ma(df: pl.DataFrame) -> pl.DataFrame:
        """移动平均因子"""
        return df.with_columns([
            pl.col("close").rolling_mean(5, min_periods=1).alias("ma5"),
            pl.col("close").rolling_mean(10, min_periods=1).alias("ma10"),
            pl.col("close").rolling_mean(20, min_periods=1).alias("ma20"),
            pl.col("close").rolling_mean(30, min_periods=1).alias("ma30"),
            pl.col("close").rolling_mean(60, min_periods=1).alias("ma60"),
            pl.col("close").rolling_mean(135, min_periods=1).alias("ma135"),
        ])
    
    @staticmethod
    def compute_vol(df: pl.DataFrame) -> pl.DataFrame:
        """成交量因子"""
        return df.with_columns([
            pl.col("volume").alias("vol"),
            pl.col("volume").rolling_mean(5, min_periods=1).alias("mavol5"),
            pl.col("volume").rolling_mean(35, min_periods=1).alias("mavol35"),
        ])
    
    @staticmethod
    def compute_macd(df: pl.DataFrame, short=12, long=26, mid=9) -> pl.DataFrame:
        """MACD因子"""
        return df.with_columns([
            pl.col("close").ewm_mean(short, adjust=False).alias("ema12"),
            pl.col("close").ewm_mean(long, adjust=False).alias("ema26"),
            (pl.col("ema12") - pl.col("ema26")).alias("dif"),
            pl.col("dif").ewm_mean(mid, adjust=False).alias("dea"),
            2 * (pl.col("dif") - pl.col("dea")).alias("macd"),
        ])
    
    @staticmethod
    def compute_rsi(df: pl.DataFrame, n1=6, n2=12, n3=24) -> pl.DataFrame:
        """RSI因子"""
        return df.with_columns([
            (pl.col("close") - pl.col("close").shift(1)).alias("delta"),
            pl.when(pl.col("delta") > 0).then(pl.col("delta")).otherwise(0).alias("gain"),
            pl.when(pl.col("delta") < 0).then(-pl.col("delta")).otherwise(0).alias("loss"),
            pl.col("gain").rolling_sum(n1, min_periods=1).alias("gain_sum1"),
            pl.col("loss").rolling_sum(n1, min_periods=1).alias("loss_sum1"),
            (100 * pl.col("gain_sum1") / (pl.col("gain_sum1") + pl.col("loss_sum1"))).alias("rsi1"),
            pl.col("gain").rolling_sum(n2, min_periods=1).alias("gain_sum2"),
            pl.col("loss").rolling_sum(n2, min_periods=1).alias("loss_sum2"),
            (100 * pl.col("gain_sum2") / (pl.col("gain_sum2") + pl.col("loss_sum2"))).alias("rsi2"),
            pl.col("gain").rolling_sum(n3, min_periods=1).alias("gain_sum3"),
            pl.col("loss").rolling_sum(n3, min_periods=1).alias("loss_sum3"),
            (100 * pl.col("gain_sum3") / (pl.col("gain_sum3") + pl.col("loss_sum3"))).alias("rsi3"),
        ])
    
    @staticmethod
    def compute_kdj(df: pl.DataFrame, n=9, m1=3, m2=3) -> pl.DataFrame:
        """KDJ因子"""
        return df.with_columns([
            pl.col("low").rolling_min(n, min_periods=1).alias("llv9"),
            pl.col("high").rolling_max(n, min_periods=1).alias("hhv9"),
            (100 * (pl.col("close") - pl.col("llv9")) / (pl.col("hhv9") - pl.col("llv9"))).alias("rsv"),
            pl.col("rsv").rolling_mean(m1, min_periods=1).alias("k"),
            pl.col("k").rolling_mean(m2, min_periods=1).alias("d"),
            (3 * pl.col("k") - 2 * pl.col("d")).alias("j"),
        ])
    
    @staticmethod
    def compute_cci(df: pl.DataFrame, n=14) -> pl.DataFrame:
        """CCI因子"""
        return df.with_columns([
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3).alias("typ"),
            pl.col("typ").rolling_mean(n, min_periods=1).alias("typ_ma"),
            pl.col("typ").rolling_std(n, min_periods=1).alias("typ_std"),
            (1000 * (pl.col("typ") - pl.col("typ_ma")) / (15 * pl.col("typ_std"))).alias("cci"),
        ])
    
    @staticmethod
    def compute_dmi(df: pl.DataFrame, n=14, m=6) -> pl.DataFrame:
        """DMI因子"""
        return df.with_columns([
            (pl.col("high") - pl.col("low")).alias("tr1"),
            (pl.col("high") - pl.col("close").shift(1)).abs().alias("tr2"),
            (pl.col("low") - pl.col("close").shift(1)).abs().alias("tr3"),
            pl.max_horizontal(["tr1", "tr2", "tr3"]).alias("tr"),
            (pl.col("high") - pl.col("high").shift(1)).alias("hd"),
            (pl.col("low").shift(1) - pl.col("low")).alias("ld"),
            pl.when(pl.col("hd") > 0).when(pl.col("hd") > pl.col("ld")).then(pl.col("hd")).otherwise(0).alias("dm_plus"),
            pl.when(pl.col("ld") > 0).when(pl.col("ld") > pl.col("hd")).then(pl.col("ld")).otherwise(0).alias("dm_minus"),
            pl.col("tr").rolling_sum(n, min_periods=1).alias("tr_sum"),
            pl.col("dm_plus").rolling_sum(n, min_periods=1).alias("dm_plus_sum"),
            pl.col("dm_minus").rolling_sum(n, min_periods=1).alias("dm_minus_sum"),
            (100 * pl.col("dm_plus_sum") / pl.col("tr_sum")).alias("pdi"),
            (100 * pl.col("dm_minus_sum") / pl.col("tr_sum")).alias("mdi"),
            (100 * (pl.col("pdi") - pl.col("mdi")).abs() / (pl.col("pdi") + pl.col("mdi"))).alias("dx"),
            pl.col("dx").rolling_mean(m, min_periods=1).alias("adx"),
        ])
    
    @staticmethod
    def compute_bollinger(df: pl.DataFrame, window=20, std_mult=2) -> pl.DataFrame:
        """布林带因子"""
        return df.with_columns([
            pl.col("close").rolling_mean(window, min_periods=1).alias("mb"),
            pl.col("close").rolling_std(window, min_periods=1).alias("std"),
            (pl.col("mb") + std_mult * pl.col("std")).alias("ub"),
            (pl.col("mb") - std_mult * pl.col("std")).alias("lb"),
            ((pl.col("close") - pl.col("lb")) / (pl.col("ub") - pl.col("lb"))).alias("bb"),
            (100 * (pl.col("ub") - pl.col("lb")) / pl.col("mb")).alias("band_width"),
        ])
    
    @staticmethod
    def compute_mtm(df: pl.DataFrame, n=12, m=6) -> pl.DataFrame:
        """动量因子"""
        return df.with_columns([
            (pl.col("close") - pl.col("close").shift(n)).alias("mtm"),
            pl.col("mtm").rolling_mean(m, min_periods=1).alias("mtmma"),
        ])
    
    @staticmethod
    def compute_brar(df: pl.DataFrame, n=26) -> pl.DataFrame:
        """BRAR因子"""
        return df.with_columns([
            pl.col("close").shift(1).alias("ref_close"),
            pl.when(pl.col("high") > pl.col("ref_close")).then(pl.col("high") - pl.col("ref_close")).otherwise(0).alias("br_high"),
            pl.when(pl.col("ref_close") > pl.col("low")).then(pl.col("ref_close") - pl.col("low")).otherwise(0).alias("br_low"),
            pl.when(pl.col("high") > pl.col("open")).then(pl.col("high") - pl.col("open")).otherwise(0).alias("ar_high"),
            pl.when(pl.col("open") > pl.col("low")).then(pl.col("open") - pl.col("low")).otherwise(0).alias("ar_low"),
            pl.col("br_high").rolling_sum(n, min_periods=1).alias("br_high_sum"),
            pl.col("br_low").rolling_sum(n, min_periods=1).alias("br_low_sum"),
            pl.col("ar_high").rolling_sum(n, min_periods=1).alias("ar_high_sum"),
            pl.col("ar_low").rolling_sum(n, min_periods=1).alias("ar_low_sum"),
            (100 * pl.col("br_high_sum") / pl.col("br_low_sum")).alias("br"),
            (100 * pl.col("ar_high_sum") / pl.col("ar_low_sum")).alias("ar"),
        ])
    
    @staticmethod
    def compute_cr(df: pl.DataFrame, n=26) -> pl.DataFrame:
        """CR因子"""
        return df.with_columns([
            ((pl.col("high") + pl.col("low")) / 2).alias("mid"),
            pl.col("mid").shift(1).alias("ref_mid"),
            pl.when(pl.col("high") > pl.col("ref_mid")).then(pl.col("high") - pl.col("ref_mid")).otherwise(0).alias("cr_high"),
            pl.when(pl.col("ref_mid") > pl.col("low")).then(pl.col("ref_mid") - pl.col("low")).otherwise(0).alias("cr_low"),
            pl.col("cr_high").rolling_sum(n, min_periods=1).alias("cr_high_sum"),
            pl.col("cr_low").rolling_sum(n, min_periods=1).alias("cr_low_sum"),
            (100 * pl.col("cr_high_sum") / pl.col("cr_low_sum")).alias("cr"),
        ])
    
    @staticmethod
    def compute_vr(df: pl.DataFrame, n=26) -> pl.DataFrame:
        """VR因子"""
        return df.with_columns([
            pl.col("close").shift(1).alias("ref_close"),
            pl.when(pl.col("close") > pl.col("ref_close")).then(pl.col("volume")).otherwise(0).alias("th"),
            pl.when(pl.col("close") < pl.col("ref_close")).then(pl.col("volume")).otherwise(0).alias("tl"),
            pl.when(pl.col("close") == pl.col("ref_close")).then(pl.col("volume")).otherwise(0).alias("tq"),
            pl.col("th").rolling_sum(n, min_periods=1).alias("th_sum"),
            pl.col("tl").rolling_sum(n, min_periods=1).alias("tl_sum"),
            pl.col("tq").rolling_sum(n, min_periods=1).alias("tq_sum"),
            (100 * (2 * pl.col("th_sum") + pl.col("tq_sum")) / (2 * pl.col("tl_sum") + pl.col("tq_sum"))).alias("vr"),
        ])
    
    @staticmethod
    def compute_psy(df: pl.DataFrame, n=12) -> pl.DataFrame:
        """PSY因子"""
        return df.with_columns([
            pl.when(pl.col("close") > pl.col("close").shift(1)).then(1).otherwise(0).alias("up_day"),
            (100 * pl.col("up_day").rolling_sum(n, min_periods=1) / n).alias("psy"),
        ])
    
    @staticmethod
    def compute_adtm(df: pl.DataFrame, n=23) -> pl.DataFrame:
        """ADTM因子"""
        return df.with_columns([
            pl.col("open").shift(1).alias("ref_open"),
            pl.when(pl.col("open") > pl.col("ref_open")).then(pl.max_horizontal([pl.col("high") - pl.col("open"), pl.col("open") - pl.col("ref_open")])).otherwise(0).alias("dtm"),
            pl.when(pl.col("open") < pl.col("ref_open")).then(pl.max_horizontal([pl.col("open") - pl.col("low"), pl.col("ref_open") - pl.col("open")])).otherwise(0).alias("dbm"),
            pl.col("dtm").rolling_sum(n, min_periods=1).alias("stm"),
            pl.col("dbm").rolling_sum(n, min_periods=1).alias("sbm"),
            pl.when(pl.col("stm") != pl.col("sbm")).then(pl.when(pl.col("stm") > pl.col("sbm")).then((pl.col("stm") - pl.col("sbm")) / pl.col("stm")).otherwise((pl.col("stm") - pl.col("sbm")) / pl.col("sbm"))).otherwise(0).alias("adtm"),
        ])
    
    @staticmethod
    def compute_dxqr(df: pl.DataFrame) -> pl.DataFrame:
        """动向期望因子"""
        return df.with_columns([
            pl.col("close").shift(1).alias("ref_close"),
            pl.when(pl.col("close") > pl.col("ref_close")).then(pl.col("close") - pl.col("ref_close")).otherwise(0).alias("up"),
            pl.when(pl.col("close") <= pl.col("ref_close")).then((pl.col("close") - pl.col("ref_close")).abs()).otherwise(0).alias("dn"),
            pl.col("up").rolling_mean(3, min_periods=1).alias("up_sma"),
            pl.col("dn").rolling_mean(3, min_periods=1).alias("dn_sma"),
            (100 * pl.col("up_sma") / (pl.col("up_sma") + pl.col("dn_sma"))).alias("qd"),
            pl.col("qd").ewm_mean(3, adjust=False).alias("qd_ema"),
            pl.col("low").rolling_min(27, min_periods=1).alias("llv_low"),
            pl.col("high").rolling_max(27, min_periods=1).alias("hhv_high"),
            ((pl.col("close") - pl.col("llv_low")) / (pl.col("hhv_high") - pl.col("llv_low")) * 100).alias("var26"),
            pl.col("var26").rolling_mean(3, min_periods=1).alias("sd"),
            pl.col("sd").rolling_mean(3, min_periods=1).alias("zd"),
        ])
    
    @staticmethod
    def compute_all_factors(df: pl.DataFrame) -> pl.DataFrame:
        """计算所有因子"""
        df = FactorsPolars.compute_zlcc(df)
        df = FactorsPolars.compute_ma(df)
        df = FactorsPolars.compute_vol(df)
        df = FactorsPolars.compute_macd(df)
        df = FactorsPolars.compute_rsi(df)
        df = FactorsPolars.compute_kdj(df)
        df = FactorsPolars.compute_cci(df)
        df = FactorsPolars.compute_dmi(df)
        df = FactorsPolars.compute_bollinger(df)
        df = FactorsPolars.compute_mtm(df)
        df = FactorsPolars.compute_brar(df)
        df = FactorsPolars.compute_cr(df)
        df = FactorsPolars.compute_vr(df)
        df = FactorsPolars.compute_psy(df)
        df = FactorsPolars.compute_adtm(df)
        df = FactorsPolars.compute_dxqr(df)
        return df


FACTOR_LIST = [
    'zl1', 'zl2', 'zl3', 'zl6', 'zl12',
    'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'ma135',
    'vol', 'mavol5', 'mavol35',
    'dif', 'dea', 'macd',
    'rsi1', 'rsi2', 'rsi3',
    'k', 'd', 'j',
    'cci',
    'pdi', 'mdi', 'adx',
    'mb', 'ub', 'lb', 'bb', 'band_width',
    'mtm', 'mtmma',
    'br', 'ar',
    'cr',
    'vr',
    'psy',
    'adtm',
    'qd', 'sd', 'zd',
]
