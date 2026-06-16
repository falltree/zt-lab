#!/usr/bin/env python3
"""
TDX Export Engine - 通达信公式导出引擎
将 Python 因子实现反向输出为通达信副图公式
"""
from typing import Optional, Dict, Any


class TDXFormulaExporter:
    """通达信公式导出器"""

    def __init__(self):
        self.formulas: Dict[str, str] = {}
        self._register_all_formulas()

    def _register_all_formulas(self):
        """注册所有通达信公式"""
        self._register_bollinger_bands()
        self._register_moving_averages()
        self._register_momentum_indicators()
        self._register_volume_indicators()
        self._register_trend_indicators()

    def _register_bollinger_bands(self):
        """注册布林带系列公式"""

        self.formulas['BB'] = """// 布林极限 (BB)
MB:=MA(CLOSE,20);
UB:=MB+2*STD(CLOSE,20);
LB:=MB-2*STD(CLOSE,20);
BB:=(CLOSE-LB)/(UB-LB);
"""

        self.formulas['BB_WIDTH'] = """// 布林极限宽度
MB:=MA(CLOSE,20);
UB:=MB+2*STD(CLOSE,20);
LB:=MB-2*STD(CLOSE,20);
BB_WIDTH:=(UB-LB)/MB*100;
"""

        self.formulas['BOLL'] = """// 布林带主图公式
MB:=MA(CLOSE,20);
UB:=MB+2*STD(CLOSE,20);
LB:=MB-2*STD(CLOSE,20);
UB1:UB;
LB1:LB;
"""

        self.formulas['BB_LIMIT'] = """// 布林极限 (同BB)
MB:=MA(CLOSE,20);
UB:=MB+2*STD(CLOSE,20);
LB:=MB-2*STD(CLOSE,20);
BB_LIMIT:=(CLOSE-LB)/(UB-LB);
"""

    def _register_moving_averages(self):
        """注册移动平均系列公式"""

        self.formulas['MA5'] = """// 5日均线
MA5:MA(CLOSE,5);
"""

        self.formulas['MA10'] = """// 10日均线
MA10:MA(CLOSE,10);
"""

        self.formulas['MA20'] = """// 20日均线
MA20:MA(CLOSE,20);
"""

        self.formulas['MA30'] = """// 30日均线
MA30:MA(CLOSE,30);
"""

        self.formulas['MA60'] = """// 60日均线
MA60:MA(CLOSE,60);
"""

    def _register_momentum_indicators(self):
        """注册动量指标公式"""

        self.formulas['RSI'] = """// RSI相对强弱指标
LC:=REF(CLOSE,1);
RSI1:SMA(MAX(CLOSE-LC,0),6,1)/SMA(ABS(CLOSE-LC),6,1)*100;
RSI2:SMA(MAX(CLOSE-LC,0),12,1)/SMA(ABS(CLOSE-LC),12,1)*100;
RSI3:SMA(MAX(CLOSE-LC,0),24,1)/SMA(ABS(CLOSE-LC),24,1)*100;
"""

        self.formulas['KDJ'] = """// KDJ随机指标
N:=9;
M1:=3;
M2:=3;
RSV:=SMA(MAX(LOW-REF(LOW,1),0),N,1)/SMA(ABS(HIGH-REF(LOW,1)),N,1)*100;
K:SMA(RSV,M1,1);
D:SMA(K,M2,1);
J:3*K-2*D;
"""

        self.formulas['CCI'] = """// CCI顺势指标
TYP:=(HIGH+LOW+CLOSE)/3;
CCI:(TYP-MA(TYP,14))/(0.015*AVEDEV(TYP,14));
"""

        self.formulas['MTM'] = """// 动量指标
MTM:CLOSE-REF(CLOSE,12);
MTMMA:MA(MTM,6);
"""

    def _register_volume_indicators(self):
        """注册成交量指标公式"""

        self.formulas['VOL'] = """// 成交量
VOLUME:VOL;
MAVOL5:MA(VOL,5);
MAVOL35:MA(VOL,35);
"""

        self.formulas['ADTM'] = """// 开盘引导指标
OPEN1:=REF(OPEN,1);
DTM:=IF(OPEN<=OPEN1,0,MAX(HIGH-OPEN,OPEN-OPEN1));
DBM:=IF(OPEN>=OPEN1,0,MAX(OPEN-LOW,OPEN1-OPEN));
STM:=SUM(DTM,23);
SBM:=SUM(DBM,23);
ADTM:IF(STM<>SBM,IF(STM>SBM,(STM-SBM)/STM,(STM-SBM)/SBM),0);
"""

    def _register_trend_indicators(self):
        """注册趋势指标公式"""

        self.formulas['MACD'] = """// MACD指标
DIF:EMA(CLOSE,12)-EMA(CLOSE,26);
DEA:EMA(DIF,9);
MACD:(DIF-DEA)*2;
"""

        self.formulas['DMI'] = """// DMI趋向指标
M:=14;
DMIP:=MAX(HIGH-REF(HIGH,1),0);
DMIM:=MAX(REF(LOW,1)-LOW,0);
TR:=MAX(MAX(HIGH-LOW,ABS(HIGH-REF(CLOSE,1))),ABS(LOW-REF(CLOSE,1)));
PDI:=SMA(DMIP,M,1)/TR*100;
MDI:=SMA(DMIM,M,1)/TR*100;
ADX:=SMA(ABS(MDI-PDI)/(MDI+PDI)*100,M,1);
"""

        self.formulas['DXQR'] = """// 动向期望指标
N:=14;
MM:=MIN(HIGH-LOW,ABS(HIGH-REF(CLOSE,1)));
MM:=MIN(MM,ABS(LOW-REF(CLOSE,1)));
DMP:=IF(HIGH>REF(HIGH,1),HIGH-REF(HIGH,1),0);
DMM:=IF(LOW<REF(LOW,1),REF(LOW,1)-LOW,0);
TR:=SUM(MM,N);
SD:=SUM(DMP,N)/TR*100;
ZD:=SUM(DMM,N)/TR*100;
JSD:=(SD-ZD)/ABS(SD+ZD)*100;
JZD:=SMA(JSD,6,1);
QD:=SMA(JSD,14,1)-SMA(JZD,14,1);
"""

    def export(self, factor: str, show_code: bool = True) -> str:
        """
        导出指定因子的通达信公式

        Args:
            factor: 因子名称（如 'BB_WIDTH', 'BB_LIMIT', 'RSI' 等）
            show_code: 是否打印公式代码

        Returns:
            通达信公式字符串
        """
        if factor not in self.formulas:
            return f"// 因子 {factor} 未找到"

        formula = self.formulas[factor]

        if show_code:
            print("=" * 80)
            print(f" 通达信公式: {factor}")
            print("=" * 80)
            print(formula)
            print("=" * 80)

        return formula

    def list_all_factors(self) -> list:
        """列出所有可导出的因子"""
        return list(self.formulas.keys())

    def export_all(self):
        """导出所有因子"""
        for factor in self.formulas.keys():
            self.export(factor)


_exporter_instance: Optional[TDXFormulaExporter] = None


def get_exporter() -> TDXFormulaExporter:
    """获取导出器单例"""
    global _exporter_instance
    if _exporter_instance is None:
        _exporter_instance = TDXFormulaExporter()
    return _exporter_instance


def export_tdx_formula(factor: str, show_code: bool = True) -> str:
    """
    便捷函数：导出指定因子的通达信公式

    Args:
        factor: 因子名称（如 'BB_WIDTH', 'BB_LIMIT' 等）
        show_code: 是否打印公式代码

    Returns:
        通达信公式字符串

    Examples:
        >>> export_tdx_formula('BB_WIDTH')
        >>> export_tdx_formula('BB_LIMIT')
    """
    exporter = get_exporter()
    return exporter.export(factor, show_code)


def list_tdx_formulas() -> list:
    """列出所有可导出的因子名称"""
    exporter = get_exporter()
    return exporter.list_all_factors()
