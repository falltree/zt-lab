"""Index Classifier — 指数分类系统（自动标签版）。

5层分类 + 自动标签 + Sector Cluster:
1. broad_market: 宽基指数
2. style: 风格指数
3. tech: 科技生态指数
4. cyclical: 周期行业指数
5. defensive: 防御指数
6. industry: 881行业指数（自动分类）
7. concept: 880概念指数（自动标签）

自动标签规则:
- 基于指数名称关键词匹配
- 自动分配category/style/theme_tags
- 自动构建Sector Cluster
"""
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field


@dataclass
class IndexMeta:
    """指数元信息"""
    code: str
    name: str
    category: str
    sub_category: str = ""
    rs_role: str = ""
    description: str = ""
    index_type: str = ""
    style: str = ""
    theme_tags: str = ""
    is_sector: bool = False
    is_hunter_sensitive: bool = False


INDEX_REGISTRY: Dict[str, IndexMeta] = {}

_BROAD_MARKET = {
    "999999": ("上证指数", "composite", "market_direction", "上证综合指数"),
    "000300": ("沪深300", "large_cap", "benchmark_large", "A股核心大盘基准"),
    "000016": ("上证50", "mega_cap", "institutional", "超大盘蓝筹"),
    "000905": ("中证500", "mid_cap", "benchmark_mid", "中盘股基准"),
    "000852": ("中证1000", "small_cap", "benchmark_small", "小盘股基准"),
    "399001": ("深证成指", "composite", "shenzhen_benchmark", "深圳核心指数"),
    "399006": ("创业板指", "growth", "chinext", "创业板核心"),
    "399106": ("深证综指", "composite", "shenzhen_composite", "深圳全市场"),
    "000010": ("上证180", "large_cap", "shanghai_core", "上证核心180"),
    "000009": ("上证380", "mid_cap", "shanghai_mid", "上证中盘"),
    "000906": ("中证800", "broad", "broad_benchmark", "沪深300+中证500"),
    "000510": ("中证A500", "broad", "a500", "中证A500宽基"),
    "000903": ("中证A100", "large_cap", "top100", "中证A100"),
    "899050": ("北证50", "micro_cap", "bse", "北交所核心"),
    "000698": ("科创100", "tech_small", "kc100", "科创板中小盘"),
}

_STYLE = {
    "399372": ("大盘成长", "large_growth", "style_growth_large", "大盘成长风格"),
    "399373": ("大盘价值", "large_value", "style_value_large", "大盘价值风格"),
    "399374": ("中盘成长", "mid_growth", "style_growth_mid", "中盘成长风格"),
    "399375": ("中盘价值", "mid_value", "style_value_mid", "中盘价值风格"),
    "399376": ("小盘成长", "small_growth", "style_growth_small", "小盘成长风格"),
    "399377": ("小盘价值", "small_value", "style_value_small", "小盘价值风格"),
    "880823": ("微盘股", "micro", "style_micro", "微盘股指数"),
    "880712": ("微小盘股", "nano", "style_nano", "极小盘股"),
    "399370": ("国证成长", "growth", "style_growth", "国证成长风格"),
    "399371": ("国证价值", "value", "style_value", "国证价值风格"),
    "399296": ("创成长", "chinext_growth", "chinext_growth", "创业板成长"),
    "399295": ("创价值", "chinext_value", "chinext_value", "创业板价值"),
    "399346": ("深证成长", "sz_growth", "sz_growth", "深证成长风格"),
    "399348": ("深证价值", "sz_value", "sz_value", "深证价值风格"),
}

_TECH = {
    "000688": ("科创50", "kc50", "tech_kc50", "科创板核心"),
    "000682": ("科创信息", "kc_it", "tech_kc_it", "科创板信息技术"),
    "000685": ("科创芯片", "kc_chip", "tech_kc_chip", "科创板芯片"),
    "000683": ("科创生物", "kc_bio", "tech_kc_bio", "科创板生物医药"),
    "000689": ("科创材料", "kc_material", "tech_kc_material", "科创板新材料"),
    "000687": ("科创高装", "kc_equipment", "tech_kc_equipment", "科创板高端装备"),
    "000690": ("科创成长", "kc_growth", "tech_kc_growth", "科创板成长"),
    "000680": ("科创综指", "kc_composite", "tech_kc_all", "科创板综合"),
    "399699": ("金融科技", "fintech", "tech_fintech", "金融科技指数"),
    "399363": ("国证算力", "computing", "tech_computing", "算力指数"),
    "399262": ("数字经济", "digital", "tech_digital", "数字经济指数"),
    "399276": ("创科技", "chinext_tech", "tech_chinext", "创业板科技"),
    "399608": ("科技100", "tech100", "tech_top100", "科技100指数"),
}

_CYCLICAL = {
    "399366": ("能源金属", "energy_metal", "cyclical_energy_metal", "能源金属指数"),
    "000986": ("全指能源", "energy", "cyclical_energy", "全指能源"),
    "000987": ("全指材料", "material", "cyclical_material", "全指材料"),
    "881078": ("能源金属", "energy_metal_sector", "cyclical_em_sector", "能源金属行业"),
    "881075": ("贵金属", "precious_metal", "cyclical_precious", "贵金属行业"),
    "881071": ("工业金属", "industrial_metal", "cyclical_industrial", "工业金属行业"),
    "881002": ("煤炭开采", "coal", "cyclical_coal", "煤炭行业"),
    "881007": ("油气开采", "oil_gas", "cyclical_oil", "油气行业"),
    "881459": ("电力", "power", "cyclical_power", "电力行业"),
    "881026": ("化学原料", "chemical", "cyclical_chemical", "化学原料行业"),
    "399319": ("资源优势", "resource", "cyclical_resource", "资源优势指数"),
}

_DEFENSIVE = {
    "000015": ("红利指数", "dividend", "defensive_dividend", "上证红利"),
    "399321": ("国证红利", "dividend_gz", "defensive_dividend_gz", "国证红利"),
    "399324": ("深证红利", "dividend_sz", "defensive_dividend_sz", "深证红利"),
    "881386": ("全国性银行", "bank", "defensive_bank", "银行行业"),
    "881389": ("地方性银行", "regional_bank", "defensive_regional_bank", "地方银行"),
    "881467": ("燃气", "gas", "defensive_gas", "燃气公用事业"),
    "881468": ("水务", "water", "defensive_water", "水务公用事业"),
    "881442": ("公路铁路", "infra", "defensive_infra", "公路铁路基础设施"),
    "000992": ("全指金融", "finance", "defensive_finance", "全指金融"),
    "881394": ("证券", "securities", "defensive_securities", "证券行业"),
    "881395": ("保险", "insurance", "defensive_insurance", "保险行业"),
}

_INDUSTRY_SECTORS = {
    "881130": ("酿酒", "liquor", "industry_liquor", "白酒行业"),
    "881319": ("半导体", "semiconductor", "industry_semi", "半导体行业"),
    "881262": ("电池", "battery", "industry_battery", "电池行业"),
    "881275": ("光伏设备", "solar", "industry_solar", "光伏行业"),
    "881355": ("软件服务", "software", "industry_software", "软件行业"),
    "881333": ("元器件", "components", "industry_components", "电子元器件"),
    "881231": ("化学制药", "pharma", "industry_pharma", "化学制药"),
    "881218": ("汽车零部件", "auto_parts", "industry_auto", "汽车零部件"),
    "881212": ("乘用车", "auto", "industry_auto_vehicle", "乘用车行业"),
    "881326": ("消费电子", "consumer_elec", "industry_ce", "消费电子"),
    "881338": ("通信设备", "telecom", "industry_telecom", "通信设备"),
    "881369": ("游戏", "game", "industry_game", "游戏行业"),
    "881418": ("房地产开发", "realestate", "industry_realestate", "房地产"),
    "881241": ("医疗器械", "med_device", "industry_med_device", "医疗器械"),
    "881352": ("IT设备", "it_equipment", "industry_it", "IT设备"),
    "881288": ("航空装备", "aerospace", "industry_aerospace", "航空装备"),
    "881291": ("军工电子", "military_elec", "industry_military", "军工电子"),
    "881313": ("自动化设备", "automation", "industry_automation", "自动化设备"),
    "881329": ("光学光电", "optics", "industry_optics", "光学光电"),
    "881234": ("生物制品", "biotech", "industry_biotech", "生物制品"),
}


_KEYWORD_RULES = {
    "tech_growth": [
        "芯片", "半导体", "算力", "AI", "人工智能", "智能", "软件",
        "IT", "信息", "数据", "数字", "科技", "科创", "计算机",
        "通信", "5G", "6G", "云计算", "大数据", "区块链",
        "机器人", "自动化", "工业互联", "物联网", "信创",
    ],
    "speculative_growth": [
        "概念", "元宇宙", "虚拟现实", "NFT", "Web3", "游戏",
        "网红", "直播", "抖音", "小红书", "短剧", "IP经济",
        "博彩", "体育概念",
    ],
    "defensive": [
        "银行", "保险", "红利", "电力", "水务", "燃气", "公路",
        "铁路", "港口", "公用事业", "基建",
    ],
    "cyclical_beta": [
        "能源", "金属", "有色", "煤炭", "油气", "化工", "钢铁",
        "水泥", "建材", "稀土", "资源", "锂矿", "钴", "镍",
    ],
    "consumer": [
        "消费", "食品", "饮料", "白酒", "乳品", "调味品", "零食",
        "家电", "零售", "电商", "服装", "纺织", "家居",
    ],
    "healthcare": [
        "医药", "医疗", "生物", "疫苗", "中药", "创新药", "医美",
        "器械", "CXO", "保健", "养老",
    ],
    "new_energy": [
        "光伏", "风电", "新能源", "储能", "充电桩", "氢能",
        "电池", "锂电", "钠电", "固态电池", "核电", "绿色电力",
    ],
    "military": [
        "军工", "国防", "航空", "航天", "航海", "兵装",
    ],
    "finance": [
        "金融", "证券", "银行", "保险", "信托", "期货",
    ],
    "real_estate": [
        "房地产", "房产", "建筑", "装修", "建材",
    ],
}

_SECTOR_CLUSTERS = {
    "AI_CLUSTER": {
        "name": "AI生态群",
        "description": "AI+算力+芯片+软件",
        "codes": {
            "000688", "000685", "000682", "399699", "399363",
            "881319", "881355", "881352", "881333",
            "880948", "880693", "880732", "880645", "880654",
            "880978", "880579", "880958", "880711", "880916",
            "880637", "880660", "880669",
        },
    },
    "RESOURCE_CLUSTER": {
        "name": "资源周期群",
        "description": "能源金属+有色+化工+煤炭",
        "codes": {
            "399366", "881078", "881075", "881071", "881082",
            "881002", "881007", "881026", "881034", "881055",
            "880535", "880899", "880612", "880922",
        },
    },
    "DEFENSIVE_CLUSTER": {
        "name": "防御群",
        "description": "银行+电力+红利+公用事业",
        "codes": {
            "000015", "399321", "399324", "881386", "881389",
            "881459", "881467", "881468", "881442", "000992",
            "881394", "881395",
        },
    },
    "SMALLCAP_CLUSTER": {
        "name": "小盘群",
        "description": "微盘+小盘成长+中证1000",
        "codes": {
            "000852", "399376", "880823", "880712", "399006",
            "880529",
        },
    },
    "NEW_ENERGY_CLUSTER": {
        "name": "新能源群",
        "description": "光伏+风电+储能+电池+充电桩",
        "codes": {
            "881275", "881262", "881282", "881268",
            "880544", "880582", "880583", "880730", "880534",
            "880742", "880755", "880638", "880649", "880737",
        },
    },
    "MILITARY_CLUSTER": {
        "name": "军工群",
        "description": "航空+航天+军工电子+兵装",
        "codes": {
            "881288", "881289", "881287", "881290", "881291",
            "880507", "880528", "880616", "880950",
        },
    },
    "HEALTHCARE_CLUSTER": {
        "name": "医药群",
        "description": "化学制药+生物制品+医疗器械+中药",
        "codes": {
            "881231", "881234", "881241", "881247", "881252", "881256",
            "880557", "880652", "880747", "880920", "880933",
        },
    },
    "CONSUMER_CLUSTER": {
        "name": "消费群",
        "description": "白酒+食品+家电+零售",
        "codes": {
            "881130", "881136", "881139", "881140", "881144",
            "881184", "881187", "881200", "881207",
            "880564", "880572",
        },
    },
    "SEMICONDUCTOR_CLUSTER": {
        "name": "半导体群",
        "description": "芯片+封装+光刻+存储",
        "codes": {
            "881319", "881333", "881326", "881329",
            "000685", "880952", "880672", "880716", "880635",
            "880726", "880758",
        },
    },
}


def _classify_by_keywords(name: str) -> tuple:
    """根据名称关键词自动分类。"""
    styles_found = []
    for style, keywords in _KEYWORD_RULES.items():
        for kw in keywords:
            if kw in name:
                styles_found.append(style)
                break

    if not styles_found:
        return "other", "uncategorized", "", False

    primary = styles_found[0]
    tags = ",".join(styles_found)

    is_sector = primary in ("defensive", "cyclical_beta", "consumer",
                            "healthcare", "new_energy", "military",
                            "finance", "real_estate")
    is_hunter = primary in ("tech_growth", "speculative_growth",
                            "cyclical_beta", "new_energy", "military")

    return primary, tags, is_sector, is_hunter


def _build_registry():
    """构建指数注册表"""
    for category, indices in [
        ("broad_market", _BROAD_MARKET),
        ("style", _STYLE),
        ("tech", _TECH),
        ("cyclical", _CYCLICAL),
        ("defensive", _DEFENSIVE),
        ("industry", _INDUSTRY_SECTORS),
    ]:
        for code, (name, sub_cat, rs_role, desc) in indices.items():
            idx_type = "industry" if code.startswith("881") else \
                       "concept" if code.startswith("880") else "wide_base"
            INDEX_REGISTRY[code] = IndexMeta(
                code=code, name=name, category=category,
                sub_category=sub_cat, rs_role=rs_role, description=desc,
                index_type=idx_type, is_sector=(category in ("cyclical", "defensive", "industry")),
                is_hunter_sensitive=(category in ("tech", "cyclical", "industry")),
            )


_build_registry()


def auto_classify_index(code: str, name: str) -> IndexMeta:
    """自动分类指数（用于880/881未在手动注册表中的指数）。"""
    existing = INDEX_REGISTRY.get(code)
    if existing:
        return existing

    idx_type = "industry" if code.startswith("881") else \
               "concept" if code.startswith("880") else "wide_base"

    primary_style, tags, is_sector, is_hunter = _classify_by_keywords(name)

    category = "industry" if idx_type == "industry" else \
               "concept" if idx_type == "concept" else "other"

    if primary_style in ("defensive",):
        category = "defensive"
    elif primary_style in ("cyclical_beta",):
        category = "cyclical"
    elif primary_style in ("tech_growth", "speculative_growth"):
        category = "tech" if idx_type != "industry" else "industry"

    meta = IndexMeta(
        code=code, name=name, category=category,
        sub_category=primary_style, rs_role=f"auto_{primary_style}",
        description=name, index_type=idx_type, style=primary_style,
        theme_tags=tags, is_sector=bool(is_sector),
        is_hunter_sensitive=bool(is_hunter),
    )
    INDEX_REGISTRY[code] = meta
    return meta


def build_full_registry(catalog_df=None) -> Dict[str, IndexMeta]:
    """从raw数据目录构建完整注册表（含自动分类）。"""
    if catalog_df is not None:
        for row in catalog_df.iter_rows(named=True):
            code = row["index_code"]
            name = row["index_name"]
            if code not in INDEX_REGISTRY:
                auto_classify_index(code, name)
    return INDEX_REGISTRY


def get_index_meta(code: str) -> Optional[IndexMeta]:
    """获取指数元信息"""
    return INDEX_REGISTRY.get(code)


def get_indices_by_category(category: str) -> Dict[str, IndexMeta]:
    """按分类获取指数"""
    return {c: m for c, m in INDEX_REGISTRY.items() if m.category == category}


def get_indices_by_type(idx_type: str) -> Dict[str, IndexMeta]:
    """按类型获取指数（industry/concept/wide_base）"""
    return {c: m for c, m in INDEX_REGISTRY.items() if m.index_type == idx_type}


def get_indices_by_style(style: str) -> Dict[str, IndexMeta]:
    """按风格获取指数"""
    return {c: m for c, m in INDEX_REGISTRY.items() if m.style == style or m.sub_category == style}


def get_hunter_sensitive_indices() -> Dict[str, IndexMeta]:
    """获取Hunter敏感指数"""
    return {c: m for c, m in INDEX_REGISTRY.items() if m.is_hunter_sensitive}


def get_broad_market_indices() -> Dict[str, IndexMeta]:
    return get_indices_by_category("broad_market")


def get_style_indices() -> Dict[str, IndexMeta]:
    return get_indices_by_category("style")


def get_tech_indices() -> Dict[str, IndexMeta]:
    return get_indices_by_category("tech")


def get_cyclical_indices() -> Dict[str, IndexMeta]:
    return get_indices_by_category("cyclical")


def get_defensive_indices() -> Dict[str, IndexMeta]:
    return get_indices_by_category("defensive")


def get_industry_indices() -> Dict[str, IndexMeta]:
    return get_indices_by_category("industry")


def get_ecology_indices() -> Dict[str, IndexMeta]:
    """获取生态层核心指数（RS矩阵用）"""
    ecology_codes = [
        "999999", "000300", "000016", "000905", "000852",
        "399006", "399372", "399373", "399376", "399377",
        "880823", "000688", "000685", "399699",
        "399366", "000015", "881386",
    ]
    return {c: INDEX_REGISTRY[c] for c in ecology_codes if c in INDEX_REGISTRY}


def get_sector_clusters() -> Dict[str, Dict]:
    """获取Sector Cluster定义"""
    return _SECTOR_CLUSTERS


def get_cluster_for_index(code: str) -> List[str]:
    """获取指数所属的Cluster列表"""
    clusters = []
    for cluster_name, cluster_def in _SECTOR_CLUSTERS.items():
        if code in cluster_def["codes"]:
            clusters.append(cluster_name)
    return clusters


RS_PAIRS = {
    "small_vs_large": ("000852", "000300", "中证1000/沪深300"),
    "growth_vs_value": ("399376", "399373", "小盘成长/大盘价值"),
    "small_growth_vs_large_value": ("399376", "399373", "小盘成长/大盘价值"),
    "tech_vs_defensive": ("000688", "000015", "科创50/红利"),
    "chip_vs_dividend": ("000685", "000015", "科创芯片/红利"),
    "microcap_vs_midcap": ("880823", "000905", "微盘股/中证500"),
    "fintech_vs_hs300": ("399699", "000300", "金融科技/沪深300"),
    "energy_metal_vs_dividend": ("399366", "000015", "能源金属/红利"),
    "chinext_vs_sz50": ("399006", "399850", "创业板指/深证50"),
    "kc50_vs_hs300": ("000688", "000300", "科创50/沪深300"),
    "broad_bull": ("999999", "000016", "上证指数/上证50"),
}


def get_rs_pair(pair_name: str) -> Optional[tuple]:
    """获取RS配对"""
    return RS_PAIRS.get(pair_name)
