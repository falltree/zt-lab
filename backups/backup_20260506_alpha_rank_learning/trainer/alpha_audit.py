import polars as pl
from typing import Dict, List, Any, Optional
from utils.logger import AlphaLogger

logger = AlphaLogger('alpha_audit')


class AlphaAudit:
    """
    Alpha审计器 - 防过拟合检测（分层审计版）

    核心特性：
    - 分层审计：连续因子 vs 事件因子用不同标准
    - 宽松预筛选 + 多轮组合评估 + 严格筛选
    - 全Polars向量化实现

    审计标准：
    连续因子：IC > 0.02, IR > 0.5
    事件因子：IC > 0.005, pos_rate > 0.55, count > 1000
    组合Alpha：IC > 0.03, IR > 0.8
    """

    def __init__(self, config: Dict = None):
        self.config = config or {}

        self.min_ic_mean_cont = self.config.get('min_ic_mean_cont', 0.02)
        self.min_ic_ir_cont = self.config.get('min_ic_ir_cont', 0.5)

        self.min_ic_mean_event = self.config.get('min_ic_mean_event', 0.005)
        self.min_pos_rate_event = self.config.get('min_pos_rate_event', 0.55)
        self.min_count_event = self.config.get('min_count_event', 1000)

        self.min_ic_mean_combo = self.config.get('min_ic_mean_combo', 0.03)
        self.min_ic_ir_combo = self.config.get('min_ic_ir_combo', 0.8)

        self.min_stability = self.config.get('min_stability', 0.7)

    def filter(self, ic_df: pl.DataFrame, alpha_type_col: Optional[str] = None) -> pl.DataFrame:
        """分层过滤Alpha"""
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Auditing {ic_df.height} alphas with layered criteria...")

        if alpha_type_col and alpha_type_col in ic_df.columns:
            return self._filter_by_type(ic_df, alpha_type_col)
        else:
            return self._filter_by_inference(ic_df)

    def _filter_by_type(self, ic_df: pl.DataFrame, type_col: str) -> pl.DataFrame:
        """根据类型列过滤"""
        filtered = ic_df.filter(
            (
                (pl.col(type_col) == "continuous") &
                (pl.col('ic_mean') > self.min_ic_mean_cont) &
                (pl.col('ic_ir') > self.min_ic_ir_cont)
            )
            |
            (
                (pl.col(type_col) == "event") &
                (pl.col('ic_mean') > self.min_ic_mean_event) &
                (pl.col('pos_rate') > self.min_pos_rate_event) &
                (pl.col('n_days') > self.min_count_event)
            )
        )

        logger.info(f"After layered filter: {filtered.height} alphas passed")
        return filtered

    def _filter_by_inference(self, ic_df: pl.DataFrame) -> pl.DataFrame:
        """根据alpha名称推断类型并过滤"""
        alpha_types = []
        for alpha in ic_df['alpha'].to_list():
            if self._is_event_alpha(alpha):
                alpha_types.append("event")
            else:
                alpha_types.append("continuous")

        type_df = pl.DataFrame({
            'alpha': ic_df['alpha'].to_list(),
            'alpha_type': alpha_types
        })

        merged = ic_df.join(type_df, on='alpha')
        return self._filter_by_type(merged, 'alpha_type')

    def _is_event_alpha(self, alpha: str) -> bool:
        """判断是否为事件Alpha"""
        event_prefixes = ['ev_', 'a_ev_']
        return any(alpha.startswith(p) for p in event_prefixes)

    def filter_loose(self, ic_df: pl.DataFrame, top_k: int = 100) -> pl.DataFrame:
        """宽松预筛选（保留top_k个Alpha用于组合）"""
        if ic_df.is_empty():
            return ic_df

        logger.info(f"Loose pre-filter: keeping top {top_k} alphas...")

        loose_filter = (
            (pl.col('ic_mean') > 0.003) &
            (pl.col('pos_rate') > 0.50) &
            (pl.col('n_days') > 100)
        )

        filtered = ic_df.filter(loose_filter)

        if filtered.height > top_k:
            filtered = filtered.sort('ic_ir', descending=True).head(top_k)

        if filtered.height < 5 and ic_df.height >= 5:
            logger.warning("Loose filter too strict, using top alphas by IR...")
            filtered = ic_df.sort('ic_ir', descending=True).head(top_k)

        logger.info(f"After loose filter: {filtered.height} alphas")
        return filtered

    def evaluate_combo(self, df: pl.DataFrame, alpha_list: List[str], combo_name: str = "alpha_combo") -> Dict[str, Any]:
        """
        评估Alpha组合（核心！）

        Top N Alpha → 等权组合 → 再算IC

        Args:
            df: 原始数据
            alpha_list: Alpha列名列表
            combo_name: 组合列名

        Returns:
            Dict: 组合评估结果
        """
        logger.info(f"Evaluating combo of {len(alpha_list)} alphas...")

        if len(alpha_list) == 0:
            return {}

        combo_expr = pl.sum_horizontal([pl.col(c) for c in alpha_list]).alias(combo_name)
        df = df.with_columns([combo_expr])

        ic_by_date = (
            df.group_by('date')
            .agg([
                pl.corr(combo_name, 'label').alias('ic')
            ])
            .filter(pl.col('ic').is_not_nan())
        )

        if ic_by_date.height < 10:
            return {}

        ic_mean = ic_by_date['ic'].mean()
        ic_std = ic_by_date['ic'].std()
        ic_ir = ic_mean / (ic_std + 1e-8)
        pos_rate = (ic_by_date['ic'] > 0).mean()
        n_days = ic_by_date.height

        result = {
            'combo_ic_mean': ic_mean,
            'combo_ic_std': ic_std,
            'combo_ic_ir': ic_ir,
            'combo_pos_rate': pos_rate,
            'combo_n_days': n_days,
            'pass_combo': ic_mean > self.min_ic_mean_combo and ic_ir > self.min_ic_ir_combo,
            'n_alphas_in_combo': len(alpha_list)
        }

        logger.info(f"Combo evaluation: IC={ic_mean:.4f}, IR={ic_ir:.4f}, PosRate={pos_rate:.1%}, Pass={result['pass_combo']}")

        return result

    def audit_with_multi_round_combo(
        self,
        df: pl.DataFrame,
        ic_df: pl.DataFrame,
        top_k: int = 20
    ) -> Dict[str, Any]:
        """
        完整审计流程：宽松筛选 → 多轮组合评估 → 严格筛选

        组合评估策略：
        第1轮：Top 20 Alpha → 等权组合 → 评估IC
        第2轮：Top 30 Alpha → 等权组合 → 评估IC
        第3轮：Top 10 Alpha → 等权组合 → 评估IC
        第4轮：IC均值最高的20个 → 等权组合 → 评估IC

        Args:
            df: 原始数据
            ic_df: IC统计DataFrame
            top_k: 组合Alpha数量

        Returns:
            Dict: 包含审计结果和组合评估结果
        """
        if ic_df.is_empty():
            return {'final_alphas': pl.DataFrame(), 'combo_results': []}

        logger.info("=" * 60)
        logger.info("Starting audit with MULTI-ROUND combo evaluation...")
        logger.info("=" * 60)

        # === 第0步：宽松筛选 ===
        loose_filtered = self.filter_loose(ic_df, top_k=100)
        logger.info(f"Step 0: After loose filter: {loose_filtered.height} alphas")

        if loose_filtered.height < 5:
            logger.warning("Too few alphas after loose filter!")
            return {
                'final_alphas': loose_filtered,
                'combo_results': [],
                'selected_strategy': 'loose_only'
            }

        combo_results = []
        best_combo = None
        best_alpha_list = None

        # === 第1轮：Top 20 按IC_IR排序 ===
        logger.info("\n--- Round 1: Top 20 by IC_IR ---")
        top20_by_ir = loose_filtered.sort('ic_ir', descending=True).head(20)
        alpha_list_1 = top20_by_ir['alpha'].to_list()
        combo_result_1 = self.evaluate_combo(df, alpha_list_1, "combo_ir_top20")
        combo_results.append({
            'round': 1,
            'strategy': 'top20_by_ic_ir',
            'n_alphas': len(alpha_list_1),
            **combo_result_1
        })

        if combo_result_1.get('pass_combo'):
            logger.info("✅ Round 1 passed!")
            best_combo = combo_result_1
            best_alpha_list = alpha_list_1
        else:
            # === 第2轮：Top 30 按IC_IR排序 ===
            logger.info("\n--- Round 2: Top 30 by IC_IR ---")
            top30_by_ir = loose_filtered.sort('ic_ir', descending=True).head(30)
            alpha_list_2 = top30_by_ir['alpha'].to_list()
            combo_result_2 = self.evaluate_combo(df, alpha_list_2, "combo_ir_top30")
            combo_results.append({
                'round': 2,
                'strategy': 'top30_by_ic_ir',
                'n_alphas': len(alpha_list_2),
                **combo_result_2
            })

            if combo_result_2.get('pass_combo'):
                logger.info("✅ Round 2 passed!")
                best_combo = combo_result_2
                best_alpha_list = alpha_list_2
            else:
                # === 第3轮：Top 10 按IC_IR排序 ===
                logger.info("\n--- Round 3: Top 10 by IC_IR ---")
                top10_by_ir = loose_filtered.sort('ic_ir', descending=True).head(10)
                alpha_list_3 = top10_by_ir['alpha'].to_list()
                combo_result_3 = self.evaluate_combo(df, alpha_list_3, "combo_ir_top10")
                combo_results.append({
                    'round': 3,
                    'strategy': 'top10_by_ic_ir',
                    'n_alphas': len(alpha_list_3),
                    **combo_result_3
                })

                if combo_result_3.get('pass_combo'):
                    logger.info("✅ Round 3 passed!")
                    best_combo = combo_result_3
                    best_alpha_list = alpha_list_3
                else:
                    # === 第4轮：Top 20 按IC均值排序 ===
                    logger.info("\n--- Round 4: Top 20 by IC_mean ---")
                    top20_by_ic = loose_filtered.sort('ic_mean', descending=True).head(20)
                    alpha_list_4 = top20_by_ic['alpha'].to_list()
                    combo_result_4 = self.evaluate_combo(df, alpha_list_4, "combo_ic_top20")
                    combo_results.append({
                        'round': 4,
                        'strategy': 'top20_by_ic_mean',
                        'n_alphas': len(alpha_list_4),
                        **combo_result_4
                    })

                    if combo_result_4.get('pass_combo'):
                        logger.info("✅ Round 4 passed!")
                        best_combo = combo_result_4
                        best_alpha_list = alpha_list_4
                    else:
                        # === 第5轮：Top 15 按IC_IR排序 ===
                        logger.info("\n--- Round 5: Top 15 by IC_IR ---")
                        top15_by_ir = loose_filtered.sort('ic_ir', descending=True).head(15)
                        alpha_list_5 = top15_by_ir['alpha'].to_list()
                        combo_result_5 = self.evaluate_combo(df, alpha_list_5, "combo_ir_top15")
                        combo_results.append({
                            'round': 5,
                            'strategy': 'top15_by_ic_ir',
                            'n_alphas': len(alpha_list_5),
                            **combo_result_5
                        })

                        if combo_result_5.get('pass_combo'):
                            logger.info("✅ Round 5 passed!")
                            best_combo = combo_result_5
                            best_alpha_list = alpha_list_5

        # === 确定最终结果 ===
        if best_alpha_list:
            final_df = loose_filtered.filter(pl.col('alpha').is_in(best_alpha_list))
            selected_strategy = combo_results[-1]['strategy'] if combo_results else 'best_found'
            logger.info(f"\n✅ Final selection: {len(best_alpha_list)} alphas using strategy: {selected_strategy}")
        else:
            # 所有轮都没通过，返回Top 10进行人工审查
            final_df = loose_filtered.sort('ic_ir', descending=True).head(10)
            selected_strategy = 'manual_review'
            logger.warning("\n❌ All rounds failed. Returning top 10 alphas for manual review.")

        return {
            'final_alphas': final_df,
            'combo_results': combo_results,
            'best_combo': best_combo,
            'selected_strategy': selected_strategy,
            'loose_filtered_count': loose_filtered.height
        }

    def audit(self, df: pl.DataFrame, ic_df: pl.DataFrame) -> pl.DataFrame:
        """完整审计流程（简化版）"""
        result = self.audit_with_multi_round_combo(df, ic_df)
        return result['final_alphas']

    def get_combo_report(self, combo_results: List[Dict]) -> str:
        """生成多轮组合评估报告"""
        if not combo_results:
            return "No combo evaluations performed"

        lines = []
        lines.append("=" * 80)
        lines.append("Multi-Round Combo Evaluation Report")
        lines.append("=" * 80)

        lines.append(f"\n{'轮次':>4} {'策略':<25} {'Alpha数':>8} {'IC均值':>10} {'IC_IR':>10} {'正率':>10} {'通过':>6}")
        lines.append("-" * 80)

        for result in combo_results:
            passed = "✅" if result.get('pass_combo') else "❌"
            lines.append(
                f"{result['round']:>4} "
                f"{result['strategy']:<25} "
                f"{result['n_alphas']:>8} "
                f"{result.get('combo_ic_mean', 0):>10.4f} "
                f"{result.get('combo_ic_ir', 0):>10.4f} "
                f"{result.get('combo_pos_rate', 0):>9.1%} "
                f"{passed:>6}"
            )

        return "\n".join(lines)

    def get_audit_report(self, ic_df: pl.DataFrame) -> str:
        """生成审计报告"""
        if ic_df.is_empty():
            return "No alpha to audit"

        total = ic_df.height
        event_count = sum(1 for a in ic_df['alpha'].to_list() if self._is_event_alpha(a))
        cont_count = total - event_count

        lines = []
        lines.append("=" * 80)
        lines.append("Alpha Audit Report (Layered)")
        lines.append("=" * 80)

        lines.append(f"\n📊 审计结果：")
        lines.append(f"  - 总Alpha数: {total}")
        lines.append(f"  - 事件Alpha: {event_count}")
        lines.append(f"  - 连续Alpha: {cont_count}")

        lines.append(f"\n📋 审计标准：")
        lines.append(f"  连续因子: IC > {self.min_ic_mean_cont}, IR > {self.min_ic_ir_cont}")
        lines.append(f"  事件因子: IC > {self.min_ic_mean_event}, pos_rate > {self.min_pos_rate_event}, count > {self.min_count_event}")
        lines.append(f"  组合Alpha: IC > {self.min_ic_mean_combo}, IR > {self.min_ic_ir_combo}")

        return "\n".join(lines)