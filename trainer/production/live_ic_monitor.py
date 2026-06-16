import json
import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from datetime import date, timedelta
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("live_ic_monitor", "trainhub")


class LiveICMonitor:

    def __init__(self):
        self._record_dir = PathGuard.get_project_root() / "storage" / "live_monitor"
        PathGuard.ensure_dir(self._record_dir)

    def record_prediction(
        self,
        prediction_date: str,
        top20: pl.DataFrame,
        regime_info: Optional[Dict] = None,
    ) -> bool:
        record = {
            "prediction_date": prediction_date,
            "top20_symbols": top20["symbol"].to_list() if "symbol" in top20.columns else [],
            "top20_scores": [round(float(s), 6) for s in top20["score"].to_list()] if "score" in top20.columns else [],
            "regime_info": regime_info or {},
            "realized_returns": {},
            "status": "pending",
        }

        record_path = self._record_dir / f"{prediction_date}.json"
        if record_path.exists():
            existing = json.loads(PathGuard.read_bytes(record_path).decode("utf-8"))
            existing.update({k: v for k, v in record.items() if k != "realized_returns" or v})
            record = existing

        PathGuard.write_bytes(record_path, json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"))
        logger.info(f"  Recorded prediction for {prediction_date}: {len(record['top20_symbols'])} symbols")
        return True

    def update_realized_returns(
        self,
        cs_df: pl.DataFrame,
        horizons: List[int] = None,
    ) -> int:
        if horizons is None:
            horizons = [1, 5, 10]

        if "date" not in cs_df.columns or "symbol" not in cs_df.columns or "close" not in cs_df.columns:
            logger.error("cs_df must have date, symbol, close columns")
            return 0

        price_map = self._build_price_map(cs_df)
        updated = 0

        for record_path in sorted(self._record_dir.glob("*.json")):
            record = json.loads(PathGuard.read_bytes(record_path).decode("utf-8"))
            if record.get("status") == "complete":
                continue

            pred_date_str = record["prediction_date"]
            try:
                pred_date = date.fromisoformat(pred_date_str)
            except ValueError:
                continue

            realized = {}
            all_complete = True

            for symbol in record.get("top20_symbols", []):
                realized[symbol] = {}
                for h in horizons:
                    ret = self._lookup_return(price_map, symbol, pred_date, h)
                    realized[symbol][f"ret_{h}d"] = ret
                    if ret is None:
                        all_complete = False

            record["realized_returns"] = realized
            record["status"] = "complete" if all_complete else "partial"
            PathGuard.write_bytes(record_path, json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"))
            updated += 1

        logger.info(f"  Updated realized returns for {updated} prediction records")
        return updated

    def compute_live_ic(
        self,
        cs_df: pl.DataFrame,
        prediction_score_col: str = "score",
        return_col: str = "excess_return_5d",
        recent_days: int = 60,
    ) -> Dict:
        records = self._load_all_records()
        if not records:
            logger.warning("No prediction records found")
            return {}

        daily_ics = []
        for record in records:
            pred_date = record["prediction_date"]
            symbols = record.get("top20_symbols", [])
            scores = record.get("top20_scores", [])

            if len(symbols) < 5:
                continue

            ret_lookup = {}
            for sym, rets in record.get("realized_returns", {}).items():
                ret_5d = rets.get("ret_5d")
                if ret_5d is not None:
                    ret_lookup[sym] = ret_5d

            if len(ret_lookup) < 5:
                continue

            matched_symbols = [s for s in symbols if s in ret_lookup]
            matched_scores = [scores[symbols.index(s)] for s in matched_symbols]
            matched_returns = [ret_lookup[s] for s in matched_symbols]

            if len(matched_symbols) < 5:
                continue

            score_rank = np.argsort(np.argsort(-np.array(matched_scores)))
            return_rank = np.argsort(np.argsort(-np.array(matched_returns)))
            n = len(score_rank)
            ic = 1 - 6 * np.sum((score_rank - return_rank) ** 2) / (n * (n ** 2 - 1) + 1e-10)
            daily_ics.append({"date": pred_date, "ic": ic, "n_stocks": len(matched_symbols)})

        if not daily_ics:
            return {}

        ic_values = [d["ic"] for d in daily_ics]
        result = {
            "total_days": len(daily_ics),
            "ic_mean": float(np.mean(ic_values)),
            "ic_std": float(np.std(ic_values)),
            "ic_ir": float(np.mean(ic_values) / (np.std(ic_values) + 1e-10)),
            "pos_rate": float(np.mean(np.array(ic_values) > 0)),
            "daily_ics": daily_ics,
        }

        if len(daily_ics) >= 5:
            recent = daily_ics[-min(recent_days, len(daily_ics)):]
            recent_ics = [d["ic"] for d in recent]
            result["recent_ic_mean"] = float(np.mean(recent_ics))
            result["recent_ic_ir"] = float(np.mean(recent_ics) / (np.std(recent_ics) + 1e-10))
            result["recent_pos_rate"] = float(np.mean(np.array(recent_ics) > 0))

        self._log_ic_summary(result)
        return result

    def compute_top20_performance(self) -> Dict:
        records = self._load_all_records()
        if not records:
            return {}

        daily_returns = []
        for record in records:
            rets = record.get("realized_returns", {})
            if not rets:
                continue

            ret_5d_values = [v.get("ret_5d", 0) for v in rets.values() if v.get("ret_5d") is not None]
            if not ret_5d_values:
                continue

            daily_returns.append({
                "date": record["prediction_date"],
                "mean_ret_5d": float(np.mean(ret_5d_values)),
                "median_ret_5d": float(np.median(ret_5d_values)),
                "hit_rate": float(np.mean(np.array(ret_5d_values) > 0)),
                "n_stocks": len(ret_5d_values),
            })

        if not daily_returns:
            return {}

        mean_rets = [d["mean_ret_5d"] for d in daily_returns]
        result = {
            "total_days": len(daily_returns),
            "avg_mean_return": float(np.mean(mean_rets)),
            "avg_hit_rate": float(np.mean([d["hit_rate"] for d in daily_returns])),
            "positive_days": int(sum(1 for r in mean_rets if r > 0)),
            "total_days_count": len(daily_returns),
            "daily_performance": daily_returns,
        }

        logger.info(f"  Top20 Performance: avg_return={result['avg_mean_return']:.4f}, "
                     f"hit_rate={result['avg_hit_rate']:.2f}, "
                     f"positive_days={result['positive_days']}/{result['total_days_count']}")
        return result

    def compute_turnover(self, recent_days: int = 20) -> Dict:
        records = self._load_all_records()
        if len(records) < 2:
            return {"avg_turnover": 0, "recent_avg_turnover": 0, "stable_count": 0}

        turnovers = []
        for i in range(1, len(records)):
            prev_set = set(records[i - 1].get("top20_symbols", []))
            curr_set = set(records[i].get("top20_symbols", []))

            if not prev_set or not curr_set:
                continue

            turnover = 1 - len(prev_set & curr_set) / len(prev_set | curr_set)
            turnovers.append(turnover)

        if not turnovers:
            return {"avg_turnover": 0, "stable_count": 0}

        recent = turnovers[-min(recent_days, len(turnovers)):]
        result = {
            "avg_turnover": float(np.mean(turnovers)),
            "recent_avg_turnover": float(np.mean(recent)),
            "stable_count": int(sum(1 for t in recent if t < 0.3)),
            "total_pairs": len(turnovers),
        }

        logger.info(f"  Turnover: avg={result['avg_turnover']:.2f}, recent={result['recent_avg_turnover']:.2f}")
        return result

    def generate_report(self, cs_df: pl.DataFrame = None) -> str:
        lines = []
        lines.append("=" * 80)
        lines.append("LIVE IC MONITOR REPORT")
        lines.append("=" * 80)

        records = self._load_all_records()
        lines.append(f"\nTotal prediction records: {len(records)}")

        if records:
            pending = sum(1 for r in records if r.get("status") == "pending")
            partial = sum(1 for r in records if r.get("status") == "partial")
            complete = sum(1 for r in records if r.get("status") == "complete")
            lines.append(f"  Pending: {pending}, Partial: {partial}, Complete: {complete}")

        perf = self.compute_top20_performance()
        if perf:
            lines.append(f"\nTop20 Performance ({perf['total_days_count']} days):")
            lines.append(f"  Avg return: {perf['avg_mean_return']:.4f}")
            lines.append(f"  Hit rate:   {perf['avg_hit_rate']:.2f}")
            lines.append(f"  Positive:   {perf['positive_days']}/{perf['total_days_count']}")

        turnover = self.compute_turnover()
        if turnover:
            lines.append(f"\nTurnover:")
            lines.append(f"  Avg:    {turnover['avg_turnover']:.2f}")
            lines.append(f"  Recent: {turnover['recent_avg_turnover']:.2f}")

        if cs_df is not None:
            ic_result = self.compute_live_ic(cs_df)
            if ic_result:
                lines.append(f"\nLive IC ({ic_result['total_days']} days):")
                lines.append(f"  IC mean:  {ic_result['ic_mean']:.4f}")
                lines.append(f"  IC IR:    {ic_result['ic_ir']:.2f}")
                lines.append(f"  Pos rate: {ic_result['pos_rate']:.2f}")
                if "recent_ic_mean" in ic_result:
                    lines.append(f"  Recent IC mean: {ic_result['recent_ic_mean']:.4f}")

        return "\n".join(lines)

    # ================================================================
    # Internal
    # ================================================================

    def _build_price_map(self, cs_df: pl.DataFrame) -> Dict:
        price_map = {}
        for row in cs_df.select(["date", "symbol", "close"]).iter_rows(named=True):
            d = str(row["date"])[:10]
            sym = row["symbol"]
            price_map.setdefault(sym, {})[d] = float(row["close"])
        return price_map

    def _lookup_return(self, price_map: Dict, symbol: str, pred_date: date, horizon: int) -> Optional[float]:
        if symbol not in price_map:
            return None

        dates = sorted(price_map[symbol].keys())
        pred_str = pred_date.isoformat()

        try:
            idx = dates.index(pred_str)
        except ValueError:
            idx = -1
            for i, d in enumerate(dates):
                if d >= pred_str:
                    idx = i
                    break
            if idx < 0:
                return None

        buy_idx = idx
        sell_idx = min(buy_idx + horizon, len(dates) - 1)

        if sell_idx <= buy_idx:
            return None

        buy_price = price_map[symbol].get(dates[buy_idx])
        sell_price = price_map[symbol].get(dates[sell_idx])

        if buy_price is None or sell_price is None or buy_price <= 0:
            return None

        return (sell_price - buy_price) / buy_price

    def _load_all_records(self) -> List[Dict]:
        records = []
        for path in sorted(self._record_dir.glob("*.json")):
            try:
                record = json.loads(PathGuard.read_bytes(path).decode("utf-8"))
                records.append(record)
            except Exception:
                continue
        return records

    def _log_ic_summary(self, result: Dict):
        logger.info(f"\n  Live IC Summary:")
        logger.info(f"    Total days:    {result.get('total_days', 0)}")
        logger.info(f"    IC mean:       {result.get('ic_mean', 0):.4f}")
        logger.info(f"    IC IR:         {result.get('ic_ir', 0):.2f}")
        logger.info(f"    Pos rate:      {result.get('pos_rate', 0):.2f}")
        if "recent_ic_mean" in result:
            logger.info(f"    Recent IC:     {result['recent_ic_mean']:.4f}")
            logger.info(f"    Recent IR:     {result['recent_ic_ir']:.2f}")
            logger.info(f"    Recent pos:    {result['recent_pos_rate']:.2f}")
