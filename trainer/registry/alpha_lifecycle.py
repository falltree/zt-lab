import json
from datetime import date
from typing import Dict, List, Optional
from pathlib import Path
from core.logger import Logger
from core.path_guard import PathGuard

logger = Logger.get_logger("alpha_lifecycle", "trainhub")

ALPHA_STATES = [
    "research",
    "candidate",
    "validated",
    "production",
    "decaying",
    "retired",
]

TRANSITION_RULES = {
    "research": ["candidate"],
    "candidate": ["validated", "research"],
    "validated": ["production", "candidate", "retired"],
    "production": ["decaying", "validated"],
    "decaying": ["production", "retired"],
    "retired": ["research"],
}


class AlphaLifecycleManager:
    def __init__(self):
        self.alphas = {}
        self._load_state()

    def register_alpha(
        self,
        name: str,
        family: str = "unknown",
        description: str = "",
        feature_cols: Optional[List[str]] = None,
    ):
        if name in self.alphas:
            logger.warning(f"Alpha '{name}' already registered")
            return

        self.alphas[name] = {
            "name": name,
            "family": family,
            "description": description,
            "feature_cols": feature_cols or [],
            "state": "research",
            "created_at": date.today().isoformat(),
            "updated_at": date.today().isoformat(),
            "validation_results": {},
            "production_since": None,
            "decay_start": None,
            "metrics": {},
        }
        logger.info(f"Registered new alpha: {name} (family={family})")
        self._save_state()

    def transition(self, alpha_name: str, new_state: str) -> bool:
        if alpha_name not in self.alphas:
            logger.error(f"Alpha '{alpha_name}' not found")
            return False

        current_state = self.alphas[alpha_name]["state"]
        
        if new_state not in ALPHA_STATES:
            logger.error(f"Invalid state: {new_state}")
            return False

        if new_state not in TRANSITION_RULES.get(current_state, []):
            logger.error(f"Cannot transition from '{current_state}' to '{new_state}'")
            return False

        self.alphas[alpha_name]["state"] = new_state
        self.alphas[alpha_name]["updated_at"] = date.today().isoformat()

        if new_state == "production":
            self.alphas[alpha_name]["production_since"] = date.today().isoformat()
            self.alphas[alpha_name]["decay_start"] = None
        elif new_state == "decaying":
            self.alphas[alpha_name]["decay_start"] = date.today().isoformat()
        elif new_state == "retired":
            self.alphas[alpha_name]["production_since"] = None
            self.alphas[alpha_name]["decay_start"] = None

        logger.info(f"Alpha '{alpha_name}' transitioned: {current_state} → {new_state}")
        self._save_state()
        return True

    def validate_alpha(
        self,
        alpha_name: str,
        ic_results: Dict,
        survival_results: Dict = None,
        leakage_results: Dict = None,
    ):
        if alpha_name not in self.alphas:
            logger.error(f"Alpha '{alpha_name}' not found")
            return

        validation = {
            "validation_date": date.today().isoformat(),
            "ic_results": ic_results,
            "survival_results": survival_results,
            "leakage_results": leakage_results,
            "is_validated": self._is_validated(ic_results, survival_results, leakage_results),
        }

        self.alphas[alpha_name]["validation_results"] = validation
        self.alphas[alpha_name]["updated_at"] = date.today().isoformat()

        if validation["is_validated"]:
            self.transition(alpha_name, "validated")

        self._save_state()

    def update_metrics(self, alpha_name: str, metrics: Dict):
        if alpha_name not in self.alphas:
            logger.error(f"Alpha '{alpha_name}' not found")
            return

        self.alphas[alpha_name]["metrics"].update(metrics)
        self.alphas[alpha_name]["updated_at"] = date.today().isoformat()

        self._check_decay(alpha_name)
        self._save_state()

    def _check_decay(self, alpha_name: str):
        alpha = self.alphas[alpha_name]
        if alpha["state"] != "production":
            return

        metrics = alpha["metrics"]
        rolling_ic = metrics.get("rolling_ic", {}).get("recent_ic", 0)
        consecutive_days = metrics.get("rolling_ic", {}).get("consecutive_days", 0)

        if rolling_ic < -0.005 and consecutive_days >= 30:
            logger.warning(f"Alpha '{alpha_name}' showing decay, transitioning to decaying state")
            self.transition(alpha_name, "decaying")

    def get_production_alphas(self) -> List[str]:
        return [name for name, alpha in self.alphas.items() if alpha["state"] == "production"]

    def get_validated_alphas(self) -> List[str]:
        return [name for name, alpha in self.alphas.items() if alpha["state"] in ["validated", "production"]]

    def get_alphas_by_state(self, state: str) -> List[str]:
        if state not in ALPHA_STATES:
            return []
        return [name for name, alpha in self.alphas.items() if alpha["state"] == state]

    def get_alpha_info(self, alpha_name: str) -> Optional[Dict]:
        return self.alphas.get(alpha_name)

    def list_alphas(self) -> Dict[str, Dict]:
        return dict(self.alphas)

    def auto_retire_decaying(self, min_decay_days: int = 60) -> List[str]:
        retired = []
        today = date.today()

        for name, alpha in self.alphas.items():
            if alpha["state"] == "decaying" and alpha["decay_start"]:
                decay_start = date.fromisoformat(alpha["decay_start"])
                decay_days = (today - decay_start).days
                if decay_days >= min_decay_days:
                    self.transition(name, "retired")
                    retired.append(name)

        if retired:
            logger.info(f"Auto-retired {len(retired)} decaying alphas: {retired}")
        return retired

    def suggest_replacements(self, decaying_alpha: str, top_n: int = 3) -> List[str]:
        if decaying_alpha not in self.alphas:
            return []

        decaying_family = self.alphas[decaying_alpha]["family"]

        candidates = []
        for name, alpha in self.alphas.items():
            if name == decaying_alpha:
                continue
            if alpha["state"] != "validated":
                continue
            if alpha["family"] == decaying_family:
                ic_mean = alpha["validation_results"].get("ic_results", {}).get("ic_mean", 0)
                candidates.append((name, ic_mean))

        candidates.sort(key=lambda x: -x[1])
        return [name for name, _ in candidates[:top_n]]

    def generate_lifecycle_report(self) -> Dict:
        state_counts = {state: 0 for state in ALPHA_STATES}
        family_counts = {}

        for alpha in self.alphas.values():
            state_counts[alpha["state"]] += 1
            family_counts[alpha["family"]] = family_counts.get(alpha["family"], 0) + 1

        production_ages = []
        for alpha in self.alphas.values():
            if alpha["production_since"]:
                age_days = (date.today() - date.fromisoformat(alpha["production_since"])).days
                production_ages.append(age_days)

        return {
            "total_alphas": len(self.alphas),
            "state_counts": state_counts,
            "family_counts": family_counts,
            "avg_production_days": sum(production_ages) / len(production_ages) if production_ages else 0,
            "decaying_count": state_counts["decaying"],
            "production_count": state_counts["production"],
        }

    def _is_validated(self, ic_results: Dict, survival_results: Dict, leakage_results: Dict) -> bool:
        ic_mean = ic_results.get("ic_mean", 0)
        ic_ir = ic_results.get("ic_ir", 0)
        is_significant = ic_results.get("is_significant", False)

        survival_score = survival_results.get("survival_score", 0) if survival_results else 0.5
        monthly_pos = survival_results.get("monthly_positive_rate", 0) if survival_results else 0.6

        has_leakage = False
        if leakage_results:
            for issues in leakage_results.values():
                if issues:
                    has_leakage = True
                    break

        return (
            is_significant
            and ic_mean >= 0.01
            and ic_ir >= 0.3
            and survival_score >= 0.45
            and monthly_pos >= 0.6
            and not has_leakage
        )

    def _load_state(self):
        state_path = PathGuard.get_project_root() / "storage" / "meta" / "alpha_lifecycle.json"
        if state_path.exists():
            try:
                data = json.loads(PathGuard.read_bytes(state_path).decode("utf-8"))
                self.alphas = data
                logger.info(f"Loaded {len(self.alphas)} alphas from lifecycle store")
            except Exception as e:
                logger.error(f"Failed to load alpha lifecycle state: {e}")
                self.alphas = {}

    def _save_state(self):
        state_path = PathGuard.get_project_root() / "storage" / "meta" / "alpha_lifecycle.json"
        PathGuard.ensure_dir(state_path.parent)
        PathGuard.write_bytes(state_path, json.dumps(self.alphas, indent=2).encode("utf-8"))