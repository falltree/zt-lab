"""Species Archive - 物种库存储层。

按物种分区存储Alpha Genome:
storage/alpha_species/
    trend_follower/
        champion.json
        challengers/
            g_xxx.json
        retired/
        meta.json
    mean_reverter/
    ...

生态生命周期:
- Extinction: champion sharpe < threshold → 灭绝
- Rebirth: 灭绝后重新进化
- Alpha Age: 超过max_age_days → 自动降权
- Crowding Death: IC持续为负 → 自动衰减
"""
import json
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from pathlib import Path

from core.path_guard import PathGuard
from core.logger import Logger
from trainer.ecology.evolution.genome.schema import Genome
from trainer.ecology.evolution.genome.serializer import GenomeSerializer
from trainer.ecology.species.species_config import SpeciesConfig, SPECIES_REGISTRY

logger = Logger.get_logger("species_archive", "trainhub")


def _simple_mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


class SpeciesArchive:
    """物种库 - 按物种分区存储Alpha"""

    BASE_DIR = "alpha_species"

    @classmethod
    def _get_species_dir(cls, species_id: str) -> Path:
        return PathGuard.get_project_root() / "storage" / cls.BASE_DIR / species_id

    @classmethod
    def _get_champion_path(cls, species_id: str) -> Path:
        return cls._get_species_dir(species_id) / "champion.json"

    @classmethod
    def _get_challengers_dir(cls, species_id: str) -> Path:
        return cls._get_species_dir(species_id) / "challengers"

    @classmethod
    def _get_meta_path(cls, species_id: str) -> Path:
        return cls._get_species_dir(species_id) / "meta.json"

    @classmethod
    def save_champion(cls, species_id: str, genome: Genome) -> None:
        path = cls._get_champion_path(species_id)
        PathGuard.ensure_dir(path.parent)
        GenomeSerializer.save(genome, path)
        cls._update_meta(species_id, genome)
        logger.info(f"Species [{species_id}] champion saved: {genome.genome_id} "
                    f"(fitness={genome.fitness_score:.4f})")

    @classmethod
    def save_challenger(cls, species_id: str, genome: Genome) -> None:
        chall_dir = cls._get_challengers_dir(species_id)
        PathGuard.ensure_dir(chall_dir)
        path = chall_dir / f"{genome.genome_id}.json"
        GenomeSerializer.save(genome, path)
        logger.info(f"Species [{species_id}] challenger saved: {genome.genome_id}")

    @classmethod
    def load_champion(cls, species_id: str) -> Optional[Genome]:
        path = cls._get_champion_path(species_id)
        if not path.exists():
            return None
        try:
            return GenomeSerializer.load(path)
        except Exception as e:
            logger.warning(f"Failed to load species [{species_id}] champion: {e}")
            return None

    @classmethod
    def load_challengers(cls, species_id: str) -> List[Genome]:
        chall_dir = cls._get_challengers_dir(species_id)
        if not chall_dir.exists():
            return []
        genomes = []
        for f in sorted(chall_dir.glob("*.json")):
            try:
                genomes.append(GenomeSerializer.load(f))
            except Exception:
                continue
        genomes.sort(key=lambda g: g.fitness_score, reverse=True)
        return genomes[:10]

    @classmethod
    def load_all_champions(cls) -> Dict[str, Genome]:
        champions = {}
        for species_id in SPECIES_REGISTRY:
            champion = cls.load_champion(species_id)
            if champion is not None:
                champions[species_id] = champion
        return champions

    @classmethod
    def load_elites(cls, species_id: str, max_count: int = 5) -> List[Genome]:
        elites = []
        champion = cls.load_champion(species_id)
        if champion is not None:
            elites.append(champion)
        challengers = cls.load_challengers(species_id)
        for c in challengers:
            if len(elites) >= max_count:
                break
            if c.genome_id not in [e.genome_id for e in elites]:
                elites.append(c)
        return elites[:max_count]

    @classmethod
    def retire_champion(cls, species_id: str) -> None:
        champion = cls.load_champion(species_id)
        if champion is None:
            return
        retired_dir = cls._get_species_dir(species_id) / "retired"
        PathGuard.ensure_dir(retired_dir)
        retired_path = retired_dir / f"{champion.genome_id}.json"
        GenomeSerializer.save(champion, retired_path)
        champion_path = cls._get_champion_path(species_id)
        if champion_path.exists():
            champion_path.unlink()
        logger.info(f"Species [{species_id}] champion retired: {champion.genome_id}")

    @classmethod
    def promote_challenger(cls, species_id: str, genome_id: str = None) -> bool:
        if genome_id:
            challengers = cls.load_challengers(species_id)
            target = None
            for c in challengers:
                if c.genome_id == genome_id:
                    target = c
                    break
            if target is None:
                logger.warning(f"Challenger {genome_id} not found in species [{species_id}]")
                return False
        else:
            challengers = cls.load_challengers(species_id)
            if not challengers:
                logger.warning(f"No challengers in species [{species_id}]")
                return False
            target = max(challengers, key=lambda g: g.fitness_score)

        cls.retire_champion(species_id)
        cls.save_champion(species_id, target)

        chall_path = cls._get_challengers_dir(species_id) / f"{target.genome_id}.json"
        if chall_path.exists():
            chall_path.unlink()

        logger.info(f"Species [{species_id}] promoted: {target.genome_id}")
        return True

    @classmethod
    def _update_meta(cls, species_id: str, genome: Genome) -> None:
        meta_path = cls._get_meta_path(species_id)
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(PathGuard.read_bytes(meta_path).decode("utf-8"))
            except Exception:
                pass
        meta["species_id"] = species_id
        meta["champion_id"] = genome.genome_id
        meta["champion_fitness"] = genome.fitness_score
        meta["last_updated"] = genome.created_at
        meta["updated_at"] = datetime.now().isoformat()
        if "born_at" not in meta:
            meta["born_at"] = datetime.now().isoformat()
        if "n_extinctions" not in meta:
            meta["n_extinctions"] = 0
        if "n_rebirths" not in meta:
            meta["n_rebirths"] = 0
        PathGuard.write_bytes(meta_path, json.dumps(meta, indent=2).encode("utf-8"))

    @classmethod
    def _load_meta(cls, species_id: str) -> Dict:
        meta_path = cls._get_meta_path(species_id)
        if not meta_path.exists():
            return {}
        try:
            return json.loads(PathGuard.read_bytes(meta_path).decode("utf-8"))
        except Exception:
            return {}

    @classmethod
    def get_champion_age_days(cls, species_id: str) -> int:
        meta = cls._load_meta(species_id)
        born_at = meta.get("born_at")
        if not born_at:
            return 0
        try:
            born = datetime.fromisoformat(born_at)
            return (datetime.now() - born).days
        except Exception:
            return 0

    @classmethod
    def get_age_decay(cls, species_id: str) -> float:
        cfg = SPECIES_REGISTRY.get(species_id)
        if cfg is None:
            return 1.0
        age_days = cls.get_champion_age_days(species_id)
        max_age = cfg.max_age_days
        if age_days <= max_age * 0.5:
            return 1.0
        if age_days >= max_age:
            return 0.5
        decay = 1.0 - 0.5 * (age_days - max_age * 0.5) / (max_age * 0.5)
        return max(0.5, decay)

    @classmethod
    def check_extinction(cls, species_id: str, champion_sharpe: float = None) -> bool:
        cfg = SPECIES_REGISTRY.get(species_id)
        if cfg is None:
            return False
        if champion_sharpe is not None and champion_sharpe < cfg.extinction_sharpe:
            return True
        age_decay = cls.get_age_decay(species_id)
        if age_decay <= 0.5:
            return True
        return False

    @classmethod
    def extinct(cls, species_id: str) -> bool:
        champion = cls.load_champion(species_id)
        if champion is None:
            return False
        cls.retire_champion(species_id)
        meta = cls._load_meta(species_id)
        meta["n_extinctions"] = meta.get("n_extinctions", 0) + 1
        meta["extinct_at"] = datetime.now().isoformat()
        meta_path = cls._get_meta_path(species_id)
        PathGuard.write_bytes(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        logger.info(f"Species [{species_id}] EXTINCT (total extinctions: {meta['n_extinctions']})")
        return True

    @classmethod
    def rebirth(cls, species_id: str) -> bool:
        meta = cls._load_meta(species_id)
        meta["n_rebirths"] = meta.get("n_rebirths", 0) + 1
        meta["born_at"] = datetime.now().isoformat()
        meta["reborn_at"] = datetime.now().isoformat()
        meta_path = cls._get_meta_path(species_id)
        PathGuard.ensure_dir(meta_path.parent)
        PathGuard.write_bytes(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        logger.info(f"Species [{species_id}] REBORN (total rebirths: {meta['n_rebirths']})")
        return True

    @classmethod
    def get_species_status(cls) -> List[Dict]:
        statuses = []
        for species_id, config in SPECIES_REGISTRY.items():
            champion = cls.load_champion(species_id)
            challengers = cls.load_challengers(species_id)
            meta = cls._load_meta(species_id)
            last_updated = meta.get("updated_at")
            age_days = cls.get_champion_age_days(species_id)
            age_decay = cls.get_age_decay(species_id)
            n_extinctions = meta.get("n_extinctions", 0)
            n_rebirths = meta.get("n_rebirths", 0)

            statuses.append({
                "species_id": species_id,
                "display_name": config.display_name,
                "description": config.description,
                "layer": config.layer,
                "has_champion": champion is not None,
                "champion_id": champion.genome_id if champion else None,
                "champion_fitness": champion.fitness_score if champion else None,
                "n_challengers": len(challengers),
                "regime_affinity": config.regime_affinity,
                "last_updated": last_updated,
                "age_days": age_days,
                "age_decay": round(age_decay, 2),
                "max_age_days": config.max_age_days,
                "n_extinctions": n_extinctions,
                "n_rebirths": n_rebirths,
                "evo_pop_size": config.evo_pop_size,
                "evo_generations": config.evo_generations,
                "early_stop_patience": config.early_stop_patience,
            })
        return statuses

    @classmethod
    def cleanup_challengers(cls, species_id: str, keep: int = 5) -> int:
        chall_dir = cls._get_challengers_dir(species_id)
        if not chall_dir.exists():
            return 0
        challengers = cls.load_challengers(species_id)
        if len(challengers) <= keep:
            return 0
        to_remove = challengers[keep:]
        removed = 0
        for g in to_remove:
            path = chall_dir / f"{g.genome_id}.json"
            if path.exists():
                path.unlink()
                removed += 1
        logger.info(f"Species [{species_id}] cleaned {removed} challengers, kept {keep}")
        return removed

    @classmethod
    def lifecycle_check(cls) -> Dict[str, str]:
        """对所有物种执行生命周期检查。

        Returns:
            {species_id: "alive"|"extinct"|"aged"}
        """
        results = {}
        for species_id, cfg in SPECIES_REGISTRY.items():
            champion = cls.load_champion(species_id)
            if champion is None:
                results[species_id] = "empty"
                continue

            champion_sharpe = champion.fitness_details.get("sharpe", 0.0) if champion.fitness_details else 0.0

            if cls.check_extinction(species_id, champion_sharpe):
                cls.extinct(species_id)
                results[species_id] = "extinct"
            elif cls.get_age_decay(species_id) < 1.0:
                results[species_id] = "aged"
            else:
                results[species_id] = "alive"

        return results

    @classmethod
    def reset_all(cls) -> Dict:
        """重置所有物种数据。

        清除所有champion文件、elite文件、hall_of_fame，
        删除演化状态文件。返回移除的文件数量。

        Returns:
            {"status": "ok", "files_removed": int}
        """
        files_removed = 0
        base_dir = PathGuard.get_project_root() / "storage" / cls.BASE_DIR

        if not base_dir.exists():
            logger.info("SpeciesArchive.reset_all(): 无物种目录，跳过")
            return {"status": "ok", "files_removed": 0}

        for species_dir in base_dir.iterdir():
            if not species_dir.is_dir():
                continue

            champion_path = species_dir / "champion.json"
            if champion_path.exists():
                champion_path.unlink()
                files_removed += 1

            challengers_dir = species_dir / "challengers"
            if challengers_dir.exists():
                for f in challengers_dir.glob("*.json"):
                    f.unlink()
                    files_removed += 1

            retired_dir = species_dir / "retired"
            if retired_dir.exists():
                for f in retired_dir.glob("*.json"):
                    f.unlink()
                    files_removed += 1

        hall_of_fame_dir = PathGuard.get_project_root() / "storage" / "evolution" / "hall_of_fame"
        if hall_of_fame_dir.exists():
            for f in hall_of_fame_dir.glob("*.json"):
                f.unlink()
                files_removed += 1

        evo_state_dir = PathGuard.get_project_root() / "storage" / "evolution"
        if evo_state_dir.exists():
            for f in evo_state_dir.glob("state_*.json"):
                f.unlink()
                files_removed += 1

        logger.info(f"SpeciesArchive.reset_all(): 移除 {files_removed} 个文件")
        return {"status": "ok", "files_removed": files_removed}

    @classmethod
    def check_diversity(cls) -> Dict:
        """检查物种多样性，防止单物种dominant导致生态退化。

        Returns:
            {
                "diversity_score": 0-1 (1=完全多样),
                "dominant_species": species_id or None,
                "factor_overlap": float (0-1, 越低越多样),
                "recommendations": [str]
            }
        """
        champions = cls.load_all_champions()
        if len(champions) < 2:
            return {
                "diversity_score": 0.0,
                "dominant_species": None,
                "factor_overlap": 0.0,
                "recommendations": ["需要至少2个物种冠军才能评估多样性"],
            }

        fitness_scores = {sid: g.fitness_score for sid, g in champions.items()}
        total_fitness = sum(fitness_scores.values()) + 1e-8
        max_share = max(f / total_fitness for f in fitness_scores.values())

        dominant_sid = max(fitness_scores, key=fitness_scores.get) if fitness_scores else None
        dominant_share = max_share

        all_factor_sets = {}
        for sid, genome in champions.items():
            enabled = frozenset(n for n, g in genome.factor_genome.factors.items() if g.enabled)
            all_factor_sets[sid] = enabled

        overlaps = []
        sid_list = list(all_factor_sets.keys())
        for i in range(len(sid_list)):
            for j in range(i + 1, len(sid_list)):
                s1 = all_factor_sets[sid_list[i]]
                s2 = all_factor_sets[sid_list[j]]
                if s1 and s2:
                    overlap = len(s1 & s2) / max(len(s1 | s2), 1)
                    overlaps.append(overlap)
        avg_overlap = float(_simple_mean(overlaps)) if overlaps else 0.0

        diversity_score = 1.0 - dominant_share * 0.5 - avg_overlap * 0.3
        diversity_score = max(0.0, min(1.0, diversity_score))

        recommendations = []
        if dominant_share > 0.5:
            recommendations.append(
                f"物种{dominant_sid}占据{dominant_share:.0%}fitness份额，"
                f"建议增强其他物种进化"
            )
        if avg_overlap > 0.7:
            recommendations.append(
                f"因子重叠度{avg_overlap:.0%}过高，建议增加因子多样性"
            )
        if diversity_score < 0.3:
            recommendations.append("生态多样性不足，建议运行species run-all重新进化")

        return {
            "diversity_score": round(diversity_score, 3),
            "dominant_species": dominant_sid,
            "dominant_share": round(dominant_share, 3),
            "factor_overlap": round(avg_overlap, 3),
            "recommendations": recommendations,
        }
