"""Load and register DisasterAgent skills.

Each skill has its own directory containing config.yaml and prompt.md.
BaseSkill loads these files, and the registry discovers valid directories
automatically.
"""

from __future__ import annotations

import re
import yaml
from pathlib import Path
from typing import Optional


# ==================== BaseSkill ====================

class BaseSkill:
    """Load a skill's configuration and prompts from its directory."""

    def __init__(self, skill_dir: str | Path):
        self.skill_dir = Path(skill_dir)
        if not self.skill_dir.is_dir():
            raise FileNotFoundError(f"Skill directory does not exist: {self.skill_dir}")

        self._config = self._load_config()
        self.name: str = self._config.get("name", self.skill_dir.name)
        self.description: str = self._config.get("description", "")
        self._prompts = self._load_prompts()

    def _load_config(self) -> dict:
        config_path = self.skill_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config.yaml: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _load_prompts(self) -> dict[str, str]:
        """Split prompt.md into sections at top-level headings (#)."""
        prompt_path = self.skill_dir / "prompt.md"
        if not prompt_path.exists():
            raise FileNotFoundError(f"Missing prompt.md: {prompt_path}")

        with open(prompt_path, "r", encoding="utf-8") as f:
            content = f.read()

        sections: dict[str, str] = {}
        pattern = r'^#\s+(.+)$'
        parts = re.split(pattern, content, flags=re.MULTILINE)

        for i in range(1, len(parts), 2):
            title = parts[i].strip().lower()
            body = parts[i + 1].strip() if i + 1 < len(parts) else ""
            sections[title] = body

        return sections

    def get_prompt(self, stage: str) -> str:
        """Return the prompt for the requested stage."""
        key = stage.strip().lower()
        if key not in self._prompts:
            available = list(self._prompts.keys())
            raise KeyError(
                f"Skill '{self.name}' has no prompt for stage '{stage}'. Available stages: {available}"
            )
        return self._prompts[key]

    def get_prompt_section(self, stage: str, section: str) -> str:
        """Extract a second-level section (##) from a stage prompt."""
        full_prompt = self.get_prompt(stage)
        parts = re.split(r'^##\s+(.+)$', full_prompt, flags=re.MULTILINE)
        target = section.strip().lower()
        for i in range(1, len(parts), 2):
            if parts[i].strip().lower() == target:
                return parts[i + 1].strip() if i + 1 < len(parts) else ""
        return ""

    def get_config(self) -> dict:
        return self._config

    def get_stage_config(self, stage: str) -> dict:
        return self._config.get(stage.strip().lower(), {})

    def __repr__(self) -> str:
        stages = list(self._prompts.keys())
        return f"<Skill name={self.name!r} stages={stages}>"


# ==================== Skill registry ====================

SKILL_REGISTRY: dict[str, BaseSkill] = {}

_SKILLS_DIR = Path(__file__).resolve().parent.parent.parent / "skills"


def _auto_discover():
    """Scan the skills directory and register each valid skill."""
    if not _SKILLS_DIR.exists():
        print(f"[SkillRegistry] Skills directory does not exist: {_SKILLS_DIR}")
        return

    for item in sorted(_SKILLS_DIR.iterdir()):
        if not item.is_dir():
            continue
        if (item / "config.yaml").exists() and (item / "prompt.md").exists():
            try:
                skill = BaseSkill(item)
                SKILL_REGISTRY[skill.name] = skill
            except Exception as e:
                print(f"[SkillRegistry] Failed to load skill '{item.name}': {e}")


def get_skill(name: str) -> BaseSkill:
    """Return a registered skill by name."""
    _ensure_loaded()
    if name not in SKILL_REGISTRY:
        available = list(SKILL_REGISTRY.keys())
        raise KeyError(f"Skill '{name}' is not registered. Available skills: {available}")
    return SKILL_REGISTRY[name]


def list_skills() -> list[dict]:
    """List all registered skills."""
    _ensure_loaded()
    return [
        {"name": s.name, "description": s.description}
        for s in SKILL_REGISTRY.values()
    ]


def _ensure_loaded():
    if not SKILL_REGISTRY:
        _auto_discover()


_auto_discover()
