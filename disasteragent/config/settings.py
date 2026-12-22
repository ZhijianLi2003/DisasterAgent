"""Manage API, model, and path settings for DisasterAgent.

Use the VLM environment variables as defaults. Explicit settings take precedence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


# Root of the disasteragent package
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
# Project root (DisasterAgent/)
PROJECT_ROOT = PACKAGE_ROOT.parent

@dataclass
class Settings:
    """Global DisasterAgent settings."""

    # ---- Project paths ----
    project_root: Path = PROJECT_ROOT
    package_root: Path = PACKAGE_ROOT
    skills_dir: Path = PACKAGE_ROOT / "skills"
    output_dir: Path = PROJECT_ROOT / "output" / "result"


    # ---- Perception tool mode ----
    # Use "offline" for precomputed JSON or "online" for HTTP services defined in toolkit/config.py.
    tool_mode: str = "offline"

    # ---- VLM / LLM ----
    model: str = field(
        default_factory=lambda: os.getenv("VLM_MODEL", "").strip() or "qwen3.5-27b"
    )
    api_key: str = field(default="", repr=False)
    api_base: str = field(
        default_factory=lambda: os.getenv("VLM_BASE_URL", "").strip() or "https://your-endpoint.example/v1"
    )
    temperature: float = 0.0
    top_p: float = 0.1
    enable_thinking: bool = False

    
    def __post_init__(self):
        if self.tool_mode not in ("offline", "online"):
            raise ValueError("tool_mode must be 'offline' or 'online'")
        self.api_key = (self.api_key or "").strip() or os.getenv("DASHSCOPE_API_KEY", "").strip()


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the shared settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
