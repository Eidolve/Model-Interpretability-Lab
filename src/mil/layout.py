"""Where the environment's resources live inside a persistent research space."""

import os
from pathlib import Path

AREAS = {
    "software": "software/mil",
    "skills": "skills",
    "knowledge": "knowledge/mil",
    "workflows": "workflows/mil",
    "prompts": "prompts/mil",
    "databases": "databases/mil",
    "models": "models/mil",
    "cache": "cache/mil",
    "plugins": "plugins/mil",
}


class Layout:
    """Resource areas under ``<space>/System`` (an existing lowercase ``system`` is kept)."""

    def __init__(self, space=None, areas=None):
        self.space = Path(space or os.environ.get("MIL_RESEARCH_SPACE", "~/.mil")).expanduser().resolve()
        system = self.space / "System"
        if not system.exists() and (self.space / "system").is_dir():
            system = self.space / "system"
        self.system = system
        unknown = set(areas or {}) - set(AREAS)
        if unknown:
            raise ValueError("Unknown resource areas: " + ", ".join(sorted(unknown)))
        self.areas = {}
        for name, suffix in AREAS.items():
            value = (areas or {}).get(name)
            path = Path(value).expanduser() if value else system / suffix
            self.areas[name] = (path if path.is_absolute() else self.space / path).resolve()

    def __getitem__(self, area):
        return self.areas[area]

    def describe(self):
        return {name: str(path) for name, path in self.areas.items()}
