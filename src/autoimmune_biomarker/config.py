from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class ProjectConfig:
    target_column: str = "Diagnosis"
    random_state: int = 42
    test_size: float = 0.2
    id_columns: tuple[str, ...] = ("Patient_ID", "patient_id", "id", "ID")


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data
