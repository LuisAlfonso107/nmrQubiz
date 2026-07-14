"""Configuration for the PFAS identifier.

Centralizes all configurable parameters so they can be
adjusted without modifying business logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class IdentifierConfig:
    """Configuration for the PFAS identification pipeline.

    Attributes:
        data_training_dir: Path to the dataTraining/ directory.
        database_path: Path to the generated pfas_db.json.
        peak_tolerance_ppm: Tolerance for peak matching in ppm.
        peak_min_distance: Minimum distance between peaks (data points).
        integral_weight: Weight of integral comparison in matching (0-1).
        top_n_results: Number of top matches to display.
        exclude_dirs: Directory names to skip during indexing.
    """

    data_training_dir: str = ""
    database_path: str = "pfas_db.json"
    peak_tolerance_ppm: float = 0.3
    peak_min_distance: int = 50
    integral_weight: float = 0.2
    top_n_results: int = 5
    exclude_dirs: List[str] = field(
        default_factory=lambda: ["__MACOSX", ".DS_Store", "ruido"]
    )

    def __post_init__(self):
        if not self.data_training_dir:
            # Default: look for dataTraining/ next to the project
            project_root = Path(__file__).resolve().parents[2]
            self.data_training_dir = str(
                project_root / "dataTraining"
            )
