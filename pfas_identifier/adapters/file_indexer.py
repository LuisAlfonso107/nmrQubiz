"""Indexes PFAS CSV files from a directory tree.

Scans the dataTraining/ directory structure and extracts:
    - Compound name from the filename (without extension and suffixes like _2, _3)
    - Category from the parent folder name
    - Full path to the CSV file

Single Responsibility: Only responsible for discovering and cataloging
CSV files in the dataset directory.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileEntry:
    """A discovered CSV file with its metadata.

    Attributes:
        path: Absolute path to the CSV file.
        compound_name: Base name of the compound (suffixes like _2, _3 removed).
        category: Parent folder name (e.g. 'Acids', 'Sulfurs').
        filename: Original filename.
    """

    path: str
    compound_name: str
    category: str
    filename: str


class FileIndexer:
    """Scans a directory tree for 19F-NMR CSV files.

    Attributes:
        root_dir: Root directory to scan (e.g. dataTraining/).
        exclude_dirs: Directory names to skip.
        compound_suffix_pattern: Regex pattern for grouping suffixes like _2, _3.
    """

    def __init__(
        self,
        root_dir: str,
        exclude_dirs: List[str] = None,
    ):
        self.root_dir = os.path.abspath(root_dir)
        self.exclude_dirs = exclude_dirs or []

    def _extract_compound_name(self, filename: str) -> str:
        """Extract the base compound name from a filename.

        Handles patterns like:
            - PFOA.csv → PFOA
            - PFOA_2.csv → PFOA
            - PFOS_K+.csv → PFOS_K+
            - 1H,1H,2H,2H-PFOS.csv → 1H_1H_2H_2H-PFOS
        """
        name = filename
        if name.lower().endswith(".csv"):
            name = name[:-4]

        # Remove trailing _N suffixes (replicate number)
        name = re.sub(r"_[0-9]+$", "", name)

        return name

    def _is_excluded(self, dirname: str) -> bool:
        """Check if a directory should be excluded."""
        basename = os.path.basename(dirname)
        return basename in self.exclude_dirs or basename.startswith("__")

    def index(self) -> Dict[str, List[FileEntry]]:
        """Scan the root directory and index all CSV files.

        Returns:
            Dictionary mapping compound_name → list of FileEntry objects,
            grouped so that multiple replicates of the same compound
            are collected together.
        """
        compounds: Dict[str, List[FileEntry]] = {}

        if not os.path.isdir(self.root_dir):
            logger.warning(f"Root directory not found: {self.root_dir}")
            return compounds

        for entry in os.scandir(self.root_dir):
            if not entry.is_dir() or self._is_excluded(entry.name):
                continue

            category = entry.name
            category_path = entry.path

            logger.debug(f"Scanning category: {category}")

            for file_entry in os.scandir(category_path):
                if not file_entry.name.lower().endswith(".csv"):
                    continue

                compound_name = self._extract_compound_name(file_entry.name)
                fe = FileEntry(
                    path=os.path.abspath(file_entry.path),
                    compound_name=compound_name,
                    category=category,
                    filename=file_entry.name,
                )

                if compound_name not in compounds:
                    compounds[compound_name] = []
                compounds[compound_name].append(fe)

        logger.info(
            f"Indexed {sum(len(v) for v in compounds.values())} files "
            f"across {len(compounds)} unique compounds "
            f"from {self.root_dir}"
        )

        return compounds
