"""Concrete implementation of CsvParser for 19F-NMR CSV files.

Handles the two observed formats:
    1. Pure spectral data (two tab-separated columns: ppm, intensity)
    2. Spectral data with a SMILES string on line 1

The parser auto-detects which format is being used by checking
whether the first line contains non-numeric content.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from pfas_identifier.ports.spectra_repository import CsvParser as CsvParserInterface

logger = logging.getLogger(__name__)


class NineteenFNmrCsvParser(CsvParserInterface):
    """Parser for 19F-NMR CSV files in tab-separated format.

    Detects SMILES line automatically. Handles large files
    efficiently with numpy.
    """

    def __init__(self, encoding: str = "utf-8", max_lines: Optional[int] = None):
        self.encoding = encoding
        self.max_lines = max_lines

    def _has_smiles_header(self, first_line: str) -> bool:
        """Detect if the first line is a SMILES string instead of spectral data.

        SMILES lines contain letters and parentheses; spectral lines start with
        a number (possibly negative).
        """
        stripped = first_line.strip()
        if not stripped:
            return False
        first_char = stripped[0]
        # Spectral lines start with a digit or minus sign
        # SMILES lines start with a letter (C, N, O, F, etc.)
        return first_char.isalpha()

    def _read_raw_lines(self, file_path: str) -> Tuple[Optional[str], int]:
        """Read the file and determine if there's a SMILES header.

        Returns:
            Tuple of (smiles_string_or_None, skip_rows).
        """
        with open(file_path, "r", encoding=self.encoding) as f:
            first_line = f.readline()
            if not first_line:
                return None, 0

            if self._has_smiles_header(first_line):
                smiles = first_line.strip()
                logger.debug(f"Detected SMILES header: {smiles}")
                return smiles, 1

        return None, 0

    def parse(
        self, file_path: str
    ) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
        """Parse a 19F-NMR CSV file.

        Args:
            file_path: Path to the CSV file.

        Returns:
            Tuple of (ppm_array, intensity_array, smiles_or_None).
        """
        smiles, skip_rows = self._read_raw_lines(file_path)

        data = np.loadtxt(
            file_path,
            skiprows=skip_rows,
            delimiter="\t",
            dtype=np.float64,
            usecols=[0, 1],
        )

        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(
                f"Expected tab-separated 2-column data, got shape {data.shape}"
            )

        ppm = data[:, 0]
        intensity = data[:, 1]

        if self.max_lines is not None and len(ppm) > self.max_lines:
            logger.warning(
                f"File has {len(ppm)} points, truncating to {self.max_lines}"
            )
            ppm = ppm[:self.max_lines]
            intensity = intensity[:self.max_lines]

        logger.debug(
            f"Parsed {file_path}: {len(ppm)} points, "
            f"ppm range [{ppm.min():.2f}, {ppm.max():.2f}], "
            f"SMILES={'yes' if smiles else 'no'}"
        )

        return ppm, intensity, smiles
