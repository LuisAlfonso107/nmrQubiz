"""Interface for reading and writing spectral data and databases."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np

from pfas_identifier.domain.models import Compound, Spectrum


class SpectraRepository(ABC):
    """Abstract interface for persistence of reference spectra.

    Implementations can use JSON files, SQLite, or other backends.

    Dependency Inversion Principle: Use cases depend on this
    interface, not on concrete storage implementations.
    """

    @abstractmethod
    def save(self, compounds: List[Compound], path: str) -> None:
        """Persist a list of reference compounds.

        Args:
            compounds: List of Compound objects to save.
            path: Destination path for the database.
        """
        ...

    @abstractmethod
    def load(self, path: str) -> List[Compound]:
        """Load reference compounds from storage.

        Args:
            path: Source path of the database.

        Returns:
            List of Compound objects.
        """
        ...


class CsvParser(ABC):
    """Abstract interface for parsing NMR CSV files.

    Different CSV formats can be supported by implementing
    this interface.
    """

    @abstractmethod
    def parse(self, file_path: str) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
        """Parse a CSV file and return spectral data.

        Args:
            file_path: Path to the CSV file.

        Returns:
            Tuple of (ppm_array, intensity_array, optional_smiles).
        """
        ...
