"""Interface for peak detection algorithms."""

from abc import ABC, abstractmethod
from typing import List
import numpy as np

from pfas_identifier.domain.models import Peak


class PeakDetector(ABC):
    """Abstract interface for detecting peaks in NMR spectra.

    Implementations must provide a `detect` method that takes
    arrays of ppm and intensity values and returns a list of peaks.

    Open/Closed Principle: New detection algorithms implement this
    interface without modifying existing code.
    """

    @abstractmethod
    def detect(
        self,
        ppm: np.ndarray,
        intensity: np.ndarray,
    ) -> List[Peak]:
        """Detect peaks from spectral data.

        Args:
            ppm: Array of chemical shift values.
            intensity: Array of intensity values.

        Returns:
            List of detected Peak objects.
        """
        ...
