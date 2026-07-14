"""Interface for peak matching algorithms."""

from abc import ABC, abstractmethod
from typing import List

from pfas_identifier.domain.models import Peak


class PeakMatcher(ABC):
    """Abstract interface for matching query peaks against reference peaks.

    Implementations define different similarity measures:
        - Euclidean distance matcher
        - Relative pattern matcher
        - Machine learning based matcher (future)

    Open/Closed Principle: New matchers implement this interface
    without modifying existing code.
    """

    @abstractmethod
    def match(
        self,
        query_peaks: List[Peak],
        reference_peaks: List[Peak],
    ) -> float:
        """Compute a similarity score between query and reference peaks.

        Args:
            query_peaks: Peaks extracted from the unknown sample.
            reference_peaks: Peaks from a known reference compound.

        Returns:
            Score between 0.0 (no match) and 1.0 (perfect match).
        """
        ...
