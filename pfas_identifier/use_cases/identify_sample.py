"""Use case: Identify an unknown 19F-NMR sample against the database.

Orchestrates the following steps:
    1. CsvParser parses the query CSV
    2. PeakDetector extracts peaks from the query
    3. SpectraRepository loads the reference database
    4. PeakMatcher compares query against each reference
    5. Results are sorted by score and returned

Dependency Inversion Principle: This use case depends on abstract
interfaces, not on concrete implementations.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from pfas_identifier.domain.enums import MatchStatus
from pfas_identifier.domain.models import Compound, MatchResult, Peak
from pfas_identifier.ports.peak_detector import PeakDetector
from pfas_identifier.ports.peak_matcher import PeakMatcher
from pfas_identifier.ports.spectra_repository import SpectraRepository

logger = logging.getLogger(__name__)


class IdentifySample:
    """Identify a sample by matching its peaks against the database.

    Attributes:
        repository: Provides access to the reference database.
        detector: Peak detection algorithm.
        matcher: Peak matching algorithm.
        top_n: Number of top results to return.
    """

    def __init__(
        self,
        repository: SpectraRepository,
        detector: PeakDetector,
        matcher: PeakMatcher,
        top_n: int = 5,
        min_score: float = 0.3,
    ):
        self.repository = repository
        self.detector = detector
        self.matcher = matcher
        self.top_n = top_n
        self.min_score = min_score

    def _match_with_status(
        self, query_peaks: List[Peak], reference: Compound
    ) -> MatchResult:
        """Match query peaks against a single reference and assign status.

        Args:
            query_peaks: Peaks from the unknown sample.
            reference: A known compound from the database.

        Returns:
            MatchResult with score and status.
        """
        ref_peaks = reference.reference_spectrum.peaks
        score = self.matcher.match(query_peaks, ref_peaks)

        matched_peaks = self._count_matched(
            query_peaks, ref_peaks
        )

        if score >= 0.7:
            status = MatchStatus.MATCHED
            details = f"High confidence match ({score * 100:.1f}%)"
        elif score >= self.min_score:
            status = MatchStatus.LOW_CONFIDENCE
            details = f"Low confidence match ({score * 100:.1f}%)"
        else:
            status = MatchStatus.NOT_IDENTIFIED
            details = f"Score below threshold ({score * 100:.1f}%)"

        return MatchResult(
            compound=reference,
            score=score,
            matched_peaks=matched_peaks,
            query_peaks=len(query_peaks),
            reference_peaks=len(ref_peaks),
            status=status,
            details=details,
        )

    def _count_matched(
        self,
        query_peaks: List[Peak],
        ref_peaks: List[Peak],
        tolerance: float = 0.3,
    ) -> int:
        """Count how many query peaks have a match in the reference.

        Args:
            query_peaks: Query peaks.
            ref_peaks: Reference peaks.
            tolerance: ppm tolerance for matching.

        Returns:
            Number of matched peaks.
        """
        matched = 0
        used = set()
        for qp in query_peaks:
            for ri, rp in enumerate(ref_peaks):
                if ri in used:
                    continue
                if abs(qp.ppm - rp.ppm) <= tolerance:
                    matched += 1
                    used.add(ri)
                    break
        return matched

    def execute(
        self,
        query_peaks: List[Peak],
        database_path: str,
    ) -> List[MatchResult]:
        """Run the identification pipeline.

        Args:
            query_peaks: Peaks from the unknown sample.
            database_path: Path to the reference database.

        Returns:
            List of MatchResult sorted by score (highest first).
        """
        # Load database
        references = self.repository.load(database_path)

        if not references:
            logger.warning("Reference database is empty")
            return []

        # Match against every reference
        results: List[MatchResult] = []
        for ref in references:
            result = self._match_with_status(query_peaks, ref)
            if result.score >= self.min_score:
                results.append(result)

        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)

        logger.info(
            f"Identification complete: {len(results)} matches "
            f"above threshold out of {len(references)} references"
        )

        return results[: self.top_n]
