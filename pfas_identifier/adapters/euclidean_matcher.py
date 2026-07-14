"""Peak matching using Euclidean distance with tolerance.

Algorithm:
    1. For each peak in the query, find the closest peak in the reference
       within a tolerance window (default ±0.3 ppm for 19F-NMR).
    2. Score is based on:
       - Fraction of matched peaks
       - Mean distance of matched peaks (closer = better)
       - Penalty for mismatched count difference

Single Responsibility: Only responsible for computing similarity
between two peak lists using Euclidean distance.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from pfas_identifier.domain.models import Peak
from pfas_identifier.ports.peak_matcher import PeakMatcher

logger = logging.getLogger(__name__)


class EuclideanPeakMatcher(PeakMatcher):
    """Matches peaks by minimum Euclidean distance in ppm space.

    Attributes:
        tolerance_ppm: Maximum allowed difference in ppm for a match.
        integral_weight: Weight of integral similarity in the score (0 to 1).
            When 0, only ppm position matters.
        min_peak_fraction: Minimum fraction of query peaks that must match
            to consider a result valid.
    """

    def __init__(
        self,
        tolerance_ppm: float = 0.3,
        integral_weight: float = 0.2,
        min_peak_fraction: float = 0.3,
    ):
        self.tolerance_ppm = tolerance_ppm
        self.integral_weight = integral_weight
        self.min_peak_fraction = min_peak_fraction

    def match(
        self,
        query_peaks: List[Peak],
        reference_peaks: List[Peak],
    ) -> float:
        """Compute similarity score between query and reference peaks.

        Args:
            query_peaks: Peaks from the unknown sample.
            reference_peaks: Peaks from a known reference compound.

        Returns:
            Score between 0.0 and 1.0.
        """
        if not query_peaks or not reference_peaks:
            return 0.0

        query_ppm = np.array([p.ppm for p in query_peaks])
        ref_ppm = np.array([p.ppm for p in reference_peaks])

        query_integrals = np.array([p.integral for p in query_peaks])
        ref_integrals = np.array([p.integral for p in reference_peaks])

        # Normalize integrals to relative proportions
        if query_integrals.sum() > 0:
            query_integrals = query_integrals / query_integrals.sum()
        if ref_integrals.sum() > 0:
            ref_integrals = ref_integrals / ref_integrals.sum()

        # For each query peak, find nearest reference peak
        matched_pairs = []
        used_ref_indices = set()

        for qi, q_ppm in enumerate(query_ppm):
            distances = np.abs(ref_ppm - q_ppm)
            # Exclude already-used reference peaks
            for used in used_ref_indices:
                distances[used] = np.inf

            nearest_idx = int(np.argmin(distances))
            min_dist = distances[nearest_idx]

            if min_dist <= self.tolerance_ppm:
                matched_pairs.append((qi, nearest_idx, min_dist))
                used_ref_indices.add(nearest_idx)

        # --- Compute score ---
        n_matched = len(matched_pairs)
        n_query = len(query_peaks)
        n_ref = len(reference_peaks)

        if n_matched == 0:
            return 0.0

        # Component 1: fraction of query peaks matched
        query_coverage = n_matched / n_query

        # Component 2: fraction of reference peaks matched
        ref_coverage = n_matched / n_ref

        # Component 3: mean distance of matched peaks (closer = better)
        mean_distance = np.mean([d for _, _, d in matched_pairs])
        distance_score = 1.0 - (mean_distance / self.tolerance_ppm)
        distance_score = max(0.0, distance_score)

        # Component 4: integral similarity
        integral_score = 0.0
        if self.integral_weight > 0 and n_matched > 0:
            integral_diffs = []
            for qi, ri, _ in matched_pairs:
                integral_diffs.append(
                    abs(query_integrals[qi] - ref_integrals[ri])
                )
            mean_integral_diff = np.mean(integral_diffs)
            integral_score = 1.0 - min(mean_integral_diff, 1.0)

        # Combine scores
        ppm_score = 0.5 * query_coverage + 0.3 * ref_coverage + 0.2 * distance_score
        final_score = (1.0 - self.integral_weight) * ppm_score + self.integral_weight * integral_score

        final_score = max(0.0, min(1.0, final_score))

        logger.debug(
            f"Match: {n_matched}/{n_query} peaks matched, "
            f"mean_dist={mean_distance:.3f}, score={final_score:.3f}"
        )

        return float(final_score)
