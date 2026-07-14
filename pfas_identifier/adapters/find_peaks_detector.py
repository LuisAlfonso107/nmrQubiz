"""Peak detection for 19F-NMR spectral data.

Robust peak detector designed for high-resolution 19F-NMR spectra
with thousands of data points. Uses adaptive thresholding and
clustering to identify real NMR peaks while rejecting noise.

Strategy:
    1. Estimate baseline noise level
    2. Set adaptive height threshold based on signal statistics
    3. Find local maxima exceeding threshold
    4. Cluster nearby maxima into single peaks
    5. Filter by minimum prominence

Single Responsibility: Only responsible for detecting peaks
from ppm/intensity arrays.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.integrate import trapezoid

from pfas_identifier.domain.models import Peak
from pfas_identifier.ports.peak_detector import PeakDetector

logger = logging.getLogger(__name__)


class FindPeaksDetector(PeakDetector):
    """Robust peak detector for high-resolution NMR spectra.

    Attributes:
        min_height_factor: Multiplier of noise std for minimum peak height.
        min_prominence_factor: Multiplier of noise std for minimum prominence.
        smoothing_window: Window size for pre-smoothing (in data points, 0=no smoothing).
        max_peaks: Maximum number of strongest peaks to keep.
        min_peak_distance_ppm: Minimum distance between peaks in ppm.
        integral_baseline_width: Half-width of local baseline region for integral.
        sort_by_ppm_desc: Whether to sort peaks by ppm descending.
    """

    def __init__(
        self,
        min_height_factor: float = 8.0,
        min_prominence_factor: float = 5.0,
        smoothing_window: int = 5,
        max_peaks: int = 50,
        min_peak_distance_ppm: float = 0.05,
        integral_baseline_width: int = 10,
        sort_by_ppm_desc: bool = True,
    ):
        self.min_height_factor = min_height_factor
        self.min_prominence_factor = min_prominence_factor
        self.smoothing_window = smoothing_window
        self.max_peaks = max_peaks
        self.min_peak_distance_ppm = min_peak_distance_ppm
        self.integral_baseline_width = integral_baseline_width
        self.sort_by_ppm_desc = sort_by_ppm_desc

    def _estimate_noise_level(self, intensity: np.ndarray) -> float:
        """Estimate noise level using robust statistics."""
        median = np.median(intensity)
        mad = np.median(np.abs(intensity - median))
        # Convert MAD to std for Gaussian noise
        noise_std = float(mad * 1.4826)
        return max(noise_std, 1e-10)

    def _compute_integral(
        self, intensity: np.ndarray, ppm: np.ndarray, peak_idx: int
    ) -> float:
        """Compute integral using local baseline subtraction.

        Uses the region around the peak with baseline defined by
        the minimum values on each side within a window.
        """
        width = self.integral_baseline_width
        left = max(0, peak_idx - width)
        right = min(len(intensity), peak_idx + width)

        # Use the median of edge regions as baseline
        baseline = np.median([
            np.median(intensity[left:peak_idx]),
            np.median(intensity[peak_idx:right]),
        ])

        y = intensity[left:right] - baseline
        x = ppm[left:right]
        return float(trapezoid(y, x))

    def _cluster_peaks(
        self,
        peak_indices: np.ndarray,
        ppm: np.ndarray,
        intensity: np.ndarray,
        properties: dict,
    ) -> List[Peak]:
        """Cluster nearby peaks and keep the strongest in each cluster.

        For high-resolution data, a single NMR peak may be detected
        as multiple adjacent local maxima. This method merges them.
        """
        if len(peak_indices) == 0:
            return []

        # Sort by intensity descending
        order = np.argsort(intensity[peak_indices])[::-1]
        sorted_indices = peak_indices[order]

        # Cluster by ppm proximity
        used = set()
        clustered: List[Peak] = []

        for idx in sorted_indices:
            if idx in used:
                continue

            peak_ppm = float(ppm[idx])
            # Mark all nearby indices in the cluster as used
            cluster_indices = {idx}
            for other_idx in sorted_indices:
                if other_idx in used or other_idx == idx:
                    continue
                if abs(ppm[other_idx] - peak_ppm) <= self.min_peak_distance_ppm:
                    cluster_indices.add(other_idx)

            used.update(cluster_indices)

            # Use the strongest peak in cluster
            cluster_array = np.array(list(cluster_indices))
            strongest = cluster_array[int(np.argmax(intensity[cluster_array]))]

            peak = Peak(
                ppm=float(ppm[strongest]),
                intensity=float(intensity[strongest]),
                integral=self._compute_integral(intensity, ppm, strongest),
                width=0.0,
            )
            clustered.append(peak)

        return clustered

    def detect(
        self,
        ppm: np.ndarray,
        intensity: np.ndarray,
    ) -> List[Peak]:
        """Detect peaks in spectral data with adaptive thresholding.

        Args:
            ppm: Array of chemical shift values.
            intensity: Array of intensity values.

        Returns:
            List of detected Peak objects, sorted by ppm descending.
        """
        # --- Step 1: Estimate noise ---
        noise_std = self._estimate_noise_level(intensity)
        max_intensity = float(np.max(intensity))
        logger.debug(
            f"Noise std: {noise_std:.4f}, Max intensity: {max_intensity:.2f}"
        )

        # --- Step 2: Smooth the signal (reduce spurious local maxima) ---
        if self.smoothing_window > 1:
            smoothed = uniform_filter1d(intensity, size=self.smoothing_window)
        else:
            smoothed = intensity

        # --- Step 3: Compute adaptive thresholds ---
        height = max(noise_std * self.min_height_factor, max_intensity * 0.01)
        prominence = max(noise_std * self.min_prominence_factor, max_intensity * 0.005)
        min_distance = max(1, int(0.05 / (ppm[1] - ppm[0]))) if len(ppm) > 1 else 10

        logger.debug(
            f"Thresholds: height={height:.2f}, prominence={prominence:.2f}, "
            f"min_distance={min_distance}"
        )

        # --- Step 4: Find peaks ---
        peaks_indices, properties = find_peaks(
            smoothed,
            height=height,
            distance=min_distance,
            prominence=prominence,
        )

        if len(peaks_indices) == 0:
            logger.warning("No peaks detected with current thresholds")
            return []

        logger.debug(f"Found {len(peaks_indices)} raw peak candidates")

        # --- Step 5: Cluster nearby peaks ---
        clustered = self._cluster_peaks(
            peaks_indices, ppm, intensity, properties
        )

        if not clustered:
            return []

        logger.debug(f"After clustering: {len(clustered)} peaks")

        # --- Step 6: Keep only the strongest peaks ---
        if len(clustered) > self.max_peaks:
            clustered.sort(key=lambda p: p.intensity, reverse=True)
            clustered = clustered[:self.max_peaks]

        # --- Step 7: Sort by ppm descending ---
        if self.sort_by_ppm_desc:
            clustered.sort(key=lambda p: p.ppm, reverse=True)

        return clustered
