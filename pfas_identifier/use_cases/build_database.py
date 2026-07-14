"""Use case: Build the PFAS reference database from dataTraining/.

Orchestrates the following steps:
    1. FileIndexer scans dataTraining/ and finds all CSV files
    2. CsvParser parses each CSV
    3. PeakDetector extracts peaks from each spectrum
    4. Replicates of the same compound are averaged
    5. SpectraRepository saves the result to pfas_db.json

Dependency Inversion Principle: This use case depends on abstract
interfaces (PeakDetector, SpectraRepository, CsvParser), not on
concrete implementations.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from pfas_identifier.adapters.csv_parser import NineteenFNmrCsvParser
from pfas_identifier.adapters.file_indexer import FileIndexer
from pfas_identifier.domain.models import Compound, Peak, Spectrum
from pfas_identifier.domain.enums import SourceType
from pfas_identifier.ports.peak_detector import PeakDetector
from pfas_identifier.ports.spectra_repository import SpectraRepository

logger = logging.getLogger(__name__)


class BuildDatabase:
    """Build the PFAS reference database from the training dataset.

    Attributes:
        indexer: File indexer for discovering CSV files.
        parser: CSV parser for reading spectral data.
        detector: Peak detection algorithm.
        repository: Persistence backend for the database.
    """

    def __init__(
        self,
        indexer: FileIndexer,
        parser: Optional[NineteenFNmrCsvParser] = None,
        detector: Optional[PeakDetector] = None,
        repository: Optional[SpectraRepository] = None,
    ):
        self.indexer = indexer
        self.parser = parser or NineteenFNmrCsvParser()
        self.detector = detector
        self.repository = repository

    def _average_peaks(
        self, peak_groups: List[List[Peak]]
    ) -> List[Peak]:
        """Average peaks from multiple replicates of the same compound.

        Aligns peaks by ppm proximity, then averages position, intensity,
        integral, and width.

        Args:
            peak_groups: List of peak lists from different replicates.

        Returns:
            Single averaged peak list.
        """
        if not peak_groups:
            return []
        if len(peak_groups) == 1:
            return peak_groups[0]

        # Collect all unique ppm positions (with tolerance)
        all_ppm = []
        for peaks in peak_groups:
            all_ppm.extend([p.ppm for p in peaks])

        if not all_ppm:
            return []

        # Cluster ppm values that are close together
        all_ppm_sorted = sorted(all_ppm)
        clusters: List[List[float]] = [[all_ppm_sorted[0]]]

        for ppm_val in all_ppm_sorted[1:]:
            if abs(ppm_val - clusters[-1][-1]) <= 0.15:
                clusters[-1].append(ppm_val)
            else:
                clusters.append([ppm_val])

        # For each cluster, find the corresponding peaks and average
        averaged_peaks: List[Peak] = []
        for cluster in clusters:
            cluster_mean_ppm = np.mean(cluster)
            matching_peaks = []
            for peaks in peak_groups:
                for p in peaks:
                    if abs(p.ppm - cluster_mean_ppm) <= 0.2:
                        matching_peaks.append(p)

            if not matching_peaks:
                continue

            avg_intensity = float(np.mean([p.intensity for p in matching_peaks]))
            avg_integral = float(np.mean([p.integral for p in matching_peaks]))
            avg_width = float(np.mean([p.width for p in matching_peaks]))

            averaged_peaks.append(
                Peak(
                    ppm=round(cluster_mean_ppm, 2),
                    intensity=round(avg_intensity, 1),
                    integral=round(avg_integral, 1),
                    width=round(avg_width, 1),
                )
            )

        # Sort by ppm descending
        averaged_peaks.sort(key=lambda p: p.ppm, reverse=True)

        return averaged_peaks

    def execute(self, output_path: str) -> int:
        """Run the database build pipeline.

        Args:
            output_path: Where to save the database JSON.

        Returns:
            Number of compounds added to the database.
        """
        # Step 1: Discover all CSV files
        compounds_dict = self.indexer.index()

        if not compounds_dict:
            logger.warning("No compounds found. Check data_training_dir path.")
            return 0

        # Step 2 & 3: Parse and detect peaks for each file
        all_compounds: List[Compound] = []
        skipped = 0

        for compound_name, entries in sorted(compounds_dict.items()):
            logger.info(f"Processing: {compound_name} ({len(entries)} file(s))")

            peak_groups: List[List[Peak]] = []
            smiles_found = ""
            category = entries[0].category

            for entry in entries:
                try:
                    ppm, intensity, smiles = self.parser.parse(entry.path)

                    if smiles and not smiles_found:
                        smiles_found = smiles

                    peaks = self.detector.detect(ppm, intensity)

                    if peaks:
                        peak_groups.append(peaks)
                        logger.debug(
                            f"  {entry.filename}: {len(peaks)} peaks"
                        )
                    else:
                        logger.warning(
                            f"  {entry.filename}: no peaks detected"
                        )

                except Exception as exc:
                    logger.error(
                        f"  {entry.filename}: error - {exc}"
                    )
                    skipped += 1

            if not peak_groups:
                logger.warning(
                    f"No valid peaks for {compound_name}, skipping"
                )
                continue

            # Step 4: Average replicates
            averaged = self._average_peaks(peak_groups)

            spectrum = Spectrum(
                source_file=entries[0].path,
                source_type=SourceType.PEAK_LIST,
                peaks=averaged,
                smiles=smiles_found,
                compound_name=compound_name,
                category=category,
            )

            compound = Compound(
                name=compound_name,
                category=category,
                smiles=smiles_found,
                reference_spectrum=spectrum,
            )
            all_compounds.append(compound)

            logger.info(
                f"  → {compound_name}: {len(averaged)} peaks "
                f"(averaged from {len(peak_groups)} replicates)"
            )

        # Step 5: Save to database
        if self.repository:
            self.repository.save(all_compounds, output_path)

        logger.info(
            f"Database built: {len(all_compounds)} compounds, "
            f"{skipped} files skipped"
        )

        return len(all_compounds)
