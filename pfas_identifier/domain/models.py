"""Domain models for PFAS identification from 19F-NMR spectra."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional
import numpy as np

from pfas_identifier.domain.enums import SourceType, MatchStatus


@dataclass(frozen=True)
class Peak:
    """A single NMR peak.

    Attributes:
        ppm: Chemical shift in parts per million.
        intensity: Peak height or amplitude.
        integral: Integrated area under the peak (proportional to number of fluorines).
        width: Peak width at half height (optional).
    """

    ppm: float
    intensity: float
    integral: float = 0.0
    width: float = 0.0


@dataclass
class Spectrum:
    """An NMR spectrum consisting of a list of detected peaks.

    Attributes:
        source_file: Path to the original source file (CSV).
        source_type: Whether this is raw spectral trace or pre-picked peaks.
        peaks: List of detected peaks.
        raw_ppm: Full array of ppm values (optional, for raw spectra).
        raw_intensity: Full array of intensity values (optional).
        smiles: SMILES string if present in the source file.
        compound_name: Name of the compound (from filename).
        category: Chemical category (from parent folder name).
    """

    source_file: str = ""
    source_type: SourceType = SourceType.UNKNOWN
    peaks: List[Peak] = field(default_factory=list)
    raw_ppm: Optional[np.ndarray] = None
    raw_intensity: Optional[np.ndarray] = None
    smiles: str = ""
    compound_name: str = ""
    category: str = ""

    def __post_init__(self):
        if isinstance(self.raw_ppm, np.ndarray):
            self.raw_ppm = self.raw_ppm.copy()
        if isinstance(self.raw_intensity, np.ndarray):
            self.raw_intensity = self.raw_intensity.copy()

    def to_dict(self) -> dict:
        """Serialize to dictionary (JSON-compatible)."""
        return {
            "compound_name": self.compound_name,
            "category": self.category,
            "smiles": self.smiles,
            "source_file": self.source_file,
            "peaks": [
                {"ppm": p.ppm, "intensity": p.intensity, "integral": p.integral, "width": p.width}
                for p in self.peaks
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Spectrum:
        """Deserialize from dictionary."""
        peaks = [Peak(**p) for p in data.get("peaks", [])]
        return cls(
            source_file=data.get("source_file", ""),
            source_type=SourceType.PEAK_LIST,
            peaks=peaks,
            smiles=data.get("smiles", ""),
            compound_name=data.get("compound_name", ""),
            category=data.get("category", ""),
        )


@dataclass(frozen=True)
class Compound:
    """A known PFAS compound in the reference database.

    Attributes:
        name: Compound name (e.g. 'PFOA').
        category: Chemical family (e.g. 'Acids').
        smiles: SMILES representation (if available).
        reference_spectrum: The reference peak list for this compound.
    """

    name: str
    category: str
    smiles: str
    reference_spectrum: Spectrum


@dataclass
class MatchResult:
    """Result of matching a query spectrum against a reference compound.

    Attributes:
        compound: The matched compound (or None if no match).
        score: Confidence score between 0.0 and 1.0.
        matched_peaks: Number of peaks that matched.
        query_peaks: Total peaks in the query.
        reference_peaks: Total peaks in the reference.
        status: Match status.
        details: Human-readable explanation.
    """

    compound: Optional[Compound] = None
    score: float = 0.0
    matched_peaks: int = 0
    query_peaks: int = 0
    reference_peaks: int = 0
    status: MatchStatus = MatchStatus.NOT_IDENTIFIED
    details: str = ""

    def to_dict(self) -> dict:
        """Serialize to dictionary for display."""
        return {
            "compound": self.compound.name if self.compound else None,
            "category": self.compound.category if self.compound else None,
            "smiles": self.compound.smiles if self.compound else None,
            "score": round(self.score, 3),
            "matched_peaks": self.matched_peaks,
            "query_peaks": self.query_peaks,
            "reference_peaks": self.reference_peaks,
            "status": self.status.value,
            "details": self.details,
        }
