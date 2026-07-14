"""JSON-based persistence for reference compounds.

Stores and loads the PFAS reference database as a human-readable
JSON file. Each compound entry contains its name, category, SMILES,
and a list of reference peaks with ppm, intensity, integral, and width.

Single Responsibility: Only responsible for serialization/deserialization
of Compound objects to/from JSON.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List

from pfas_identifier.domain.models import Compound, Spectrum
from pfas_identifier.ports.spectra_repository import SpectraRepository

logger = logging.getLogger(__name__)


class JsonSpectraRepository(SpectraRepository):
    """Stores reference compounds in a JSON file.

    The JSON structure is:
    {
        "version": "1.0",
        "compounds": {
            "PFOA": {
                "category": "Acids",
                "smiles": "FC(F)(F)...",
                "source_file": "...",
                "peaks": [
                    {"ppm": -81.5, "intensity": 100.0, "integral": 3.0, "width": 0.5},
                    ...
                ]
            },
            ...
        }
    }
    """

    def save(self, compounds: List[Compound], path: str) -> None:
        """Save compounds to a JSON file.

        Args:
            compounds: List of Compound objects.
            path: Destination JSON file path.
        """
        data: Dict[str, dict] = {}
        for compound in compounds:
            data[compound.name] = compound.reference_spectrum.to_dict()

        payload = {
            "version": "1.0",
            "compound_count": len(compounds),
            "compounds": data,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Saved {len(compounds)} compounds to {path}"
        )

    def load(self, path: str) -> List[Compound]:
        """Load compounds from a JSON file.

        Args:
            path: Source JSON file path.

        Returns:
            List of Compound objects.
        """
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        compounds_data = payload.get("compounds", {})
        compounds: List[Compound] = []

        for name, data in compounds_data.items():
            spectrum = Spectrum.from_dict(data)
            compound = Compound(
                name=name,
                category=data.get("category", ""),
                smiles=data.get("smiles", ""),
                reference_spectrum=spectrum,
            )
            compounds.append(compound)

        logger.info(
            f"Loaded {len(compounds)} compounds from {path}"
        )

        return compounds
