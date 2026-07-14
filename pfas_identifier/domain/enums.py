from enum import Enum, auto


class SourceType(Enum):
    """Tipo de fuente espectral."""
    UNKNOWN = auto()
    CSV_RAW = auto()       # Espectro crudo (traza continua ppm vs intensidad)
    PEAK_LIST = auto()     # Lista de picos ya extraída


class MatchStatus(Enum):
    """Estado del resultado de matching."""
    MATCHED = "matched"
    LOW_CONFIDENCE = "low_confidence"
    NOT_IDENTIFIED = "not_identified"
    ERROR = "error"
