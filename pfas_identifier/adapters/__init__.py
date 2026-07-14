"""Adapter implementations for the PFAS identifier.

Available adapters:
    - NineteenFNmrCsvParser: Parse 19F-NMR CSV files
    - FindPeaksDetector: Peak detection via scipy
    - EuclideanPeakMatcher: Peak matching via Euclidean distance
    - JsonSpectraRepository: JSON-based compound database
    - FileIndexer: Scan directory tree for CSV files
"""
