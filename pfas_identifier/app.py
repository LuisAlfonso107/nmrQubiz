#!/usr/bin/env python3
"""CLI entry point for the PFAS identifier.

Usage:
    # Build the reference database from dataTraining/
    python -m pfas_identifier.app build-db

    # Identify an unknown sample
    python -m pfas_identifier.app identify "ruta/al/muestra.csv"

    # Show database info
    python -m pfas_identifier.app info

    # Custom config
    python -m pfas_identifier.app identify "muestra.csv" --tolerance 0.5 --top 10
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pfas_identifier.config import IdentifierConfig
from pfas_identifier.utils import format_ppm_list, format_score_bar


def setup_logging(verbose: bool = False):
    """Configure logging level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )


def cmd_build_db(args, config: IdentifierConfig):
    """Build the PFAS reference database."""
    from pfas_identifier.adapters.csv_parser import NineteenFNmrCsvParser
    from pfas_identifier.adapters.file_indexer import FileIndexer
    from pfas_identifier.adapters.find_peaks_detector import FindPeaksDetector
    from pfas_identifier.adapters.simple_repository import JsonSpectraRepository
    from pfas_identifier.use_cases.build_database import BuildDatabase

    indexer = FileIndexer(
        root_dir=config.data_training_dir,
        exclude_dirs=config.exclude_dirs,
    )

    detector = FindPeaksDetector()

    parser = NineteenFNmrCsvParser()
    repository = JsonSpectraRepository()

    builder = BuildDatabase(
        indexer=indexer,
        parser=parser,
        detector=detector,
        repository=repository,
    )

    output_path = getattr(args, "output", config.database_path)
    count = builder.execute(output_path)

    if count > 0:
        print(f"\n[OK] Base de datos creada: {output_path}")
        print(f"     {count} compuestos indexados")
    else:
        print(f"\n[ERROR] No se encontraron compuestos.")
        print(f"     Verifica la ruta: {config.data_training_dir}")
        sys.exit(1)


def cmd_identify(args, config: IdentifierConfig):
    """Identify an unknown sample."""
    from pfas_identifier.adapters.csv_parser import NineteenFNmrCsvParser
    from pfas_identifier.adapters.find_peaks_detector import FindPeaksDetector
    from pfas_identifier.adapters.simple_repository import JsonSpectraRepository
    from pfas_identifier.adapters.euclidean_matcher import EuclideanPeakMatcher
    from pfas_identifier.use_cases.identify_sample import IdentifySample

    sample_path = args.sample
    if not Path(sample_path).exists():
        print(f"[ERR] Archivo no encontrado: {sample_path}")
        sys.exit(1)

    # --- Parse and detect peaks ---
    parser = NineteenFNmrCsvParser()
    detector = FindPeaksDetector()

    try:
        ppm, intensity, smiles = parser.parse(sample_path)
        print(f"\n[DATA] Espectro: {Path(sample_path).name}")
        print(f"   Puntos: {len(ppm)}")
        print(f"   Rango ppm: [{ppm.min():.2f}, {ppm.max():.2f}]")
        if smiles:
            print(f"   SMILES: {smiles}")

        query_peaks = detector.detect(ppm, intensity)
        if not query_peaks:
            print("\n[!]  No se detectaron picos en el espectro.")
            print("   Prueba ajustando --min-distance")
            sys.exit(1)

        print(f"   Picos detectados: {len(query_peaks)}")
        for p in query_peaks:
            print(f"      {p.ppm:>8.2f} ppm  (integral: {p.integral:.1f})")

    except Exception as exc:
        print(f"\n[ERR] Error al procesar el archivo: {exc}")
        sys.exit(1)

    # --- Load database and match ---
    db_path = getattr(args, "database", config.database_path)
    if not Path(db_path).exists():
        print(f"\n[!] Base de datos no encontrada: {db_path}")
        print("    Ejecuta primero: python -m pfas_identifier.app build-db")
        sys.exit(1)

    tolerance = args.tolerance if args.tolerance is not None else config.peak_tolerance_ppm
    top_n = args.top_n if args.top_n is not None else config.top_n_results

    repository = JsonSpectraRepository()
    matcher = EuclideanPeakMatcher(
        tolerance_ppm=tolerance,
        integral_weight=config.integral_weight,
    )

    identifier = IdentifySample(
        repository=repository,
        detector=detector,
        matcher=matcher,
        top_n=top_n,
    )

    results = identifier.execute(query_peaks, db_path)

    # --- Display results ---
    print(f"\n{'=' * 60}")
    print("  RESULTADOS DE IDENTIFICACIÓN")
    print(f"{'=' * 60}")

    if not results:
        print("\n  [ERR] No se encontraron coincidencias significativas.")
        print("     El compuesto podría no estar en la base de datos.")
    else:
        for i, result in enumerate(results, 1):
            compound = result.compound
            bar = format_score_bar(result.score)
            print(f"\n  {i}. {compound.name}")
            print(f"     {'-' * 50}")
            print(f"     Score:    {bar}")
            print(f"     Categoría: {compound.category}")
            print(f"     SMILES:   {compound.smiles or 'N/A'}")
            if compound.reference_spectrum.peaks:
                ppm_list = [p.ppm for p in compound.reference_spectrum.peaks]
                print(f"     Picos DB:  {format_ppm_list(ppm_list)}")
            print(f"     Picos match: {result.matched_peaks}/{result.query_peaks}")
            print(f"     Estado:   {result.status.value}")

    print(f"\n{'=' * 60}\n")


def cmd_info(args, config: IdentifierConfig):
    """Show information about the database."""
    import json
    from pathlib import Path

    db_path = getattr(args, "database", config.database_path)
    if not Path(db_path).exists():
        print(f"[ERR] Base de datos no encontrada: {db_path}")
        print("   Ejecuta primero: python -m pfas_identifier.app build-db")
        sys.exit(1)

    with open(db_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    compounds = data.get("compounds", {})

    print(f"\n{'=' * 60}")
    print("  INFORMACIÓN DE LA BASE DE DATOS")
    print(f"{'=' * 60}")
    print(f"  Versión:   {data.get('version', 'N/A')}")
    print(f"  Compuestos: {len(compounds)}")
    print()
    print(f"  {'Compuesto':<25} {'Categoría':<15} {'Picos':<6} {'SMILES':<30}")
    print(f"  {'-' * 75}")
    for name, info in sorted(compounds.items()):
        n_peaks = len(info.get("peaks", []))
        cat = info.get("category", "")
        smi = (info.get("smiles", "") or "")[:28]
        print(f"  {name:<25} {cat:<15} {n_peaks:<6} {smi:<30}")
    print(f"\n  Ruta: {db_path}")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="PFAS Identifier — Identificación de PFAS por 19F-RMN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Mostrar información detallada",
    )
    parser.add_argument(
        "--database", "-d",
        default=None,
        help="Ruta a la base de datos JSON (default: pfas_db.json)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Ruta al directorio dataTraining/",
    )

    subparsers = parser.add_subparsers(dest="command", help="Comando a ejecutar")

    # build-db
    build_parser = subparsers.add_parser("build-db", help="Construir base de datos desde dataTraining/")
    build_parser.add_argument(
        "--output", "-o",
        default=None,
        help="Ruta de salida para la base de datos",
    )
    build_parser.add_argument(
        "--min-distance",
        type=int,
        default=None,
        help="Distancia mínima entre picos (puntos)",
    )

    # identify
    id_parser = subparsers.add_parser("identify", help="Identificar una muestra")
    id_parser.add_argument(
        "sample",
        type=str,
        help="Ruta al archivo CSV de la muestra",
    )
    id_parser.add_argument(
        "--tolerance", "-t",
        type=float,
        default=None,
        help="Tolerancia en ppm para matching (default: 0.3)",
    )
    id_parser.add_argument(
        "--top-n", "--top",
        type=int,
        default=None,
        help="Número de resultados a mostrar (default: 5)",
    )
    id_parser.add_argument(
        "--min-distance",
        type=int,
        default=None,
        help="Distancia mínima entre picos (puntos)",
    )

    # info
    subparsers.add_parser("info", help="Mostrar información de la base de datos")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    setup_logging(args.verbose)

    # Build config
    config = IdentifierConfig()
    if args.data_dir:
        config.data_training_dir = args.data_dir
    if args.database:
        config.database_path = args.database

    # Route to command
    if args.command == "build-db":
        cmd_build_db(args, config)
    elif args.command == "identify":
        cmd_identify(args, config)
    elif args.command == "info":
        cmd_info(args, config)


if __name__ == "__main__":
    main()
