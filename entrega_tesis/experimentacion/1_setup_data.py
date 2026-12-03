"""Descarga y valida el dataset reproducible del proyecto.

Uso normal:
    python 1_setup_data.py

Para una prueba sin red puede usarse ``--local RUTA``. La copia solo se
publica en ``data/`` después de superar todas las validaciones.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DESTINATION = DATA_DIR / "dataset_mensual_ampliado.csv"
FILE_ID = "1P4ma_B6WsRrJQrtesLBHWh6l08KpkB-j"
EXPECTED_SHA256 = "f7f43912118cf9dd98c34dc491fb033d8aaf6a0f4ad4b9276b146f193167e425"
EXPECTED_ROWS = 210
EXPECTED_START = "2009-01-01"
EXPECTED_END = "2026-06-01"

REQUIRED_COLUMNS = {
    "fecha",
    "visitantes_total",
    "visitantes_nacionales",
    "visitantes_extranjeros",
    "visitas_ollantaytambo",
    "visitas_pisaq",
    "visitas_moray",
    "visitas_raqchi",
    "visitas_machu_picchu_ciudad_inka",
    "visitas_tipon",
    "visitas_pikillaqta",
    "pasajeros_aeropuerto_total",
    "tipo_cambio_pen_usd",
    "inflacion_lima_pct",
    "dias_mes",
    "dias_fin_semana",
    "dias_semana_santa",
    "feriados_nacionales",
    "feriados_entre_semana",
    "temperatura_media_c",
    "temperatura_max_media_c",
    "temperatura_min_media_c",
    "humedad_pct",
    "viento_ms",
    "precipitacion_mm",
    "dias_lluviosos",
}


# Calcula la huella SHA-256 de un archivo para comprobar su integridad.
def sha256(path: Path) -> str:
    """Calcula SHA-256 sin cargar el archivo completo en memoria."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Detecta si el archivo descargado es una página HTML en lugar del dataset esperado.
def _looks_like_html(path: Path) -> bool:
    prefix = path.read_bytes()[:2048].lower().lstrip()
    return prefix.startswith((b"<!doctype html", b"<html")) or b"<title>google drive" in prefix


# Convierte una descarga CSV o ZIP en un único archivo CSV listo para validarse.
def _normalise_download(downloaded: Path, csv_candidate: Path) -> None:
    """Convierte una descarga CSV o ZIP en el CSV temporal que se validará."""
    if _looks_like_html(downloaded):
        raise ValueError("Google Drive devolvió una página HTML en lugar del dataset.")
    if zipfile.is_zipfile(downloaded):
        with zipfile.ZipFile(downloaded) as archive:
            members = [
                item
                for item in archive.infolist()
                if not item.is_dir() and item.filename.lower().endswith(".csv")
            ]
            if len(members) != 1:
                raise ValueError(
                    f"El ZIP descargado debe contener exactamente un CSV; contiene {len(members)}."
                )
            with archive.open(members[0]) as source, csv_candidate.open("wb") as target:
                shutil.copyfileobj(source, target)
    else:
        shutil.copyfile(downloaded, csv_candidate)


# Verifica el hash, la estructura, las fechas y la coherencia básica del dataset.
def validate_dataset(path: Path) -> dict[str, object]:
    """Valida integridad binaria, estructura tabular y coherencia básica."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")
    size = path.stat().st_size
    if size < 10_000:
        raise ValueError(
            f"El archivo es demasiado pequeño para ser el dataset esperado ({size} bytes)."
        )
    if _looks_like_html(path):
        raise ValueError("El archivo recibido es HTML, no un CSV.")

    digest = sha256(path)
    if digest != EXPECTED_SHA256:
        raise ValueError(
            "El SHA-256 no coincide con la copia auditada. "
            f"Esperado: {EXPECTED_SHA256}; recibido: {digest}."
        )

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"El archivo no es un CSV UTF-8 válido: {exc}") from exc

    missing_columns = sorted(REQUIRED_COLUMNS.difference(columns))
    if missing_columns:
        raise ValueError("Faltan columnas obligatorias: " + ", ".join(missing_columns))
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(
            f"Se esperaban {EXPECTED_ROWS} filas y se encontraron {len(rows)}."
        )

    dates: list[datetime] = []
    for line_number, row in enumerate(rows, start=2):
        try:
            date = datetime.strptime(row["fecha"], "%Y-%m-%d")
            total = float(row["visitantes_total"])
            national = float(row["visitantes_nacionales"])
            foreign = float(row["visitantes_extranjeros"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Dato obligatorio inválido en la línea {line_number}: {exc}"
            ) from exc
        if date.day != 1:
            raise ValueError(
                f"La fecha de la línea {line_number} no es el primer día del mes."
            )
        if min(total, national, foreign) < 0:
            raise ValueError(f"Hay conteos negativos en la línea {line_number}.")
        if abs((national + foreign) - total) > 1e-6:
            raise ValueError(
                "Nacionales + extranjeros no coincide con el total "
                f"en la línea {line_number}."
            )
        dates.append(date)

    if len(set(dates)) != len(dates):
        raise ValueError("Existen fechas mensuales duplicadas.")
    dates.sort()
    if (
        dates[0].strftime("%Y-%m-%d") != EXPECTED_START
        or dates[-1].strftime("%Y-%m-%d") != EXPECTED_END
    ):
        raise ValueError(
            f"Periodo inesperado: {dates[0]:%Y-%m-%d} a {dates[-1]:%Y-%m-%d}."
        )
    expected_months = (
        (dates[-1].year - dates[0].year) * 12
        + dates[-1].month
        - dates[0].month
        + 1
    )
    if expected_months != len(dates):
        raise ValueError("La serie mensual contiene meses faltantes.")

    return {
        "filas": len(rows),
        "columnas": len(columns),
        "periodo": f"{dates[0]:%Y-%m} a {dates[-1]:%Y-%m}",
        "bytes": size,
        "sha256": digest,
    }


# Copia un archivo local o descarga el dataset público de Google Drive.
def download_or_copy(source: Path | None, downloaded: Path) -> None:
    if source is not None:
        local = source.expanduser().resolve()
        if not local.is_file():
            raise FileNotFoundError(f"La copia local no existe: {local}")
        print(f"[INFO] Copiando archivo local para la prueba: {local}")
        shutil.copyfile(local, downloaded)
        return

    print(f"[INFO] Descargando dataset público de Google Drive (ID: {FILE_ID})...")
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "Falta gdown. Ejecute: python -m pip install -r requirements.txt"
        ) from exc
    result = gdown.download(
        id=FILE_ID, output=str(downloaded), quiet=False, fuzzy=False
    )
    if result is None or not downloaded.is_file():
        raise RuntimeError(
            "No se pudo descargar el dataset. Compruebe la conexión y "
            "que el enlace permita acceso público."
        )


# Coordina la obtención, validación y almacenamiento definitivo del dataset.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descarga y valida el dataset de Saqsaywaman."
    )
    parser.add_argument(
        "--local", type=Path, help="CSV/ZIP local para una prueba reproducible sin red."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza una nueva descarga aunque ya exista una copia válida.",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("PREPARACIÓN DEL DATASET - PROYECTO SAQSAYWAMAN")
    print("=" * 68)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DESTINATION.exists() and not args.force:
        try:
            report = validate_dataset(DESTINATION)
            print("[OK] Ya existe una copia válida; no se descargará nuevamente.")
            print(
                f"[OK] {report['filas']} filas × {report['columnas']} columnas | "
                f"{report['periodo']}"
            )
            print(f"[OK] SHA-256: {report['sha256']}")
            return
        except (OSError, ValueError) as exc:
            print(f"[ADVERTENCIA] La copia existente no es válida: {exc}")
            print("[INFO] Se intentará obtener una copia nueva.")

    raw_temp = DATA_DIR / ".dataset_descarga_temporal"
    csv_temp = DATA_DIR / ".dataset_validacion_temporal.csv"
    try:
        raw_temp.unlink(missing_ok=True)
        csv_temp.unlink(missing_ok=True)
        download_or_copy(args.local, raw_temp)
        _normalise_download(raw_temp, csv_temp)
        report = validate_dataset(csv_temp)
        csv_temp.replace(DESTINATION)
        print(
            f"[OK] Dataset guardado en: "
            f"{DESTINATION.relative_to(PROJECT_DIR)}"
        )
        print(
            f"[OK] {report['filas']} filas × {report['columnas']} columnas | "
            f"{report['periodo']}"
        )
        print(f"[OK] Tamaño: {report['bytes']} bytes")
        print(f"[OK] SHA-256: {report['sha256']}")
    finally:
        raw_temp.unlink(missing_ok=True)
        csv_temp.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        raise SystemExit(1)
