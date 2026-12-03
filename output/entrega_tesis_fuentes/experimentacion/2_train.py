"""Experimentación reproducible para la predicción mensual en Saqsaywaman.

Diseño: entrenamiento inicial 2009-2019, validación progresiva 2020-2023,
evaluación retrospectiva 2024-2025 y disponibilidad simulada hasta t-2.
Los datos de 2026 solo se auditan y describen.
"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
import warnings
from importlib import metadata
from pathlib import Path

# Debe configurarse antes de importar bibliotecas numéricas.
SEED = 42
MAX_THREADS = 1  # Límite efectivo conservador; es menor que el máximo permitido de 4.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = str(MAX_THREADS)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONHASHSEED"] = str(SEED)

MEMORY_LIMIT_GIB = 4
RESOURCE_LIMIT_ACTIVE = False
if sys.platform.startswith("linux"):
    import resource

    current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = MEMORY_LIMIT_GIB * 1024**3
    finite_limits = [
        value
        for value in (current_soft, current_hard)
        if value != resource.RLIM_INFINITY
    ]
    new_soft = min([cap] + finite_limits)
    resource.setrlimit(resource.RLIMIT_AS, (new_soft, current_hard))
    RESOURCE_LIMIT_ACTIVE = resource.getrlimit(resource.RLIMIT_AS)[0] <= cap

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from joblib import dump, load
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_info, threadpool_limits
from xgboost import XGBRegressor


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "dataset_mensual_ampliado.csv"
OUTPUT_ROOT = PROJECT_DIR / "outputs"
OUTPUTS = {
    "audit": OUTPUT_ROOT / "01_auditoria",
    "eda": OUTPUT_ROOT / "02_eda",
    "corr": OUTPUT_ROOT / "03_correlaciones",
    "experiment": OUTPUT_ROOT / "04_experimentacion",
    "predictions": OUTPUT_ROOT / "05_predicciones",
    "importance": OUTPUT_ROOT / "06_importancia_variables",
    "models": OUTPUT_ROOT / "07_modelos",
    "report": OUTPUT_ROOT / "08_informe_resultados",
}
Y = "visitantes_total"
AIR = ["pasajeros_aeropuerto_total"]
CLIMATE = [
    "temperatura_media_c",
    "temperatura_max_media_c",
    "temperatura_min_media_c",
    "humedad_pct",
    "viento_ms",
    "precipitacion_mm",
    "dias_lluviosos",
]
ECONOMY = ["tipo_cambio_pen_usd", "inflacion_lima_pct"]
OTHER_SITES = [
    "visitas_ollantaytambo",
    "visitas_pisaq",
    "visitas_moray",
    "visitas_raqchi",
    "visitas_machu_picchu_ciudad_inka",
    "visitas_tipon",
    "visitas_pikillaqta",
]
CALENDAR = [
    "dias_mes",
    "dias_fin_semana",
    "dias_semana_santa",
    "mes_inti_raymi",
    "mes_fiestas_patrias",
    "feriados_nacionales",
    "feriados_entre_semana",
]
REQUIRED = [
    "fecha",
    Y,
    "visitantes_nacionales",
    "visitantes_extranjeros",
    *CLIMATE,
    *ECONOMY,
    *OTHER_SITES,
    *AIR,
    *CALENDAR,
]
VALIDATION_DATES = pd.date_range("2020-01-01", "2023-12-01", freq="MS")
EVALUATION_DATES = pd.date_range("2024-01-01", "2025-12-01", freq="MS")


# Imprime en la terminal el encabezado de cada etapa del experimento.
def heading(number: int, title: str) -> None:
    print(f"\n[{number:02d}] {title}")
    print("-" * 68)


# Prepara las carpetas, semillas, límites de recursos y datos del entorno de ejecución.
def configure_project() -> None:
    for directory in OUTPUTS.values():
        directory.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    versions = {}
    for package in (
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "scikit-learn",
        "statsmodels",
        "xgboost",
        "joblib",
        "psutil",
        "threadpoolctl",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "no instalado"
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "arquitectura": platform.machine(),
        "semilla": SEED,
        "maximo_hilos": MAX_THREADS,
        "gpu_visible": os.environ["CUDA_VISIBLE_DEVICES"],
        "limite_memoria_linux_gib": MEMORY_LIMIT_GIB,
        "limite_memoria_linux_activo": RESOURCE_LIMIT_ACTIVE,
        "versiones": versions,
        "threadpools": threadpool_info(),
    }
    (OUTPUTS["audit"] / "entorno.json").write_text(
        json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Python: {platform.python_version()} | SO: {platform.system()}")
    print(
        f"Semilla: {SEED} | Hilos máximos: {MAX_THREADS} | "
        f"GPU desactivada: {os.environ['CUDA_VISIBLE_DEVICES'] == '-1'}"
    )
    if sys.platform.startswith("linux"):
        print(f"Límite RLIMIT_AS de 4 GiB activo: {RESOURCE_LIMIT_ACTIVE}")
    else:
        print("RLIMIT_AS: no disponible en Windows; se registrará el pico de RAM.")


# Carga el dataset, valida su estructura y exporta los resultados de la auditoría.
def load_and_audit() -> pd.DataFrame:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            "No existe data/dataset_mensual_ampliado.csv. "
            "Ejecute primero: python 1_setup_data.py"
        )
    raw = pd.read_csv(DATA_FILE)
    missing_columns = sorted(set(REQUIRED).difference(raw.columns))
    if missing_columns:
        raise ValueError("Faltan columnas obligatorias: " + ", ".join(missing_columns))

    raw["fecha"] = pd.to_datetime(raw["fecha"], errors="raise")
    raw = raw.sort_values("fecha")
    incidents: list[dict[str, object]] = []

    # Registra una incidencia detectada durante la auditoría del dataset.
    def incident(level: str, check: str, count: int, detail: str) -> None:
        incidents.append(
            {"nivel": level, "comprobacion": check, "cantidad": count, "detalle": detail}
        )

    duplicates = int(raw["fecha"].duplicated().sum())
    # La inflación mensual y las temperaturas pueden ser negativas por definición.
    # La comprobación de no negatividad se limita a magnitudes que no admiten signo.
    non_negative_columns = [
        Y,
        "visitantes_nacionales",
        "visitantes_extranjeros",
        *OTHER_SITES,
        *AIR,
        "tipo_cambio_pen_usd",
        "humedad_pct",
        "viento_ms",
        "precipitacion_mm",
        "dias_lluviosos",
        *CALENDAR,
    ]
    non_negative_columns = list(dict.fromkeys(non_negative_columns))
    negatives = int((raw[non_negative_columns] < 0).sum().sum())
    inconsistent = int(
        (
            raw["visitantes_nacionales"]
            + raw["visitantes_extranjeros"]
            != raw[Y]
        ).sum()
    )
    expected_dates = pd.date_range("2009-01-01", "2026-06-01", freq="MS")
    missing_dates = expected_dates.difference(raw["fecha"])
    incident("ERROR" if duplicates else "OK", "Fechas duplicadas", duplicates, "Deben ser cero.")
    incident("ERROR" if len(missing_dates) else "OK", "Meses faltantes", len(missing_dates), ", ".join(map(str, missing_dates)))
    incident(
        "ERROR" if negatives else "OK",
        "Valores negativos no permitidos",
        negatives,
        "Inflación y temperatura se excluyen porque pueden ser negativas.",
    )
    incident("ERROR" if inconsistent else "OK", "Nacionales + extranjeros = total", inconsistent, "Comprobación exacta por fila.")

    zero_rows = raw.loc[raw[Y].eq(0), ["fecha", Y]]
    incident(
        "ADVERTENCIA" if len(zero_rows) else "OK",
        "Meses con cero visitantes",
        len(zero_rows),
        "Se conservan; pueden representar cierres reales o incidencias de registro.",
    )
    feb_2026 = raw.loc[raw["fecha"].eq(pd.Timestamp("2026-02-01")), Y]
    incident(
        "ADVERTENCIA",
        "Cero publicado de febrero de 2026",
        int((feb_2026 == 0).sum()),
        "Se conserva y 2026 no se usa como evaluación.",
    )
    rain_2022 = raw.loc[
        raw["fecha"].eq(pd.Timestamp("2022-02-01")), "precipitacion_mm"
    ]
    incident(
        "ADVERTENCIA",
        "Precipitación de febrero de 2022",
        len(rain_2022),
        f"Valor publicado: {rain_2022.iloc[0] if len(rain_2022) else 'ausente'} mm; requiere cotejo.",
    )
    incident(
        "ADVERTENCIA",
        "Cobertura aeropuerto reciente",
        int(raw[AIR].isna().any(axis=1).sum()),
        "Parte de 2020-2025 procede de copias secundarias; requiere cotejo documental.",
    )
    incident(
        "ADVERTENCIA",
        "Equivalencia Parque/Explanada",
        1,
        "La equivalencia administrativa histórica requiere confirmación institucional.",
    )

    coverage = pd.DataFrame(
        {
            "variable": raw.columns,
            "no_nulos": raw.notna().sum().values,
            "faltantes": raw.isna().sum().values,
            "cobertura_pct": (100 * raw.notna().mean()).round(2).values,
            "primera_fecha_no_nula": [
                raw.loc[raw[column].notna(), "fecha"].min()
                if raw[column].notna().any()
                else pd.NaT
                for column in raw.columns
            ],
            "ultima_fecha_no_nula": [
                raw.loc[raw[column].notna(), "fecha"].max()
                if raw[column].notna().any()
                else pd.NaT
                for column in raw.columns
            ],
        }
    )
    coverage.to_csv(OUTPUTS["audit"] / "cobertura_variables.csv", index=False)
    pd.DataFrame(incidents).to_csv(
        OUTPUTS["audit"] / "incidencias_dataset.csv", index=False
    )
    pd.DataFrame(
        {
            "columna": raw.columns,
            "tipo": raw.dtypes.astype(str).values,
            "faltantes": raw.isna().sum().values,
            "valores_unicos": raw.nunique(dropna=True).values,
        }
    ).to_csv(OUTPUTS["audit"] / "estructura_dataset.csv", index=False)

    development = raw.loc[raw["fecha"] <= "2023-12-01"]
    q1, q3 = development[Y].quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = raw.loc[
        (raw[Y] < q1 - 1.5 * iqr) | (raw[Y] > q3 + 1.5 * iqr),
        ["fecha", Y, "visitantes_nacionales", "visitantes_extranjeros"],
    ]
    outliers.to_csv(OUTPUTS["audit"] / "posibles_atipicos_visitantes.csv", index=False)
    zero_rows.to_csv(OUTPUTS["audit"] / "meses_cero_visitantes.csv", index=False)

    if duplicates or len(missing_dates) or negatives or inconsistent:
        raise ValueError(
            "La auditoría detectó errores estructurales críticos. "
            "Revise outputs/01_auditoria/incidencias_dataset.csv."
        )
    if len(raw) != 210 or raw["fecha"].min() != expected_dates.min() or raw["fecha"].max() != expected_dates.max():
        raise ValueError("Dimensiones o periodo temporal inesperados.")

    data = raw.set_index("fecha").asfreq("MS")
    print(
        f"Dataset: {data.shape[0]} meses × {data.shape[1]} variables | "
        f"{data.index.min():%Y-%m} a {data.index.max():%Y-%m}"
    )
    print(f"Faltantes totales: {int(data.isna().sum().sum())} | Duplicados: {duplicates}")
    print(f"Incidencias descriptivas: {len(outliers)} posibles atípicos y {len(zero_rows)} meses en cero.")
    return data


# Ajusta, guarda y cierra una figura para liberar memoria.
def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Genera estadísticas, correlaciones y gráficos del análisis exploratorio.
def exploratory_analysis(data: pd.DataFrame) -> None:
    development = data.loc[:"2023-12-01"]
    numeric = data.select_dtypes(include=np.number)
    data.describe().T.to_csv(OUTPUTS["eda"] / "estadistica_descriptiva_completa.csv")
    development.describe().T.to_csv(
        OUTPUTS["eda"] / "estadistica_descriptiva_desarrollo_2009_2023.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(data.index, data[Y], label="Total", color="#1f4e79")
    ax.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31"), color="#f4b183", alpha=0.25, label="Evaluación retrospectiva")
    ax.axvline(pd.Timestamp("2026-01-01"), color="gray", linestyle="--", label="Datos 2026")
    ax.set(title="Visitantes mensuales registrados en Saqsaywaman", ylabel="Visitantes", xlabel="Fecha")
    ax.legend()
    save_figure(fig, OUTPUTS["eda"] / "serie_historica_visitantes.png")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(data.index, data["visitantes_nacionales"], label="Nacionales")
    ax.plot(data.index, data["visitantes_extranjeros"], label="Extranjeros")
    ax.set(title="Visitantes nacionales y extranjeros", ylabel="Visitantes", xlabel="Fecha")
    ax.legend()
    save_figure(fig, OUTPUTS["eda"] / "nacionales_vs_extranjeros.png")

    annual = data[[Y, "visitantes_nacionales", "visitantes_extranjeros"]].resample("YS").sum()
    annual.index = annual.index.year
    annual.to_csv(OUTPUTS["eda"] / "tendencia_anual.csv", index_label="anio")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    annual.plot(ax=ax)
    ax.set(title="Tendencia anual de visitantes", ylabel="Visitantes acumulados", xlabel="Año")
    save_figure(fig, OUTPUTS["eda"] / "tendencia_anual.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(development[Y], bins=18, color="#5b9bd5", edgecolor="white")
    axes[0].set(title="Distribución de visitantes (2009-2023)", xlabel="Visitantes", ylabel="Frecuencia")
    axes[1].boxplot([development.loc[development.index.month == month, Y] for month in range(1, 13)])
    axes[1].set(title="Estacionalidad mensual (2009-2023)", xlabel="Mes", ylabel="Visitantes")
    save_figure(fig, OUTPUTS["eda"] / "distribucion_y_estacionalidad.png")

    monthly = development.groupby(development.index.month)[Y].agg(["mean", "median", "std"])
    monthly.to_csv(OUTPUTS["eda"] / "estacionalidad_mensual.csv", index_label="mes")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, variable, unit in zip(
        axes.ravel(),
        ["temperatura_media_c", "precipitacion_mm", "humedad_pct", "viento_ms"],
        ["°C", "mm", "%", "m/s"],
    ):
        axis.plot(data.index, data[variable])
        axis.set(title=variable.replace("_", " ").title(), ylabel=unit, xlabel="Fecha")
    save_figure(fig, OUTPUTS["eda"] / "variables_climaticas.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, variable in zip(
        axes,
        ["temperatura_media_c", "precipitacion_mm", "pasajeros_aeropuerto_total"],
    ):
        axis.scatter(development[variable], development[Y], alpha=0.65, s=18)
        axis.set(xlabel=variable.replace("_", " "), ylabel="Visitantes", title=f"Relación descriptiva: {variable}")
    save_figure(fig, OUTPUTS["eda"] / "relaciones_externas_descriptivas.png")

    correlation_columns = [Y, "visitantes_nacionales", "visitantes_extranjeros", *CLIMATE, *ECONOMY, *OTHER_SITES, *AIR, *CALENDAR]
    for method in ("pearson", "spearman"):
        corr = development[correlation_columns].corr(method=method)
        corr.to_csv(OUTPUTS["corr"] / f"correlacion_{method}.csv")
        fig, ax = plt.subplots(figsize=(14, 12))
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(len(corr.columns)), corr.columns, fontsize=6)
        fig.colorbar(image, ax=ax, label="Coeficiente")
        ax.set_title(f"Correlación {method.title()} (2009-2023; descriptiva, no causal)")
        save_figure(fig, OUTPUTS["corr"] / f"mapa_calor_{method}.png")

    numeric.isna().sum().rename("faltantes").to_csv(
        OUTPUTS["audit"] / "faltantes_por_variable.csv"
    )

#Entrenar modelo
# Construye las variables predictoras y los ocho grupos experimentales.
def build_features(data: pd.DataFrame, lag: int = 2):
    features = pd.DataFrame(index=data.index)
    for value in sorted({lag, lag + 1, lag + 4, 12, lag + 12}):
        features[f"total_lag{value}"] = data[Y].shift(value)
    for column in ("visitantes_nacionales", "visitantes_extranjeros"):
        features[f"{column}_lag{lag}"] = data[column].shift(lag)
    shifted = data[Y].shift(lag)
    features["media_movil_3"] = shifted.rolling(3).mean()
    features["media_movil_12"] = shifted.rolling(12).mean()
    features["desviacion_movil_3"] = shifted.rolling(3).std()
    features["desviacion_movil_12"] = shifted.rolling(12).std()
    features["mes_sin"] = np.sin(2 * np.pi * data.index.month / 12)
    features["mes_cos"] = np.cos(2 * np.pi * data.index.month / 12)
    historical = list(features.columns)

    # Crea versiones rezagadas de las columnas observacionales indicadas.
    def add_lagged(columns: list[str]) -> list[str]:
        result = []
        for column in columns:
            name = f"{column}_lag{lag}"
            features[name] = data[column].shift(lag)
            result.append(name)
        return result

    climate = add_lagged(CLIMATE)
    economy = add_lagged(ECONOMY)
    other = add_lagged(OTHER_SITES)
    airport = add_lagged(AIR)
    calendar = []
    for column in CALENDAR:
        features[column] = data[column]
        if column == "feriados_nacionales":
            # La Ley 31822 se publicó durante julio de 2023; el día añadido fue domingo.
            features.loc[pd.Timestamp("2023-07-01"), column] -= 1
        calendar.append(column)

    all_external = list(dict.fromkeys(historical + climate + economy + calendar + other + airport))
    groups = {
        "E01_historial": historical,
        "E02_clima": historical + climate,
        "E03_economia": historical + economy,
        "E04_calendario": historical + calendar,
        "E05_otros_sitios": historical + other,
        "E06_aeropuerto": historical + airport,
        "E07_externas": all_external,
        "E08_seleccion": all_external,
    }
    descriptions = {
        "E01_historial": "Solo historial de visitantes",
        "E02_clima": "Historial + clima rezagado",
        "E03_economia": "Historial + economía rezagada",
        "E04_calendario": "Historial + calendario conocido",
        "E05_otros_sitios": "Historial + otros atractivos rezagados",
        "E06_aeropuerto": "Historial + pasajeros de aeropuerto rezagados",
        "E07_externas": "Historial + todas las variables externas disponibles",
        "E08_seleccion": "E07 con selección interna de 10 características",
    }
    catalog = []
    for experiment, columns in groups.items():
        for column in columns:
            catalog.append(
                {
                    "experimento": experiment,
                    "descripcion": descriptions[experiment],
                    "variable_modelada": column,
                    "n_variables": len(columns),
                    "disponibilidad": "t" if column in CALENDAR or column in ("mes_sin", "mes_cos") else "t-2 o anterior",
                }
            )
    pd.DataFrame(catalog).to_csv(
        OUTPUTS["experiment"] / "catalogo_experimentos_variables.csv", index=False
    )
    return features, groups, descriptions


# Crea el pipeline de Ridge, Random Forest o XGBoost solicitado.
def build_model(name: str, selection: bool = False):
    if name == "Ridge":
        estimator = Ridge(alpha=10.0)
    elif name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=80,
            max_depth=5,
            min_samples_leaf=4,
            n_jobs=MAX_THREADS,
            random_state=SEED,
        )
    elif name == "XGBoost":
        estimator = XGBRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.85,
            reg_lambda=10,
            n_jobs=MAX_THREADS,
            random_state=SEED,
            tree_method="hist",
            device="cpu",
        )
    else:
        raise ValueError(f"Modelo desconocido: {name}")
    steps = [StandardScaler()]
    if selection:
        steps.append(SelectKBest(f_regression, k=10))
    steps.append(estimator)
    return make_pipeline(*steps)


# Entrena y evalúa todos los modelos mes a mes mediante una ventana temporal expansiva.
def evaluate(
    data: pd.DataFrame,
    features: pd.DataFrame,
    groups: dict[str, list[str]],
    dates: pd.DatetimeIndex,
    phase: str,
    lag: int = 2,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    all_features = list(dict.fromkeys(column for columns in groups.values() for column in columns))
    for position, target_date in enumerate(dates, start=1):
        index = data.index.get_loc(target_date)
        cutoff = data.index[index - lag]
        history = data[Y].loc[:cutoff]
        actual = float(data.loc[target_date, Y])
        mase_scale = float(history.diff(12).abs().dropna().mean())

        # Añade al registro el resultado de una predicción o el error producido.
        def add(experiment: str, algorithm: str, prediction: float, elapsed: float, n_variables: int, state: str = "ok") -> None:
            records.append(
                {
                    "fase": phase,
                    "fecha": target_date,
                    "ultimo_dato_disponible": cutoff,
                    "experimento": experiment,
                    "modelo": algorithm,
                    "real": actual,
                    "prediccion": max(0.0, float(prediction)) if pd.notna(prediction) else np.nan,
                    "escala_mase": mase_scale,
                    "rezago": lag,
                    "n_variables": n_variables,
                    "tiempo_ajuste_seg": elapsed,
                    "estado": state,
                }
            )

        started = time.perf_counter()
        add("E01_historial", "Naive", data[Y].iloc[index - 12], time.perf_counter() - started, 1)

        started = time.perf_counter()
        try:
            ets = ExponentialSmoothing(
                history,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=12,
                initialization_method="estimated",
            ).fit(
                smoothing_level=0.3,
                smoothing_trend=0.08,
                smoothing_seasonal=0.1,
                damping_trend=0.95,
                optimized=False,
            )
            add("E01_historial", "ETS", ets.forecast(lag).iloc[-1], time.perf_counter() - started, 1)
        except Exception as exc:
            add("E01_historial", "ETS", np.nan, time.perf_counter() - started, 1, f"error: {type(exc).__name__}: {exc}")

        for experiment, algorithm, exogenous in (
            ("E01_historial", "SARIMA", []),
            ("E02_clima", "SARIMAX", [f"temperatura_media_c_lag{lag}", f"precipitacion_mm_lag{lag}"]),
            ("E02_clima", "SARIMA_control", []),
        ):
            started = time.perf_counter()
            same_start = data.index[lag] if experiment == "E02_clima" else data.index[0]
            scaled_history = history.loc[same_start:] / 10_000
            exog_train = features.loc[scaled_history.index, exogenous] if exogenous else None
            exog_future = features.loc[data.index[index - lag + 1 : index + 1], exogenous] if exogenous else None
            try:
                if exogenous:
                    mean = exog_train.mean()
                    std = exog_train.std().replace(0, 1)
                    exog_train = (exog_train - mean) / std
                    exog_future = (exog_future - mean) / std
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    fitted = SARIMAX(
                        scaled_history,
                        exog=exog_train,
                        order=(1, 0, 0),
                        seasonal_order=(0, 1, 0, 12),
                        trend="c",
                        enforce_stationarity=True,
                    ).fit(disp=False, maxiter=25)
                elapsed = time.perf_counter() - started
                if not fitted.mle_retvals.get("converged", False):
                    add(experiment, algorithm, np.nan, elapsed, len(exogenous), "no_convergencia")
                else:
                    forecast = fitted.forecast(lag, exog=exog_future).iloc[-1] * 10_000
                    add(experiment, algorithm, forecast, elapsed, len(exogenous))
            except (ValueError, np.linalg.LinAlgError) as exc:
                add(experiment, algorithm, np.nan, time.perf_counter() - started, len(exogenous), f"error: {type(exc).__name__}: {exc}")

        common_training = features.loc[:cutoff, all_features].dropna().index
        for experiment, columns in groups.items():
            if features.loc[target_date, columns].isna().any():
                for algorithm in ("Ridge", "RandomForest", "XGBoost"):
                    add(experiment, algorithm, np.nan, 0.0, len(columns), "predictores_no_disponibles")
                continue
            for algorithm in ("Ridge", "RandomForest", "XGBoost"):
                started = time.perf_counter()
                try:
                    estimator = build_model(algorithm, experiment == "E08_seleccion")
                    estimator.fit(
                        features.loc[common_training, columns],
                        data.loc[common_training, Y],
                    )
                    prediction = estimator.predict(features.loc[[target_date], columns])[0]
                    add(
                        experiment,
                        algorithm,
                        prediction,
                        time.perf_counter() - started,
                        min(10, len(columns)) if experiment == "E08_seleccion" else len(columns),
                    )
                except Exception as exc:
                    add(
                        experiment,
                        algorithm,
                        np.nan,
                        time.perf_counter() - started,
                        len(columns),
                        f"error: {type(exc).__name__}: {exc}",
                    )
        if position % 12 == 0 or position == len(dates):
            print(f"  {phase}: {position}/{len(dates)} meses procesados")
    return pd.DataFrame(records)


# Calcula MAE, RMSE, WAPE y MASE para cada modelo y fase experimental.
def calculate_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["fase", "experimento", "modelo", "rezago"]
    for (phase, experiment, algorithm, lag), group in predictions.groupby(keys):
        valid = group.dropna(subset=["prediccion"])
        absolute_error = (valid["real"] - valid["prediccion"]).abs()
        denominator = valid["real"].abs().sum()
        rows.append(
            {
                "fase": phase,
                "experimento": experiment,
                "modelo": algorithm,
                "rezago": lag,
                "periodo_inicio": group["fecha"].min(),
                "periodo_fin": group["fecha"].max(),
                "n": len(valid),
                "n_esperado": len(group),
                "n_variables": int(group["n_variables"].max()),
                "MAE": absolute_error.mean(),
                "RMSE": np.sqrt(np.mean((valid["real"] - valid["prediccion"]) ** 2)),
                "WAPE_pct": 100 * absolute_error.sum() / denominator if denominator else np.nan,
                "MASE": (absolute_error / valid["escala_mase"].replace(0, np.nan)).mean(),
                "tiempo_ajuste_total_seg": group["tiempo_ajuste_seg"].sum(),
                "tiempo_ajuste_promedio_seg": group["tiempo_ajuste_seg"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["fase", "MAE"], na_position="last")


# Compara cada grupo de variables externas con el experimento base de solo historial.
def compare_experiments(predictions: pd.DataFrame) -> pd.DataFrame:
    machine_learning = predictions[
        predictions["modelo"].isin(["Ridge", "RandomForest", "XGBoost"])
    ].copy()
    machine_learning["error_absoluto"] = (
        machine_learning["real"] - machine_learning["prediccion"]
    ).abs()
    reference = machine_learning.loc[
        machine_learning["experimento"].eq("E01_historial"),
        ["fase", "fecha", "modelo", "error_absoluto"],
    ].rename(columns={"error_absoluto": "error_base"})
    paired = machine_learning.merge(reference, on=["fase", "fecha", "modelo"], how="inner")
    paired["diferencia_error"] = paired["error_absoluto"] - paired["error_base"]
    result = (
        paired.groupby(["fase", "experimento", "modelo"])
        .agg(
            n_comparable=("diferencia_error", "count"),
            MAE_experimento=("error_absoluto", "mean"),
            MAE_base_historial=("error_base", "mean"),
            diferencia_MAE=("diferencia_error", "mean"),
        )
        .reset_index()
    )
    result["mejora_pct_frente_historial"] = (
        100
        * (result["MAE_base_historial"] - result["MAE_experimento"])
        / result["MAE_base_historial"]
    )
    return result.sort_values(["fase", "modelo", "diferencia_MAE"])


# Evalua la estabilidad de la seleccion ante el periodo pandemico y cuantifica
# la incertidumbre de las comparaciones pareadas durante 2024-2025.
def robustness_analysis(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    machine_learning = predictions[
        predictions["modelo"].isin(["Ridge", "RandomForest", "XGBoost"])
    ].copy()
    machine_learning["fecha"] = pd.to_datetime(machine_learning["fecha"])
    machine_learning["error_absoluto"] = (
        machine_learning["real"] - machine_learning["prediccion"]
    ).abs()

    validation = machine_learning[machine_learning["fase"].eq("validacion")]
    scenarios = {
        "validacion_completa_2020_2023": validation,
        "sin_meses_cero": validation[validation["real"].gt(0)],
        "recuperacion_2022_2023": validation[
            validation["fecha"].ge(pd.Timestamp("2022-01-01"))
        ],
    }
    sensitivity_rows: list[dict[str, object]] = []
    for scenario, frame in scenarios.items():
        summary = (
            frame.groupby(["experimento", "modelo"], as_index=False)
            .agg(n=("error_absoluto", "size"), MAE=("error_absoluto", "mean"))
            .sort_values("MAE")
            .reset_index(drop=True)
        )
        summary["escenario"] = scenario
        summary["rango_MAE"] = np.arange(1, len(summary) + 1)
        sensitivity_rows.extend(summary.to_dict("records"))
    sensitivity = pd.DataFrame(sensitivity_rows)[
        ["escenario", "rango_MAE", "experimento", "modelo", "n", "MAE"]
    ]
    sensitivity.to_csv(
        OUTPUTS["experiment"] / "sensibilidad_pandemia.csv", index=False
    )

    evaluation = machine_learning[machine_learning["fase"].eq("evaluacion")]
    reference = evaluation.loc[
        evaluation["experimento"].eq("E01_historial"),
        ["fecha", "modelo", "error_absoluto"],
    ].rename(columns={"error_absoluto": "error_base"})
    paired = evaluation.merge(reference, on=["fecha", "modelo"], how="inner")
    paired = paired[~paired["experimento"].eq("E01_historial")].copy()
    rng = np.random.default_rng(SEED)
    uncertainty_rows: list[dict[str, object]] = []
    block_size = 3
    repetitions = 5000
    for (experiment, algorithm), group in paired.groupby(["experimento", "modelo"]):
        group = group.sort_values("fecha")
        gains = (group["error_base"] - group["error_absoluto"]).to_numpy()
        n = len(gains)
        starts = np.arange(n)
        boot_means = np.empty(repetitions)
        blocks_needed = int(np.ceil(n / block_size))
        for repetition in range(repetitions):
            chosen = rng.choice(starts, size=blocks_needed, replace=True)
            sample = np.concatenate(
                [gains[(start + np.arange(block_size)) % n] for start in chosen]
            )[:n]
            boot_means[repetition] = sample.mean()
        try:
            p_value = float(wilcoxon(gains, alternative="two-sided").pvalue)
        except ValueError:
            p_value = 1.0
        uncertainty_rows.append(
            {
                "experimento": experiment,
                "modelo": algorithm,
                "n": n,
                "ganancia_MAE": gains.mean(),
                "IC95_bloques_inferior": np.quantile(boot_means, 0.025),
                "IC95_bloques_superior": np.quantile(boot_means, 0.975),
                "meses_con_mejora": int((gains > 0).sum()),
                "p_wilcoxon_sin_ajuste": p_value,
            }
        )
    uncertainty = pd.DataFrame(uncertainty_rows)
    uncertainty["p_holm"] = np.nan
    for algorithm, indexes in uncertainty.groupby("modelo").groups.items():
        ordered = uncertainty.loc[indexes, "p_wilcoxon_sin_ajuste"].sort_values()
        adjusted: dict[int, float] = {}
        previous = 0.0
        m = len(ordered)
        for rank, (index, p_value) in enumerate(ordered.items()):
            value = min(1.0, (m - rank) * float(p_value))
            previous = max(previous, value)
            adjusted[index] = previous
        for index, value in adjusted.items():
            uncertainty.loc[index, "p_holm"] = value
    uncertainty = uncertainty.sort_values(["modelo", "ganancia_MAE"], ascending=[True, False])
    uncertainty.to_csv(
        OUTPUTS["experiment"] / "incertidumbre_comparaciones.csv", index=False
    )
    return sensitivity, uncertainty


# Genera los gráficos comparativos de modelos, predicciones y errores mensuales.
def create_result_plots(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    selected_experiment: str,
    selected_algorithm: str,
) -> None:
    evaluation_metrics = metrics[
        (metrics["fase"] == "evaluacion")
        & (metrics["n"] == metrics["n_esperado"])
    ].sort_values("MAE")
    show = evaluation_metrics.head(18).sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(show["experimento"] + " / " + show["modelo"], show["MAE"], color="#5b9bd5")
    ax.set(title="Modelos con menor MAE: evaluación retrospectiva 2024-2025", xlabel="MAE (visitantes)")
    ax.tick_params(axis="y", labelsize=8)
    save_figure(fig, OUTPUTS["experiment"] / "comparacion_modelos_mae.png")

    selected = predictions[
        (predictions["fase"] == "evaluacion")
        & (predictions["experimento"] == selected_experiment)
        & (predictions["modelo"] == selected_algorithm)
    ].copy()
    selected["error"] = selected["real"] - selected["prediccion"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(selected["fecha"], selected["real"], marker="o", label="Real")
    ax.plot(selected["fecha"], selected["prediccion"], marker="o", label=f"{selected_algorithm} / {selected_experiment}")
    ax.set(title="Valores reales frente al ML elegido en validación", ylabel="Visitantes", xlabel="Mes")
    ax.legend()
    save_figure(fig, OUTPUTS["predictions"] / "reales_vs_prediccion_ml.png")

    fig, ax = plt.subplots(figsize=(11, 4))
    colors = np.where(selected["error"] >= 0, "#ed7d31", "#70ad47")
    ax.bar(selected["fecha"], selected["error"], width=20, color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Error mensual del ML elegido (real − predicción)", ylabel="Error (visitantes)", xlabel="Mes")
    save_figure(fig, OUTPUTS["predictions"] / "errores_mensuales_ml.png")

    ml = evaluation_metrics[evaluation_metrics["modelo"].isin(["Ridge", "RandomForest", "XGBoost"])]
    pivot = ml.pivot(index="experimento", columns="modelo", values="MAE")
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set(title="Comparación de algoritmos por experimento", ylabel="MAE (visitantes)", xlabel="Experimento")
    ax.tick_params(axis="x", rotation=35)
    save_figure(fig, OUTPUTS["experiment"] / "algoritmos_por_experimento.png")

    phases = metrics[
        metrics["modelo"].isin(["Ridge", "RandomForest", "XGBoost"])
        & (metrics["n"] == metrics["n_esperado"])
    ]
    phase_pivot = phases.pivot_table(index=["experimento", "modelo"], columns="fase", values="MAE")
    phase_pivot.to_csv(OUTPUTS["experiment"] / "comparacion_validacion_evaluacion.csv")


# Calcula y exporta medidas descriptivas de importancia de las variables.
def explain_models(
    data: pd.DataFrame,
    features: pd.DataFrame,
    groups: dict[str, list[str]],
    selected_experiment: str,
    selected_algorithm: str,
) -> None:
    columns = groups[selected_experiment]
    training = features.loc[:"2023-11-01", columns].dropna().index
    test = EVALUATION_DATES
    rows = []
    for algorithm in ("Ridge", "RandomForest", "XGBoost"):
        estimator = build_model(algorithm, selected_experiment == "E08_seleccion")
        estimator.fit(features.loc[training, columns], data.loc[training, Y])
        permutation = permutation_importance(
            estimator,
            features.loc[test, columns],
            data.loc[test, Y],
            scoring="neg_mean_absolute_error",
            n_repeats=10,
            random_state=SEED,
            n_jobs=MAX_THREADS,
        )
        for variable, value, deviation in zip(
            columns, permutation.importances_mean, permutation.importances_std
        ):
            rows.append(
                {
                    "modelo": algorithm,
                    "metodo": "permutacion_aumento_MAE",
                    "variable": variable,
                    "valor": value,
                    "desviacion": deviation,
                }
            )

        selected_columns = columns
        if selected_experiment == "E08_seleccion":
            selector = next(
                step for _, step in estimator.steps if isinstance(step, SelectKBest)
            )
            selected_columns = list(np.asarray(columns)[selector.get_support()])
        final_estimator = estimator.steps[-1][1]
        if algorithm == "Ridge":
            values = final_estimator.coef_
            method = "coeficiente_estandarizado"
        else:
            values = final_estimator.feature_importances_
            method = "importancia_interna"
        for variable, value in zip(selected_columns, values):
            rows.append(
                {
                    "modelo": algorithm,
                    "metodo": method,
                    "variable": variable,
                    "valor": value,
                    "desviacion": np.nan,
                }
            )

    importance = pd.DataFrame(rows)
    importance["valor_absoluto"] = importance["valor"].abs()
    importance.sort_values(
        ["modelo", "metodo", "valor_absoluto"], ascending=[True, True, False]
    ).to_csv(OUTPUTS["importance"] / "importancia_variables.csv", index=False)

    chosen = importance[
        (importance["modelo"] == selected_algorithm)
        & (importance["metodo"] == "permutacion_aumento_MAE")
    ].nlargest(12, "valor")
    fig, ax = plt.subplots(figsize=(9, 6))
    ordered = chosen.sort_values("valor")
    ax.barh(ordered["variable"], ordered["valor"], color="#4472c4")
    ax.set(
        title=f"Importancia por permutación: {selected_algorithm} / {selected_experiment}",
        xlabel="Aumento del MAE al permutar (predictivo, no causal)",
    )
    save_figure(fig, OUTPUTS["importance"] / "importancia_permutacion_modelo_elegido.png")


# Entrena el modelo seleccionado, lo guarda y verifica que pueda recargarse correctamente.
def export_and_verify_model(
    data: pd.DataFrame,
    features: pd.DataFrame,
    groups: dict[str, list[str]],
    selected_experiment: str,
    selected_algorithm: str,
) -> None:
    columns = groups[selected_experiment]
    training = features.loc[:"2025-12-01", columns].dropna().index
    estimator = build_model(selected_algorithm, selected_experiment == "E08_seleccion")
    estimator.fit(features.loc[training, columns], data.loc[training, Y])
    payload = {
        "modelo": estimator,
        "columnas": columns,
        "ultimo_entrenamiento": str(training[-1].date()),
        "rezago_meses": 2,
        "experimento": selected_experiment,
        "algoritmo": selected_algorithm,
        "semilla": SEED,
    }
    model_path = OUTPUTS["models"] / "modelo_ml_seleccionado.joblib"
    dump(payload, model_path)
    restored = load(model_path)
    sample_date = pd.Timestamp("2025-12-01")
    original_prediction = float(estimator.predict(features.loc[[sample_date], columns])[0])
    restored_prediction = float(restored["modelo"].predict(features.loc[[sample_date], columns])[0])
    verification = {
        "archivo": str(model_path.relative_to(PROJECT_DIR)),
        "recarga_correcta": bool(np.isfinite(restored_prediction)),
        "prediccion_original": original_prediction,
        "prediccion_recargada": restored_prediction,
        "diferencia_absoluta": abs(original_prediction - restored_prediction),
        "columnas_coinciden": restored["columnas"] == columns,
    }
    (OUTPUTS["models"] / "verificacion_recarga.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if verification["diferencia_absoluta"] > 1e-9:
        raise RuntimeError("El modelo recargado no reproduce la predicción original.")


# Redacta y guarda el resumen científico de los resultados obtenidos.
def write_scientific_summary(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    selected_experiment: str,
    selected_algorithm: str,
    elapsed: float,
    peak_mib: float,
) -> str:
    validation = metrics[
        (metrics["fase"] == "validacion")
        & (metrics["experimento"] == selected_experiment)
        & (metrics["modelo"] == selected_algorithm)
    ].iloc[0]
    evaluation = metrics[
        (metrics["fase"] == "evaluacion")
        & (metrics["experimento"] == selected_experiment)
        & (metrics["modelo"] == selected_algorithm)
    ].iloc[0]
    best_overall = metrics[
        (metrics["fase"] == "evaluacion")
        & (metrics["n"] == metrics["n_esperado"])
    ].sort_values("MAE").iloc[0]
    evaluation_comparison = comparison[
        (comparison["fase"] == "evaluacion")
        & (comparison["modelo"] == selected_algorithm)
    ]
    lines = [
        "RESUMEN CIENTÍFICO DE RESULTADOS",
        "=" * 68,
        f"ML elegido exclusivamente en validación 2020-2023: {selected_experiment} / {selected_algorithm}.",
        f"MAE de validación del ML elegido: {validation.MAE:.2f} visitantes.",
        f"MAE retrospectivo 2024-2025 del ML elegido: {evaluation.MAE:.2f} visitantes.",
        f"Mejor resultado retrospectivo global: {best_overall.experimento} / {best_overall.modelo}, MAE {best_overall.MAE:.2f}.",
        "",
        "Aporte de variables externas para el mismo algoritmo (positivo = mejora frente a E01):",
    ]
    for row in evaluation_comparison.itertuples():
        lines.append(
            f"- {row.experimento}: {row.mejora_pct_frente_historial:.2f}% "
            f"(diferencia MAE {row.diferencia_MAE:+.2f})."
        )
    lines.extend(
        [
            "",
            "Interpretación:",
            "- Las diferencias comparan el mismo algoritmo y los mismos 24 meses.",
            "- Una correlación o importancia alta no demuestra causalidad.",
            "- La evaluación 2024-2025 es retrospectiva y no una prueba independiente.",
            "- Las variables externas se rezagan dos meses salvo el calendario conocido; este rezago es un supuesto de simulación.",
            "- Los ceros publicados se conservan. Los datos aeroportuarios recientes y la equivalencia Parque/Explanada requieren cotejo.",
            f"- Tiempo total: {elapsed:.1f} s. Pico de RAM: {peak_mib:.1f} MiB.",
        ]
    )
    text = "\n".join(lines) + "\n"
    (OUTPUTS["report"] / "resumen_resultados.txt").write_text(text, encoding="utf-8")
    return text


# Ejecuta en orden todas las etapas de auditoría, análisis, entrenamiento y exportación.
def main() -> None:
    total_start = time.perf_counter()
    print("=" * 68)
    print("PROYECTO DE INVESTIGACIÓN - SEMINARIO II")
    print("Predicción de afluencia turística en Saqsaywaman")
    print("=" * 68)

    heading(1, "CONFIGURACIÓN DEL ENTORNO")
    configure_project()

    heading(2, "CARGA Y VALIDACIÓN DEL DATASET")
    data = load_and_audit()

    heading(3, "ANÁLISIS EXPLORATORIO")
    exploratory_analysis(data)
    print("Gráficos y tablas descriptivas exportados.")

    heading(4, "INGENIERÍA DE CARACTERÍSTICAS")
    features, groups, descriptions = build_features(data, lag=2)
    print(f"Experimentos definidos: {len(groups)} | Rezago simulado: t-2.")

    heading(5, "VALIDACIÓN TEMPORAL")
    print("Ventana expansiva: entrenamiento inicial 2009-2019; validación 2020-2023.")
    validation_predictions = evaluate(
        data, features, groups, VALIDATION_DATES, "validacion"
    )
    validation_metrics = calculate_metrics(validation_predictions)
    eligible = validation_metrics[
        validation_metrics["modelo"].isin(["Ridge", "RandomForest", "XGBoost"])
        & (validation_metrics["n"] == len(VALIDATION_DATES))
    ].sort_values("MAE")
    if eligible.empty:
        raise RuntimeError("Ningún modelo ML completó todos los meses de validación.")
    selected = eligible.iloc[0]
    selected_experiment = str(selected["experimento"])
    selected_algorithm = str(selected["modelo"])
    print(
        f"ML elegido sin consultar 2024-2025: "
        f"{selected_experiment} / {selected_algorithm} (MAE {selected.MAE:.2f})."
    )

    heading(6, "ENTRENAMIENTO Y EVALUACIÓN RETROSPECTIVA")
    evaluation_predictions = evaluate(
        data, features, groups, EVALUATION_DATES, "evaluacion"
    )

    heading(7, "EXPERIMENTACIÓN CON VARIABLES EXTERNAS")
    predictions = pd.concat(
        [validation_predictions, evaluation_predictions], ignore_index=True
    )
    metrics = calculate_metrics(predictions)
    comparison = compare_experiments(predictions)
    predictions.to_csv(OUTPUTS["predictions"] / "predicciones_todas.csv", index=False)
    metrics.to_csv(OUTPUTS["experiment"] / "metricas_modelos.csv", index=False)
    comparison.to_csv(
        OUTPUTS["experiment"] / "aporte_variables_vs_historial.csv", index=False
    )
    sensitivity, uncertainty = robustness_analysis(predictions)
    states = (
        predictions.groupby(["fase", "estado"])
        .size()
        .rename("cantidad")
        .reset_index()
    )
    states.to_csv(OUTPUTS["experiment"] / "estado_ajustes.csv", index=False)
    print("Comparaciones pareadas, sensibilidad pandemica e incertidumbre generadas.")

    heading(8, "COMPARACIÓN Y EXPLICACIÓN DE RESULTADOS")
    evaluation_table = metrics[
        (metrics["fase"] == "evaluacion")
        & (metrics["n"] == metrics["n_esperado"])
    ].sort_values("MAE")
    print(
        evaluation_table[
            ["experimento", "modelo", "n", "MAE", "RMSE", "WAPE_pct", "MASE"]
        ].head(12).to_string(index=False, float_format=lambda value: f"{value:.2f}")
    )
    create_result_plots(
        predictions, metrics, selected_experiment, selected_algorithm
    )
    explain_models(
        data, features, groups, selected_experiment, selected_algorithm
    )

    heading(9, "EXPORTACIÓN DE RESULTADOS")
    export_and_verify_model(
        data, features, groups, selected_experiment, selected_algorithm
    )

    elapsed = time.perf_counter() - total_start
    process_info = psutil.Process().memory_info()
    rss_mib = process_info.rss / 1024**2
    if sys.platform.startswith("linux"):
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    else:
        peak_mib = getattr(process_info, "peak_wset", process_info.rss) / 1024**2
    resource_report = pd.DataFrame(
        [
            {
                "segundos": elapsed,
                "RSS_final_MiB": rss_mib,
                "RSS_pico_MiB": peak_mib,
                "maximo_hilos": MAX_THREADS,
                "GPU_desactivada": True,
                "limite_AS_GiB_linux": MEMORY_LIMIT_GIB,
                "limite_AS_activo": RESOURCE_LIMIT_ACTIVE,
                "modelos_ajustados": len(predictions),
            }
        ]
    )
    resource_report.to_csv(OUTPUTS["report"] / "recursos_utilizados.csv", index=False)

    heading(10, "CONCLUSIONES Y RESUMEN FINAL")
    summary = write_scientific_summary(
        metrics,
        comparison,
        selected_experiment,
        selected_algorithm,
        elapsed,
        peak_mib,
    )
    print(summary)
    print(f"Resultados organizados en: {OUTPUT_ROOT.relative_to(PROJECT_DIR)}/")


if __name__ == "__main__":
    try:
        with threadpool_limits(limits=MAX_THREADS):
            main()
    except Exception as error:
        print(f"\n[ERROR] La experimentación no pudo completarse: {error}", file=sys.stderr)
        raise
