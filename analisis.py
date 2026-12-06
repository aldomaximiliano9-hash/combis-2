"""Funciones de análisis INC-2505 · Combis ligeras con privacidad por diseño."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

META_RETRASO = 5.0
CAPACIDAD_MAX = 60
PICOS = ["Pico mañana", "Pico tarde"]
ORDEN_FRANJA = ["Pico mañana", "Valle", "Pico tarde", "Noche"]
COLS_PII_DIRECTA = ["operador_raw", "telefono_raw", "edad_raw"]
BASE = Path(__file__).resolve().parent
CSV = BASE / "data" / "viajes_combis_raw.csv"

def cargar_crudo(ruta_csv: Path = CSV) -> pd.DataFrame:
    if not Path(ruta_csv).exists():
        (BASE / "data").mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(BASE / "generar_datos.py")], cwd=BASE, check=True)
    df = pd.read_csv(ruta_csv, parse_dates=["fecha"])
    df["semana"] = "Sem " + (((df["fecha"] - df["fecha"].min()).dt.days // 7) + 1).astype(str)
    df["es_pico"] = np.where(df["franja"].isin(PICOS), "Hora pico", "Fuera de pico")
    df["pasajeros_valido"] = df["pasajeros"].where(df["pasajeros"] <= CAPACIDAD_MAX)
    return df

def resumen_privacidad(df: pd.DataFrame) -> dict:
    grupos = df.groupby(["cohorte_edad", "tipo_dia", "franja"], observed=False).size()
    k_min = int(grupos.min()) if len(grupos) else 0
    return {
        "operadores_hash": int(df["operador_hash"].nunique()),
        "k_anonimato_min": k_min,
        "clases_equivalencia": int(len(grupos)),
        "pii_excluida": COLS_PII_DIRECTA,
    }

def tabla_calidad(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    filas = [
        ("pasajeros", "Sin lectura (NaN)", int(df["pasajeros"].isna().sum())),
        ("pasajeros", f"Lectura imposible (> {CAPACIDAD_MAX})", int((df["pasajeros"] > CAPACIDAD_MAX).sum())),
        ("retraso_min", "Sin dato (GPS sin señal)", int(df["retraso_min"].isna().sum())),
    ]
    out = pd.DataFrame(filas, columns=["Variable", "Problema", "Registros"])
    out["% del total"] = (out["Registros"] / n * 100).round(1)
    return out

def descriptivas(s: pd.Series) -> dict:
    s = s.dropna()
    return dict(n=int(s.size), media=s.mean(), mediana=s.median(), desv=s.std(ddof=1), minimo=s.min(), maximo=s.max(), rango=s.max() - s.min())

def tukey(s: pd.Series) -> dict:
    s = s.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return dict(q1=q1, q3=q3, iqr=iqr, inf=q1 - 1.5 * iqr, sup=q3 + 1.5 * iqr)

def limpiar(df: pd.DataFrame):
    d = df.copy()
    bit = {}
    for col, base in [("pasajeros", "pasajeros_valido"), ("retraso_min", "retraso_min")]:
        faltan = d[base].isna()
        med_franja = d.groupby("franja")[base].transform("median")
        d[col + "_lim"] = d[base].fillna(med_franja)
        bit[f"imputados_{col}"] = int(faltan.sum())
    for col in ["pasajeros_lim", "retraso_min_lim"]:
        t = tukey(d[col])
        antes = d[col].copy()
        d[col] = d[col].clip(lower=t["inf"], upper=t["sup"])
        bit[f"capped_{col}"] = int((antes != d[col]).sum())
        bit[f"valla_{col}"] = (t["inf"], t["sup"])
    d = d.rename(columns={"pasajeros_lim": "pasajeros_c", "retraso_min_lim": "retraso_c"})
    d["velocidad_kmh"] = d["distancia_km"] / ((d["tiempo_programado_min"] + d["retraso_c"].clip(lower=-5)) / 60)
    d["pas_por_unidad"] = d["pasajeros_c"] / d["unidades_en_servicio"]
    d["dentro_meta"] = d["retraso_c"] <= META_RETRASO
    d["pasajeros_z"] = (d["pasajeros_c"] - d["pasajeros_c"].mean()) / d["pasajeros_c"].std(ddof=0)
    d["retraso_z"] = (d["retraso_c"] - d["retraso_c"].mean()) / d["retraso_c"].std(ddof=0)
    for col, nuevo in [("pasajeros_c", "pasajeros_mm"), ("retraso_c", "retraso_mm")]:
        rango = d[col].max() - d[col].min()
        d[nuevo] = (d[col] - d[col].min()) / (rango if rango > 0 else 1.0)
    d["indice_presion"] = ((d["pasajeros_mm"] + d["retraso_mm"]) / 2 * 100).round(1)
    return d, bit

def prueba_t(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.dropna(), b.dropna()
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    gl = n1 + n2 - 2
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / gl
    ee = np.sqrt(sp2 * (1 / n1 + 1 / n2))
    dif = m1 - m2
    t = dif / ee
    p = 2 * stats.t.sf(abs(t), gl)
    tc = stats.t.ppf(0.975, gl)
    return dict(n1=n1, n2=n2, m1=m1, m2=m2, s1=np.sqrt(v1), s2=np.sqrt(v2), dif=dif, t=t, gl=gl, p=p, ic=(dif - tc * ee, dif + tc * ee), d_cohen=dif / np.sqrt(sp2), levene_p=stats.levene(a, b).pvalue, asim1=stats.skew(a), asim2=stats.skew(b))

def regresion(x: pd.Series, y: pd.Series) -> dict:
    m = pd.concat([x, y], axis=1).dropna()
    xv, yv = m.iloc[:, 0].to_numpy(), m.iloc[:, 1].to_numpy()
    r = stats.linregress(xv, yv)
    gl = len(xv) - 2
    tc = stats.t.ppf(0.975, gl)
    pred = r.intercept + r.slope * xv
    res = yv - pred
    sh = stats.shapiro(res if len(res) <= 5000 else res[:5000])
    rho, p_rho = stats.spearmanr(np.abs(res), pred)
    return dict(n=len(xv), pendiente=r.slope, ordenada=r.intercept, r=r.rvalue, r2=r.rvalue ** 2, p=r.pvalue, ic_pend=(r.slope - tc * r.stderr, r.slope + tc * r.stderr), rmse=float(np.sqrt(np.mean(res ** 2))), shapiro_p=float(sh.pvalue), het_rho=float(rho), het_p=float(p_rho), pred=pred, res=res, x=xv, y=yv)

def evaluar_k(d: pd.DataFrame, ks=range(2, 8)) -> pd.DataFrame:
    X = d[["pasajeros_z", "retraso_z"]].to_numpy()
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        filas.append((k, silhouette_score(X, km.labels_), km.inertia_))
    return pd.DataFrame(filas, columns=["k", "silueta", "inercia"])

ACCIONES = {
    "Saturado y tardado": ("Subir frecuencia: reasignar combis en esta franja y ruta", "Jefatura de operaciones", "2 semanas", "Retraso medio <= 5 min"),
    "Lleno pero puntual": ("Mantener servicio actual y vigilar cada semana", "Coordinación de ruta", "Continuo", "% viajes dentro de meta >= 85 %"),
    "Lento sin demanda": ("Revisar trazado u obras viales: el retraso no viene de la carga", "Planeación y vialidad", "1 mes", "Velocidad comercial +15 %"),
    "Fluido y holgado": ("Ceder unidades hacia segmentos saturados en horas valle", "Jefatura de operaciones", "2 semanas", "Pasajeros por unidad >= 6"),
}

def nombrar(cent: pd.DataFrame, med_pas: float, med_ret: float) -> list[str]:
    nombres = []
    for _, c in cent.iterrows():
        alto_pas = c["pasajeros_c"] >= med_pas
        alto_ret = c["retraso_c"] >= med_ret
        if alto_pas and alto_ret:
            n = "Saturado y tardado"
        elif alto_pas:
            n = "Lleno pero puntual"
        elif alto_ret:
            n = "Lento sin demanda"
        else:
            n = "Fluido y holgado"
        nombres.append(n)
    vistos = {}
    for i, n in enumerate(nombres):
        vistos[n] = vistos.get(n, 0) + 1
        if nombres.count(n) > 1:
            nombres[i] = f"{n} ({vistos[n]})"
    return nombres

def segmentar(d: pd.DataFrame, k: int):
    X = d[["pasajeros_z", "retraso_z"]].to_numpy()
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    out = d.copy()
    out["etiqueta"] = km.labels_
    cent = out.groupby("etiqueta")[["pasajeros_c", "retraso_c"]].mean()
    nombres = nombrar(cent, out["pasajeros_c"].median(), out["retraso_c"].median())
    mapa = dict(zip(cent.index, nombres))
    out["segmento"] = out["etiqueta"].map(mapa)
    return out, silhouette_score(X, km.labels_)
