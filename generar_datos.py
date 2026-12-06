"""Generador del dataset SIMULADO y reducido de viajes de combis con privacidad por diseño."""
import hashlib
import os
import numpy as np
import pandas as pd

SEMILLA = 2505
SAL = "INC-2505-itc-priv"
N_VIAJES = 240          # dataset reducido para carga rápida y revisión ágil
rng = np.random.default_rng(SEMILLA)

RUTAS = {
    "R1 Centro–Tecnológico": (6.0,  24, 1.00, 0.8, 0.22),
    "R2 Centro–Oaxtepec":    (12.0, 32, 0.95, 1.2, 0.22),
    "R3 Centro–Yautepec":    (22.0, 40, 1.15, 2.0, 0.20),
    "R4 Centro–Anenecuilco": (9.0,  26, 0.55, 8.0, 0.18),
    "R5 Centro–Mercado":     (4.0,  20, 1.05, 1.0, 0.18),
}
FRANJAS = {
    "Pico mañana": (6, 9),
    "Valle":       (9, 14),
    "Pico tarde":  (14, 19),
    "Noche":       (19, 22),
}
PESO_FRANJA = {"Pico mañana": 0.26, "Valle": 0.24, "Pico tarde": 0.34, "Noche": 0.16}
BASE_PAS = {"Pico mañana": 31, "Valle": 15, "Pico tarde": 34, "Noche": 11}
UNIDADES = {"Pico mañana": 5, "Valle": 4, "Pico tarde": 5, "Noche": 3}
COHORTES = ["22-29 años", "30-39 años", "40-49 años", "50+ años"]

fechas = pd.date_range("2026-10-26", "2026-11-22")
rutas = list(RUTAS)
filas = []
for i in range(1, N_VIAJES + 1):
    ruta = rng.choice(rutas, p=[RUTAS[r][4] for r in rutas])
    franja = rng.choice(list(FRANJAS), p=[PESO_FRANJA[f] for f in FRANJAS])
    fecha = pd.Timestamp(rng.choice(fechas))
    fin_sem = fecha.dayofweek >= 5
    h0, h1 = FRANJAS[franja]
    hora = int(rng.integers(h0, h1))
    minuto = int(rng.integers(0, 60))
    km, vprog, demanda, rbase, _ = RUTAS[ruta]
    prog = km / vprog * 60
    pas = BASE_PAS[franja] * demanda * (0.70 if fin_sem else 1.0)
    if fin_sem and franja.startswith("Pico"):
        pas *= 0.75
    pas = max(3, rng.normal(pas, 4.5))
    unidades = int(np.clip(round(UNIDADES[franja] * (1.2 if demanda > 1.1 else 0.8 if demanda < 0.7 else 1.0)), 2, 8))
    incidencia = "Ninguna"
    retraso = rbase + max(0.0, (pas / max(unidades, 1) - 5.5) * 0.45) + rng.normal(0, 1.4)
    if ruta.startswith("R4") and rng.random() < 0.25:
        retraso += rng.uniform(5.0, 14.0)
        incidencia = "Obra vial / tráfico"
    elif rng.random() < 0.06:
        retraso += rng.uniform(8.0, 18.0)
        incidencia = "Evento extraordinario"
    retraso = max(retraso, -2.0)
    op_num = int(rng.integers(1, 13))
    op_raw = f"OP-{op_num:03d}"
    tel_raw = f"735-{int(rng.integers(100, 999))}-{int(rng.integers(1000, 9999))}"
    edad_op = int(rng.integers(22, 60))
    operador_hash = hashlib.sha256(f"{SAL}:{op_raw}".encode("utf-8")).hexdigest()[:10]
    telefono_mask = f"***-***-{tel_raw[-4:]}"
    if edad_op < 30:
        cohorte_edad = "22-29 años"
    elif edad_op < 40:
        cohorte_edad = "30-39 años"
    elif edad_op < 50:
        cohorte_edad = "40-49 años"
    else:
        cohorte_edad = "50+ años"
    filas.append(dict(
        viaje_id=i, fecha=fecha.date().isoformat(), hora=f"{hora:02d}:{minuto:02d}",
        tipo_dia="Fin de semana" if fin_sem else "Entre semana",
        franja=franja, ruta=ruta, distancia_km=km, tiempo_programado_min=round(prog, 1),
        unidades_en_servicio=unidades, operador_raw=op_raw, telefono_raw=tel_raw, edad_raw=edad_op,
        operador_hash=operador_hash, telefono_mask=telefono_mask, cohorte_edad=cohorte_edad,
        pasajeros=round(pas), retraso_min=round(retraso, 1), incidencia=incidencia,
    ))

df = pd.DataFrame(filas)
idx = rng.choice(df.index, size=max(2, int(0.015 * N_VIAJES)), replace=False)
df.loc[idx, "pasajeros"] = rng.integers(250, 999, size=len(idx))
p_na = np.where(df["ruta"].str.startswith("R3"), 0.14, 0.05)
df.loc[rng.random(N_VIAJES) < p_na, "pasajeros"] = np.nan
df.loc[rng.random(N_VIAJES) < 0.035, "retraso_min"] = np.nan

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "viajes_combis_raw.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df.to_csv(out_path, index=False)
print("Generado:", out_path, df.shape)
