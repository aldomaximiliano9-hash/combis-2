"""Dashboard INC-2505 · Combis (dataset reducido) con privacidad por diseño."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import analisis as an

st.set_page_config(page_title="Combis (reducido + privacidad)", page_icon="🚐", layout="wide")
INK, ACCENT, OK, GRIS, CLARO = "#1C2733", "#C2410C", "#0F766E", "#B8B2A7", "#E4DFD5"
st.markdown("<style>@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;800&family=IBM+Plex+Sans:wght@400;500&display=swap'); html, body, [class*=\"css\"] { font-family: 'IBM Plex Sans', sans-serif; } h1, h2, h3 { font-family: 'Archivo', sans-serif; color: #1C2733; } .block-container { padding-top: 2rem; max-width: 1250px; } .kpi { background:#fff; border:1px solid #E4DFD5; border-left:5px solid #1C2733; border-radius:6px; padding:14px 16px; } .kpi.alerta { border-left-color:#C2410C; } .kpi.ok { border-left-color:#0F766E; } .kpi .v { font-family:'Archivo'; font-weight:800; font-size:2rem; line-height:1.1; } .kpi .t { font-size:.85rem; color:#5B6672; } .kpi .m { font-size:.8rem; margin-top:4px; } .lema { font-size:1.05rem; color:#3B4754; margin-bottom:.4rem; }</style>", unsafe_allow_html=True)

def fig_base(fig, titulo, alto=380):
    fig.update_layout(title=dict(text=titulo, x=0, font=dict(size=16, family="Archivo")), height=alto, margin=dict(l=10, r=10, t=60, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="IBM Plex Sans", color=INK), legend=dict(orientation="h", y=-0.18))
    fig.update_xaxes(showgrid=False, linecolor=CLARO)
    fig.update_yaxes(gridcolor=CLARO, zeroline=False)
    return fig

def kpi(col, titulo, valor, meta, clase=""):
    col.markdown(f'<div class="kpi {clase}"><div class="t">{titulo}</div><div class="v">{valor}</div><div class="m">{meta}</div></div>', unsafe_allow_html=True)

def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

@st.cache_data
def preparar():
    raw = an.cargar_crudo()
    lim, bit = an.limpiar(raw)
    priv = an.resumen_privacidad(lim)
    return raw, lim, bit, priv

raw, lim, bit, priv = preparar()

st.sidebar.header("Filtros")
rutas_sel = st.sidebar.multiselect("Ruta", sorted(raw["ruta"].unique()), default=sorted(raw["ruta"].unique()))
franjas_sel = st.sidebar.multiselect("Franja horaria", an.ORDEN_FRANJA, default=an.ORDEN_FRANJA)
dias_sel = st.sidebar.multiselect("Tipo de día", ["Entre semana", "Fin de semana"], default=["Entre semana", "Fin de semana"])
auditar_pii = st.sidebar.toggle("Auditar PII vs anonimización (U1)", value=False)
st.sidebar.caption(f"Dataset reducido: {len(raw)} viajes · sin PII directa en descarga.")

df_anon = lim.drop(columns=an.COLS_PII_DIRECTA, errors="ignore")
st.sidebar.download_button(
    "Descargar viajes limpios anonimizados (CSV)",
    df_anon.to_csv(index=False).encode("utf-8"),
    "viajes_combis_limpios_anon.csv",
    "text/csv"
)

if not (rutas_sel and franjas_sel and dias_sel):
    st.warning("Selecciona al menos una opción en Ruta, Franja horaria y Tipo de día.")
    st.stop()

mask = raw["ruta"].isin(rutas_sel) & raw["franja"].isin(franjas_sel) & raw["tipo_dia"].isin(dias_sel)
raw_f, lim_f = raw[mask], lim[mask]

st.title("Combis (dataset reducido) con privacidad por diseño")
st.markdown('<div class="lema"><b>Pregunta de decisión:</b> ¿dónde reasignar unidades para cumplir la meta de 5 min de retraso protegiendo los datos de operadores? · <i>Datos simulados (240 viajes, semilla 2505)</i></div>', unsafe_allow_html=True)

ret_m = lim_f["retraso_c"].mean()
dentro = lim_f["dentro_meta"].mean() * 100
pas_m = lim_f["pasajeros_c"].mean()

c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Retraso medio limpio", f"{ret_m:.1f} min", f"Meta <= {an.META_RETRASO:.0f} min", "ok" if ret_m <= an.META_RETRASO else "alerta")
kpi(c2, "Viajes en meta", f"{dentro:.0f} %", "Objetivo >= 85 %", "ok" if dentro >= 85 else "alerta")
kpi(c3, "Pasajeros medios", f"{pas_m:.1f}", f"{len(lim_f)} viajes filtrados", "")
kpi(c4, "k-Anonimato mínimo", f"k = {priv['k_anonimato_min']}", f"{priv['operadores_hash']} hashes · sin PII en CSV", "ok" if priv["k_anonimato_min"] >= 3 else "alerta")

st.divider()

t0, t1, t2, t3, t4, t5, t6 = st.tabs([
    "Resumen ejecutivo", "U1 · Situación y privacidad", "U2 · Descriptiva",
    "U3 · Limpieza", "U4 · Inferencia", "U5 · Segmentación", "U6 · Decisión"
])

with t0:
    st.subheader("Resumen ejecutivo")
    res_r = lim_f.groupby("ruta", as_index=False)["retraso_c"].mean().sort_values("retraso_c")
    fig0 = go.Figure(go.Bar(
        x=res_r["retraso_c"], y=res_r["ruta"], orientation="h",
        marker_color=[ACCENT if r > an.META_RETRASO else OK for r in res_r["retraso_c"]],
        text=[f"{v:.1f} min" for v in res_r["retraso_c"]], textposition="outside"
    ))
    st.plotly_chart(fig_base(fig0, "Retraso medio limpio por ruta (min)", 320), use_container_width=True)

with t1:
    st.subheader("Unidad 1 · Privacidad por diseño en viajes de combis")
    st.markdown("- **Seudonimización:** `operador_hash` usa SHA-256 con sal (`INC-2505-itc-priv`) en lugar de `operador_raw`.")
    st.markdown("- **Enmascaramiento:** `telefono_mask` expone solo los últimos 4 dígitos.")
    st.markdown(f"- **Generalización (k-anonimato):** `edad_raw` se agrupa en `cohorte_edad` (mínimo **k = {priv['k_anonimato_min']}**).")
    if auditar_pii:
        a_col, b_col = st.columns(2)
        a_col.dataframe(raw[["viaje_id", "operador_raw", "telefono_raw", "edad_raw"]].head(6), use_container_width=True)
        b_col.dataframe(lim[["viaje_id", "operador_hash", "telefono_mask", "cohorte_edad"]].head(6), use_container_width=True)
    else:
        st.dataframe(lim[["viaje_id", "fecha", "ruta", "franja", "operador_hash", "telefono_mask", "cohorte_edad", "pasajeros_c", "retraso_c"]].head(8), use_container_width=True)

with t2:
    st.subheader("Unidad 2 · Descriptiva y Tukey")
    d_ret = an.descriptivas(lim_f["retraso_c"])
    d_pas = an.descriptivas(lim_f["pasajeros_c"])
    st.dataframe(pd.DataFrame([d_ret, d_pas], index=["Retraso limpio (min)", "Pasajeros limpios"]).round(2), use_container_width=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Box(y=raw_f["retraso_min"], name="Retraso bruto", marker_color=ACCENT))
    fig2.add_trace(go.Box(y=lim_f["retraso_c"], name="Retraso limpio", marker_color=OK))
    st.plotly_chart(fig_base(fig2, "Retraso bruto vs limpio", 340), use_container_width=True)

with t3:
    st.subheader("Unidad 3 · Limpieza y escalado")
    st.dataframe(an.tabla_calidad(raw), use_container_width=True)
    st.write("Bitácora:", bit)
    st.dataframe(lim[["viaje_id", "operador_hash", "pasajeros_c", "retraso_c", "pasajeros_z", "retraso_z", "indice_presion"]].head(8).round(2), use_container_width=True)

with t4:
    st.subheader("Unidad 4 · Prueba t y regresión lineal")
    pico = lim[lim.es_pico == "Hora pico"]["retraso_c"]
    fuera = lim[lim.es_pico == "Fuera de pico"]["retraso_c"]
    rt = an.prueba_t(pico, fuera)
    rr = an.regresion(lim["pasajeros_c"], lim["retraso_c"])
    st.write(f"**Prueba t (Pico vs Fuera de pico):** t = {rt['t']:.2f} (gl={rt['gl']}), p = {pv(rt['p'])}, IC 95 % = [{rt['ic'][0]:.2f}, {rt['ic'][1]:.2f}] min.")
    st.write(f"**Regresión (Retraso ~ Pasajeros):** pendiente = {rr['pendiente']:.3f}, r = {rr['r']:.3f}, R² = {rr['r2']:.3f}, p = {pv(rr['p'])}.")
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=rr["x"], y=rr["y"], mode="markers", name="Viajes", marker=dict(color=OK, opacity=0.6)))
    fig4.add_trace(go.Scatter(x=rr["x"], y=rr["pred"], mode="lines", name="OLS", line=dict(color=ACCENT, width=3)))
    st.plotly_chart(fig_base(fig4, "Pasajeros limpios vs retraso limpio", 350), use_container_width=True)

with t5:
    st.subheader("Unidad 5 · K-means y silueta")
    df_sil = an.evaluar_k(lim)
    k_opt = int(df_sil.loc[df_sil["silueta"].idxmax(), "k"])
    k_sel = st.slider("Clústeres (k)", min_value=2, max_value=6, value=min(3, k_opt) if k_opt >= 2 else 3)
    seg_df, sil_val = an.segmentar(lim, k_sel)
    st.write(f"**Silueta (k = {k_sel}):** {sil_val:.3f} (óptimo en k = {k_opt}).")
    fig5 = go.Figure()
    for nombre, grp in seg_df.groupby("segmento"):
        fig5.add_trace(go.Scatter(x=grp["pasajeros_c"], y=grp["retraso_c"], mode="markers", name=nombre, marker=dict(opacity=0.72)))
    st.plotly_chart(fig_base(fig5, "Segmentos K-means", 360), use_container_width=True)

with t6:
    st.subheader("Unidad 6 · Plan de acción")
    filas = [{"Segmento": k, "Acción": v[0], "Responsable": v[1], "Plazo": v[2], "Meta": v[3]} for k, v in an.ACCIONES.items()]
    st.table(pd.DataFrame(filas))
