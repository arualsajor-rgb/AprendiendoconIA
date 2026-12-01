import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard EDA de marcha", page_icon="🚶", layout="wide")

N_MUESTRAS = 1000


@st.cache_data
def generar_datos(semilla: int, n: int = N_MUESTRAS) -> pd.DataFrame:
    """Genera 10 variables aleatorias (pero correlacionadas) de marcha humana."""
    rng = np.random.default_rng(semilla)

    cadencia = np.clip(rng.normal(110, 10, n), 70, 140)  # pasos/min
    longitud_zancada = np.clip(rng.normal(1.30, 0.15, n), 0.7, 1.8)  # m
    velocidad = longitud_zancada * cadencia / 120 + rng.normal(0, 0.05, n)  # m/s
    tiempo_zancada = 120 / cadencia + rng.normal(0, 0.02, n)  # s
    ancho_paso = np.clip(rng.normal(10, 2, n), 4, 18)  # cm
    flexion_rodilla = rng.normal(60, 5, n) + 5 * (velocidad - 1.4)  # grados
    flexion_cadera = rng.normal(30, 4, n) + 8 * (longitud_zancada - 1.3)  # grados
    dorsiflexion_tobillo = rng.normal(12, 3, n)  # grados
    fase_apoyo = rng.normal(62, 1.5, n) - 4 * (velocidad - 1.4)  # % del ciclo
    simetria = np.clip(rng.normal(97, 2.5, n), 80, 100)  # %

    return pd.DataFrame(
        {
            "cadencia_pasos_min": cadencia,
            "longitud_zancada_m": longitud_zancada,
            "velocidad_m_s": velocidad,
            "tiempo_zancada_s": tiempo_zancada,
            "ancho_paso_cm": ancho_paso,
            "flexion_rodilla_deg": flexion_rodilla,
            "flexion_cadera_deg": flexion_cadera,
            "dorsiflexion_tobillo_deg": dorsiflexion_tobillo,
            "fase_apoyo_pct": fase_apoyo,
            "simetria_pct": simetria,
        }
    ).round(3)


# ----------------------------- Barra lateral -----------------------------
st.sidebar.header("⚙️ Configuración")
semilla = st.sidebar.number_input("Semilla aleatoria", min_value=0, value=42, step=1)
if st.sidebar.button("🎲 Semilla nueva"):
    semilla = int(np.random.default_rng().integers(0, 100_000))
    st.sidebar.info(f"Usa la semilla {semilla} para reproducir estos datos.")

df = generar_datos(int(semilla))

columnas = list(df.columns)
st.sidebar.download_button(
    "⬇️ Descargar CSV",
    df.to_csv(index=False).encode("utf-8"),
    file_name="datos_marcha.csv",
    mime="text/csv",
)

# ------------------------------- Encabezado -------------------------------
st.title("🚶 Dashboard EDA de datos de marcha")
st.caption(
    f"Datos sintéticos generados aleatoriamente · {df.shape[0]} muestras × "
    f"{df.shape[1]} columnas · semilla = {int(semilla)}"
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Velocidad media", f"{df['velocidad_m_s'].mean():.2f} m/s")
m2.metric("Cadencia media", f"{df['cadencia_pasos_min'].mean():.1f} pasos/min")
m3.metric("Longitud de zancada", f"{df['longitud_zancada_m'].mean():.2f} m")
m4.metric("Simetría media", f"{df['simetria_pct'].mean():.1f} %")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Datos", "📊 Estadísticas", "📈 Distribuciones", "🔗 Correlaciones", "⏱️ Serie y dispersión"]
)

# --------------------------------- Datos ---------------------------------
with tab1:
    st.subheader("Vista de los datos")
    filas = st.slider("Filas a mostrar", 5, 100, 10)
    st.dataframe(df.head(filas), use_container_width=True)
    c1, c2 = st.columns(2)
    c1.write("**Tipos de datos**")
    c1.dataframe(df.dtypes.astype(str).rename("tipo"), use_container_width=True)
    c2.write("**Valores nulos por columna**")
    c2.dataframe(df.isna().sum().rename("nulos"), use_container_width=True)

# ------------------------------ Estadísticas ------------------------------
with tab2:
    st.subheader("Estadística descriptiva")
    desc = df.describe().T
    desc["asimetría"] = df.skew()
    desc["curtosis"] = df.kurt()
    st.dataframe(desc.round(3), use_container_width=True)

# ----------------------------- Distribuciones -----------------------------
with tab3:
    st.subheader("Distribución de una variable")
    var = st.selectbox("Variable", columnas, key="hist_var")
    bins = st.slider("Número de bins", 10, 100, 30)
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        px.histogram(df, x=var, nbins=bins, marginal="rug", title=f"Histograma de {var}"),
        use_container_width=True,
    )
    c2.plotly_chart(
        px.box(df, y=var, points="outliers", title=f"Boxplot de {var}"),
        use_container_width=True,
    )

# ------------------------------ Correlaciones -----------------------------
with tab4:
    st.subheader("Matriz de correlación")
    metodo = st.radio("Método", ["pearson", "spearman"], horizontal=True)
    corr = df.corr(method=metodo)
    st.plotly_chart(
        px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        ),
        use_container_width=True,
    )

# ------------------------- Serie temporal y scatter ------------------------
with tab5:
    st.subheader("Serie por muestra")
    var_serie = st.selectbox("Variable", columnas, key="serie_var")
    ventana = st.slider("Ventana de media móvil", 1, 100, 20)
    serie = df[[var_serie]].copy()
    serie["muestra"] = serie.index
    serie["media_movil"] = serie[var_serie].rolling(ventana, min_periods=1).mean()
    st.plotly_chart(
        px.line(serie, x="muestra", y=[var_serie, "media_movil"]),
        use_container_width=True,
    )

    st.subheader("Diagrama de dispersión")
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("Eje X", columnas, index=1)
    y = c2.selectbox("Eje Y", columnas, index=2)
    color = c3.selectbox("Color", columnas, index=9)
    st.plotly_chart(
        px.scatter(df, x=x, y=y, color=color, opacity=0.7, trendline=None),
        use_container_width=True,
    )
