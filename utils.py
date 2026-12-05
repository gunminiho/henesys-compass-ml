"""Funciones compartidas por las dos páginas de la app: cargar datos/modelos y armar la fila de entrada."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent


@st.cache_resource          # se carga una sola vez, no en cada clic
def cargar_modelos():
    return {
        "regresion": joblib.load(BASE / "models/regresion.joblib"),
        "regresion_lineal": joblib.load(BASE / "models/regresion_lineal.joblib"),
        "clasificacion": joblib.load(BASE / "models/clasificacion.joblib"),
        "clasificacion_logistica": joblib.load(BASE / "models/clasificacion_logistica.joblib"),
        "info_reg": joblib.load(BASE / "models/regresion_info.joblib"),
        "info_clf": joblib.load(BASE / "models/clasificacion_info.joblib"),
    }


@st.cache_data
def cargar_datos():
    catalogo = pd.read_csv(BASE / "data/processed/catalogo_mapas.csv").fillna({"calle": ""})
    catalogo["etiqueta"] = catalogo.apply(
        lambda r: f'{r["mapa"]}  ·  {r["calle"]}' if r["calle"] else r["mapa"], axis=1)
    dataset = pd.read_csv(BASE / "data/processed/dataset.csv")
    tabla_exp = {int(k): v for k, v in json.load(open(BASE / "data/raw/tabla_exp.json", encoding="utf-8")).items()}
    return catalogo, dataset, tabla_exp


def jobs_por_clase(dataset):
    return dataset.groupby("clase")["job"].unique().apply(sorted).to_dict()


def nivel_tope_lineal(dataset, minimo=100):
    """Último nivel_central con al menos `minimo` jugadores medidos (hoy, 69). Por encima, la EXP/h real se
    aplana (los mobs del juego llegan hasta ~nivel 61), pero la regresión lineal/logística seguiría
    extrapolando hacia arriba: en mapas sin datos se les pasa como mucho este nivel."""
    n = dataset["nivel_central"].value_counts()
    return int(n[n >= minimo].index.max())


def mapas_candidatos(catalogo, nivel, minimo=10):
    """Mapas razonables para entrenar a ese nivel: mobs de hasta 12 niveles por encima y hasta 20 por debajo.
    Hoy los mobs del juego llegan hasta ~nivel 61, así que a niveles altos ese rango se queda casi vacío:
    entonces se baja el límite inferior hasta tener `minimo` mapas (los de mobs más fuertes que hay)."""
    alcanzables = catalogo[catalogo["nivel_mob"] <= nivel + 12]
    if alcanzables.empty:
        return alcanzables
    piso = nivel - 20
    if (alcanzables["nivel_mob"] >= piso).sum() < minimo:
        piso = alcanzables["nivel_mob"].nlargest(minimo).min()
    return alcanzables[alcanzables["nivel_mob"] >= piso]


def nombres_mcwo(mapa_row):
    """Los dos nombres con que puede aparecer el mapa en los datos de jugadores."""
    return {mapa_row["mapa"], f'{mapa_row["calle"]}, {mapa_row["mapa"]}'}


def fila_entrada(mapa_row, clase, job, modo_entrenamiento, nivel):
    """Una fila con las mismas columnas (y el mismo orden) que se usaron al entrenar.
    El modelo aprendió con `nivel_central` (centro de la ventana); aquí le pasamos el nivel real del PJ."""
    return pd.DataFrame([{
        "nivel_central": nivel,
        "nivel_mob": mapa_row["nivel_mob"],
        "dif_nivel": mapa_row["nivel_mob"] - nivel,
        "n_mobs": mapa_row["n_mobs"],
        "hp_mob": mapa_row["hp_mob"],
        "exp_mob": mapa_row["exp_mob"],
        "exp_por_hp": mapa_row["exp_mob"] / mapa_row["hp_mob"],
        "clase": clase, "job": job, "modo_entrenamiento": modo_entrenamiento,
    }])


def confianza(mapa_row, dataset, clase, job, modo_entrenamiento, nivel):
    """alta: hay jugadores parecidos medidos en este mapa · media: el mapa tiene datos, pero de otros
    personajes/niveles · baja: nadie lo ha medido (el modelo extrapola)."""
    en_mapa = dataset[dataset["mapa"].isin(nombres_mcwo(mapa_row))]
    if en_mapa.empty:
        return "baja", 0
    parecidos = en_mapa[(en_mapa["clase"] == clase) & (en_mapa["job"] == job)
                        & (en_mapa["modo_entrenamiento"] == modo_entrenamiento)
                        & ((en_mapa["nivel_central"] - nivel).abs() <= 7)]
    return ("alta" if len(parecidos) >= 3 else "media"), len(parecidos)


def formulario(catalogo, dataset, clave):
    """Elegir mapa (y ver sus mobs) + datos del personaje. Devuelve (mapa_row, clase, job, modo_entrenamiento, nivel, pulsado)."""
    st.subheader("1. Elige un mapa")
    opciones = catalogo.sort_values("nivel_mob")["etiqueta"].tolist()
    # por defecto, el mapa con más jugadores medidos (para que la demo arranque con un caso real)
    mas_medido = dataset["mapa"].value_counts().index[0]
    defecto = catalogo[catalogo.apply(lambda r: mas_medido in nombres_mcwo(r), axis=1)]["etiqueta"]
    indice = opciones.index(defecto.iloc[0]) if len(defecto) else 0
    etiqueta = st.selectbox("Mapa", opciones, index=indice, key=f"mapa_{clave}")
    m = catalogo[catalogo["etiqueta"] == etiqueta].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("Mobs en el mapa", int(m["n_mobs"]))
    c2.metric("Nivel medio de los mobs", f'{m["nivel_mob"]:.1f}')
    c3.metric("Región", m["region"] or "—")
    with st.expander("Ver los mobs del mapa", expanded=True):
        st.write(m["mobs"])
    if not m["con_datos"]:
        st.info("Nadie ha medido este mapa todavía: la predicción sale solo del modelo.")

    st.subheader("2. Tu personaje")
    jobs = jobs_por_clase(dataset)
    c1, c2 = st.columns(2)
    clase = c1.selectbox("Clase", sorted(jobs), key=f"clase_{clave}")
    job = c2.selectbox("Job", jobs[clase], key=f"job_{clave}")
    c1, c2 = st.columns(2)
    # los datos de jugadores llegan hasta ~nivel 88: más arriba el modelo no tiene en qué apoyarse
    nivel = c1.number_input("Nivel (10 - 88)", min_value=10, max_value=88, value=34, key=f"nivel_{clave}")
    modo_entrenamiento = c2.radio("Modo de entrenamiento", ["solo", "party"], horizontal=True, key=f"modo_{clave}")

    pulsado = st.button("Predecir entrenamiento", type="primary", key=f"btn_{clave}")
    return m, clase, job, modo_entrenamiento, int(nivel), pulsado
