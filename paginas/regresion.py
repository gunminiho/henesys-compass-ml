import streamlit as st
from joblib import load
import pandas as pd
import numpy as np

# Cargar los modelos
modelos = {
    "Polynomial Regression": load("models/Polynomial Regression.joblib"),
    "Decision Tree Regressor": load("models/Decision Tree Regressor.joblib"),
    "Random Forest Regressor": load("models/Random Forest Regressor.joblib")
}

# Mapas del juego (con los datos de sus mobs) y jobs de cada clase
catalogo = pd.read_csv("data/processed/catalogo_mapas.csv").fillna({"calle": ""}).sort_values("nivel_mob")
catalogo["etiqueta"] = catalogo["mapa"] + "  ·  " + catalogo["calle"]      # hay mapas con el mismo nombre en calles distintas
dataset = pd.read_csv("data/processed/dataset.csv")

st.title("Predicción de EXP por hora")

# Formulario
etiqueta = st.selectbox("Mapa", catalogo["etiqueta"], key="mapa_reg")
mapa = catalogo[catalogo["etiqueta"] == etiqueta].iloc[0]
st.caption(f"Mobs: {mapa['mobs']}")

clase = st.selectbox("Clase", sorted(dataset["clase"].unique()), key="clase_reg")
job = st.selectbox("Job", sorted(dataset[dataset["clase"] == clase]["job"].unique()), key="job_reg")
nivel = st.number_input("Nivel (10 - 88)", min_value=10, max_value=88, value=34, key="nivel_reg")
modo = st.radio("Modo de entrenamiento", ["solo", "party"], horizontal=True, key="modo_reg")

if st.button("Predecir con los modelos"):
    input_data = pd.DataFrame({
        "nivel_central": [nivel],
        "n_mobs": [mapa["n_mobs"]],
        "nivel_mob": [mapa["nivel_mob"]],
        "hp_mob": [mapa["hp_mob"]],
        "exp_mob": [mapa["exp_mob"]],
        "dif_nivel": [mapa["nivel_mob"] - nivel],
        "exp_por_hp": [mapa["exp_mob"] / mapa["hp_mob"]],
        "clase": [clase],
        "job": [job],
        "modo_entrenamiento": [modo]
    })

    resultados = []
    for nombre_modelo, modelo in modelos.items():
        pred = np.expm1(modelo.predict(input_data))      # el modelo predice log(1 + EXP/h)
        resultados.append({"Modelo": nombre_modelo, "EXP por hora": f"{pred[0]:,.0f}"})

    st.subheader("Resultados de la predicción")
    st.table(pd.DataFrame(resultados))
