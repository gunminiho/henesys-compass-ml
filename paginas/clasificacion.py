import streamlit as st
from joblib import load
import pandas as pd

# Cargar los modelos
modelos = {
    "Logistic Regression": load("models/Logistic Regression.joblib"),
    "Decision Tree Classifier": load("models/Decision Tree Classifier.joblib"),
    "Random Forest Classifier": load("models/Random Forest Classifier.joblib")
}

# Mapas del juego (con los datos de sus mobs) y jobs de cada clase
catalogo = pd.read_csv("data/processed/catalogo_mapas.csv").fillna({"calle": ""}).sort_values("nivel_mob")
catalogo["etiqueta"] = catalogo["mapa"] + "  ·  " + catalogo["calle"]      # hay mapas con el mismo nombre en calles distintas
dataset = pd.read_csv("data/processed/dataset.csv")

st.title("¿Este mapa es recomendado para mí?")

# Formulario
etiqueta = st.selectbox("Mapa", catalogo["etiqueta"], key="mapa_clf")
mapa = catalogo[catalogo["etiqueta"] == etiqueta].iloc[0]
st.caption(f"Mobs: {mapa['mobs']}")

clase = st.selectbox("Clase", sorted(dataset["clase"].unique()), key="clase_clf")
job = st.selectbox("Job", sorted(dataset[dataset["clase"] == clase]["job"].unique()), key="job_clf")
nivel = st.number_input("Nivel (10 - 88)", min_value=10, max_value=88, value=34, key="nivel_clf")
modo = st.radio("Modo de entrenamiento", ["solo", "party"], horizontal=True, key="modo_clf")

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
        pred = modelo.predict(input_data)
        resultados.append({"Modelo": nombre_modelo,
                           "Resultado": "Recomendado" if pred[0] == 1 else "No recomendado"})

    st.subheader("Resultados de la predicción")
    st.table(pd.DataFrame(resultados))
