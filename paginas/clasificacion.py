"""Página 1: Modelo de Clasificación (¿el mapa es recomendado para mi personaje?)."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import (cargar_datos, cargar_modelos, confianza, fila_entrada, formulario, mapas_candidatos,
                   nivel_tope_lineal)

st.title("🍁 ¿Este mapa es recomendado para mí?")
st.caption("Modelo de clasificación entrenado con EXP/h real de jugadores de MapleStory Classic (datos: MCWO).")

catalogo, dataset, _ = cargar_datos()
modelos = cargar_modelos()

m, clase, job, modo_entrenamiento, nivel, pulsado = formulario(catalogo, dataset, "clf")

if pulsado:
    # la lineal/logística no sabe que la EXP/h se aplana a niveles altos: se le pasa como mucho el último nivel con datos
    nivel_lineal = min(nivel, nivel_tope_lineal(dataset))
    # Mapa con datos → Random Forest; sin datos → Regresión Logística (generaliza mejor, notebook 04 §5)
    if m["con_datos"]:
        X = fila_entrada(m, clase, job, modo_entrenamiento, nivel)
        modelo, nombre = modelos["clasificacion"], modelos["info_clf"]["modelo"]
    else:
        X = fila_entrada(m, clase, job, modo_entrenamiento, nivel_lineal)
        modelo, nombre = modelos["clasificacion_logistica"], "Regresión Logística"
    prob = modelo.predict_proba(X)[0, 1]
    conf, n = confianza(m, dataset, clase, job, modo_entrenamiento, nivel)

    st.subheader("3. Resultado")
    if prob >= 0.5:
        st.success(f"✅ **Recomendado** — probabilidad {prob:.0%}")
    else:
        st.error(f"❌ **No recomendado** — probabilidad de estar entre los mejores: {prob:.0%}")
    st.caption(f"Confianza: **{conf}** ({n} jugadores parecidos medidos en este mapa) · "
               f"modelo: {nombre}")

    # Mapas alternativos: el modelo de regresión estima la EXP/h en todos los mapas razonables
    st.subheader("Los 5 mapas con más EXP/h estimada para tu personaje")
    cand = mapas_candidatos(catalogo, nivel).copy()     # se adapta al techo de mobs del juego (~nivel 61)
    if cand.empty:
        st.write("No hay mapas cerca de tu nivel en el catálogo.")
    else:
        Xc = pd.concat([fila_entrada(r, clase, job, modo_entrenamiento, nivel) for _, r in cand.iterrows()],
                       ignore_index=True)
        Xl = pd.concat([fila_entrada(r, clase, job, modo_entrenamiento, nivel_lineal) for _, r in cand.iterrows()],
                       ignore_index=True)
        rf = np.expm1(modelos["regresion"].predict(Xc))
        lin = np.expm1(modelos["regresion_lineal"].predict(Xl))
        cand["EXP/h estimada"] = np.where(cand["con_datos"].values, rf, lin).round(-2)
        top = cand.sort_values("EXP/h estimada", ascending=False).head(5).round({"nivel_mob": 1})
        st.dataframe(top[["mapa", "calle", "nivel_mob", "n_mobs", "EXP/h estimada"]]
                     .rename(columns={"nivel_mob": "nivel mobs", "n_mobs": "mobs"}),
                     hide_index=True, width="stretch")
