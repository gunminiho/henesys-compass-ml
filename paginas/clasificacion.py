"""Página 1: Modelo de Clasificación (¿el mapa es recomendado para mi personaje?)."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import cargar_datos, cargar_modelos, confianza, fila_entrada, formulario

st.title("🍁 ¿Este mapa es recomendado para mí?")
st.caption("Modelo de clasificación entrenado con EXP/h real de jugadores de MapleStory Classic (datos: MCWO).")

catalogo, dataset, _ = cargar_datos()
modelos = cargar_modelos()

m, clase, job, modo_entrenamiento, nivel, pulsado = formulario(catalogo, dataset, "clf")

if pulsado:
    X = fila_entrada(m, clase, job, modo_entrenamiento, nivel)
    # Mapa con datos → Random Forest; sin datos → Regresión Logística (generaliza mejor, notebook 04 §5)
    if m["con_datos"]:
        modelo, nombre = modelos["clasificacion"], modelos["info_clf"]["modelo"]
    else:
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
    cand = catalogo[(catalogo["nivel_mob"] - nivel).between(-20, 12)].copy()
    if cand.empty:
        st.write("No hay mapas cerca de tu nivel en el catálogo.")
    else:
        filas = [fila_entrada(r, clase, job, modo_entrenamiento, nivel) for _, r in cand.iterrows()]
        Xc = pd.concat(filas, ignore_index=True)
        rf = np.expm1(modelos["regresion"].predict(Xc))
        lin = np.expm1(modelos["regresion_lineal"].predict(Xc))
        cand["EXP/h estimada"] = np.where(cand["con_datos"].values, rf, lin).round(-2)
        top = cand.sort_values("EXP/h estimada", ascending=False).head(5).round({"nivel_mob": 1})
        st.dataframe(top[["mapa", "calle", "nivel_mob", "n_mobs", "EXP/h estimada"]]
                     .rename(columns={"nivel_mob": "nivel mobs", "n_mobs": "mobs"}),
                     hide_index=True, width="stretch")
