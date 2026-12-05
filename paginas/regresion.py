"""Página 2: Modelo de Regresión (¿cuánta EXP/h ganaré en este mapa?)."""
import numpy as np
import streamlit as st

from utils import cargar_datos, cargar_modelos, confianza, fila_entrada, formulario, nivel_tope_lineal

st.title("🍁 ¿Cuánta EXP ganaré en este mapa?")
st.caption("Modelo de regresión entrenado con EXP/h real de jugadores de MapleStory Classic (datos: MCWO).")

catalogo, dataset, tabla_exp = cargar_datos()
modelos = cargar_modelos()

m, clase, job, modo_entrenamiento, nivel, pulsado = formulario(catalogo, dataset, "reg")

if pulsado:
    X = fila_entrada(m, clase, job, modo_entrenamiento, nivel)
    # la lineal no sabe que la EXP/h se aplana a niveles altos: se le pasa como mucho el último nivel con datos
    X_lineal = fila_entrada(m, clase, job, modo_entrenamiento, min(nivel, nivel_tope_lineal(dataset)))
    # Mapa con datos → Random Forest (el mejor en mapas conocidos).
    # Mapa sin datos → Regresión Lineal (generaliza mejor a mapas nuevos; ver notebook 03, sección 6).
    if m["con_datos"]:
        modelo, nombre = modelos["regresion"], modelos["info_reg"]["modelo"]
    else:
        modelo, nombre, X = modelos["regresion_lineal"], "Regresión Lineal", X_lineal
    exp_h = float(np.expm1(modelo.predict(X)[0]))
    conf, n = confianza(m, dataset, clase, job, modo_entrenamiento, nivel)
    mae = modelos["info_reg"]["metricas"]["MAE (EXP/h)"]

    st.subheader("3. Resultado")
    c1, c2 = st.columns(2)
    c1.metric("EXP por hora estimada", f"{exp_h:,.0f}")
    if nivel in tabla_exp and exp_h > 0:
        horas = tabla_exp[nivel] / exp_h
        c2.metric(f"Horas para subir del {nivel} al {nivel + 1}", f"{horas:.1f} h")
    st.caption(f"Confianza: **{conf}** ({n} jugadores parecidos medidos en este mapa) · modelo: {nombre} · "
               f"error medio del modelo en test: ±{mae:,.0f} EXP/h")
    if conf == "baja":
        st.warning("Nadie ha medido este mapa: el valor es una extrapolación del modelo, tómalo como orientativo.")
