"""Punto de entrada de la app (lo que ejecuta Streamlit). Solo arma el menú lateral con las dos páginas."""
import streamlit as st

st.set_page_config(page_title="Predecir entrenamiento", page_icon="🍁")

paginas = st.navigation([
    st.Page("paginas/clasificacion.py", title="Modelo Clasificacion", icon="🍁", default=True),
    st.Page("paginas/regresion.py", title="Modelo Regresion", icon="📈"),
])
paginas.run()
