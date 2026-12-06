# Predecir entrenamiento · MapleStory Classic (proyecto final de ML)

Modelos de **regresión** y **clasificación** que, para un personaje (clase, job, nivel, solo/party) y un
mapa del juego, predicen:

- **cuánta EXP por hora** ganará en ese mapa (regresión);
- **si el mapa es de los mejores para él**, es decir, si está en el top 5 de su grupo (clasificación).

Los datos son mediciones reales de EXP/h de jugadores, tomadas con el overlay **MCWO** (mcwo.app), unidas
a los datos de mapas y mobs del juego. La app web está hecha con **Streamlit**.

**App publicada:** https://compass-ms.streamlit.app

## Resultados (20 % de los datos como prueba)

| Regresión (EXP/h) | R² | MAE (EXP/h) |
|---|---|---|
| Polynomial Regression (grado 2) | 0,850 | 12 225 |
| Decision Tree Regressor | 0,876 | 10 694 |
| **Random Forest Regressor** | **0,881** | **10 465** |

| Clasificación (recomendado) | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 0,764 | 0,649 |
| Decision Tree Classifier | 0,920 | 0,871 |
| **Random Forest Classifier** | **0,971** | **0,951** |

- La EXP/h está muy sesgada: los modelos de regresión aprenden `log(1 + exp_hr)`.
- La EXP/h sube en curva con el nivel y luego se aplana (hoy los mobs llegan hasta ~nivel 61): por eso
  la polinomial y no una recta.
- Solo ~3 de cada 10 filas son «recomendado»: en clasificación se elige por **F1** y se usa
  `class_weight="balanced"`.

La app muestra la predicción de los tres modelos de cada tipo, uno al lado del otro.

## Estructura

```
data/raw/           datos originales (no se modifican)
data/processed/     dataset.csv (13 361 filas) y catalogo_mapas.csv (212 mapas)
notebooks/          01 dataset · 02 EDA · 03 regresión · 04 clasificación (ya ejecutados)
models/             los 6 modelos entrenados (.joblib, Pipeline de scikit-learn)
informe/capturas/   gráficos para el informe
app.py              punto de entrada de Streamlit (menú con 2 páginas)
paginas/            página de clasificación y página de regresión
```

| Columna | Qué es |
|---|---|
| `clase` | Clase del personaje: Warrior, Magician, Archer, Thief |
| `job` | Job de esa clase: Hero, Bishop, Night Lord… |
| `modo_entrenamiento` | `solo` o `party` |
| `nivel_central` | Centro de la ventana de niveles (13, 20, 27…) |
| `exp_hr` | EXP por hora del jugador (objetivo de la regresión) |
| `recomendado` | 1 si el mapa está en el top 5 de su grupo (objetivo de la clasificación) |

## Ejecutar en local

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Para volver a entrenar, ejecuta los notebooks en orden (01 → 04) con el kernel de `.venv`.

## Desplegar en Streamlit Community Cloud

1. Entra a [share.streamlit.io](https://share.streamlit.io) con la cuenta de GitHub.
2. **Create app** → repositorio `gunminiho/henesys-compass-ml`, rama `main`, archivo `app.py`.
3. En **Advanced settings**, elige **Python 3.12** o **3.13**.
4. **Deploy**.

`scikit-learn` está fijado en 1.9.1 porque los `.joblib` solo cargan con la misma versión con que se
entrenaron.
