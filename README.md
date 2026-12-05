# Predecir entrenamiento · MapleStory Classic (proyecto final de ML)

Modelos de **regresión** y **clasificación** que, para un personaje (clase, job, nivel, solo/party) y un
mapa del juego, predicen:

- **cuánta EXP por hora** ganará en ese mapa (regresión);
- **si el mapa es de los mejores para él**, es decir, si está en el top 3 de su grupo (clasificación).

Los datos son mediciones reales de EXP/h de jugadores, tomadas con el overlay **MCWO** (mcwo.app), unidas
a los datos de mapas y mobs del juego. La app web está hecha con **Streamlit**.

## Resultados

| Tarea | Mejor modelo | Métrica en test | Sin ML (mediana del grupo) |
|---|---|---|---|
| Regresión (EXP/h) | Random Forest | R² 0,888 · MAE ±10 211 EXP/h | R² 0,869 |
| Clasificación (recomendado) | Random Forest | F1 0,941 | — |

En mapas que el modelo nunca vio generalizan mejor la **Regresión Lineal** (R² 0,725) y la **Regresión
Logística** (F1 0,393). Por eso la app usa el Random Forest en mapas con datos y la lineal o la logística
en mapas sin datos.

### Situación actual del juego

Los mobs llegan hoy hasta ~nivel 61, así que desde el nivel ~70 la EXP/h se aplana. La app lo tiene en cuenta:
- a niveles altos, la búsqueda de «mejores mapas» baja su límite inferior para tener al menos 10 candidatos;
- en mapas sin datos, la lineal y la logística reciben como mucho el último nivel con ≥ 100 jugadores medidos
  (hoy el 69), para no extrapolar hacia arriba;
- el catálogo excluye jump quests y mapas de solo jefe.

Si el juego añade mobs más fuertes, hay que reentrenar con datos nuevos.

## Estructura

```
data/raw/           datos originales (no se modifican)
data/processed/     dataset.csv (13 361 filas) y catalogo_mapas.csv (212 mapas)
notebooks/          01 dataset · 02 EDA · 03 regresión · 04 clasificación (ya ejecutados)
models/             modelos entrenados (.joblib, Pipeline de scikit-learn)
informe/capturas/   gráficos para el informe
app.py              punto de entrada de Streamlit (menú con 2 páginas)
paginas/            página de clasificación y página de regresión
utils.py            carga de datos y modelos, formulario y fila de entrada
```

| Columna | Qué es |
|---|---|
| `clase` | Clase del personaje: Warrior, Magician, Archer, Thief |
| `job` | Job de esa clase: Hero, Bishop, Night Lord… |
| `modo_entrenamiento` | `solo` o `party` |
| `nivel_central` | Centro de la ventana de niveles (13, 20, 27…) |
| `exp_hr` | EXP por hora del jugador (objetivo de la regresión) |
| `recomendado` | 1 si el mapa está en el top 3 de su grupo (objetivo de la clasificación) |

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
