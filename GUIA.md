# Guía del proyecto final — «Predecir entrenamiento» en MapleStory Classic

> **Cómo usar esta guía:** abre VS Code en `proyecto-final-ml`, ten esta guía a un lado y los notebooks
> al otro. Ve en orden (01 → 02 → 03 → 04 → app). Cada notebook ya está **ejecutado**: ves el código
> **y** su resultado. Entre las celdas de código hay celdas de texto que explican qué hace cada una y por
> qué. Si quieres volver a correr todo: botón **«Ejecutar todo»** arriba del notebook (kernel `.venv`).
>
> Tu notebook `01_dataset.ipynb` (el que hiciste a mano) se queda como está. El completo es
> `01_construir_dataset.ipynb`. Fíjate en la sección 3, porque trae una corrección importante (abajo).

---

## 0. La idea en una frase

Con la EXP/h **real** de miles de jugadores (datos de **MCWO**, mcwo.app) entrenamos modelos que, para
un personaje y un mapa, **predicen cuánta EXP/h ganará** (regresión) y **si el mapa es de los mejores
para él** (clasificación). Una app en **Streamlit** lo pone en una página web con un botón **«Predecir
entrenamiento»**.

## Los nombres de las columnas

| Columna | Qué es |
|---|---|
| `clase` | La clase del personaje (PJ): Warrior, Magician, Archer, Thief |
| `job` | El job de esa clase al que apunta el jugador: Hero, Paladin, Bishop, Night Lord… |
| `modo_entrenamiento` | `solo` o `party` |
| `nivel_central` | El centro de la ventana de niveles (13, 20, 27, 34…). Agrupa a los jugadores de ±3 niveles alrededor |
| `mapa` | Nombre del mapa donde entrenó |
| `exp_hr` | EXP por hora de ese jugador en ese mapa (lo que queremos predecir) |
| `n_mobs`, `nivel_mob`, `hp_mob`, `exp_mob` | Resumen ponderado de los mobs del mapa |
| `dif_nivel` | `nivel_mob − nivel_central`: ¿los mobs son más fuertes o más débiles que tú? |
| `exp_por_hp` | `exp_mob / hp_mob`: cuánta EXP «paga» cada punto de vida que quitas |
| `recomendado` | 1 si el mapa está en el top 3 de su grupo (clase, job, modo_entrenamiento, nivel_central) |

## Mapa de archivos

```
proyecto-final-ml/
├── data/raw/                    datos originales (NO se tocan)
│   ├── mcwo_exp_por_mapa.json   EXP/h por jugador (MCWO)
│   ├── juego_mapas.json         mapas del juego y sus mobs
│   ├── juego_mobs.json          nivel, HP y EXP de cada mob
│   └── tabla_exp.json           EXP necesaria para subir cada nivel (la usa la app)
├── data/processed/              lo que generan los notebooks
│   ├── dataset.csv              la tabla para entrenar (13 361 filas × 13 columnas)
│   └── catalogo_mapas.csv       los 212 mapas de entrenamiento (sin eventos, jump quests ni mapas de jefe) (los usa la app)
├── notebooks/
│   ├── 01_construir_dataset.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_regresion.ipynb
│   └── 04_clasificacion.ipynb
├── models/                      los modelos guardados (.joblib)
├── informe/capturas/            los 11 gráficos para el informe (se generan solos)
├── app.py                       entrada de la app: arma el menú de 2 páginas
├── paginas/clasificacion.py     página «Modelo Clasificacion»
├── paginas/regresion.py         página «Modelo Regresion»
├── utils.py                     funciones que comparten las dos páginas
└── requirements.txt             dependencias (Streamlit Cloud las instala)
```

---

## Paso 1 — `01_construir_dataset.ipynb`: de JSON a tabla

Esto ya lo hiciste a mano; el notebook es lo mismo, más una corrección.

| Sección | Qué hace | Concepto clave |
|---|---|---|
| 1 | Abre el JSON de MCWO y mira una ventana | `ventana = clase\|job\|modo_entrenamiento\|nivel_central`; `dots` = un número por jugador |
| 2 | Tres `for` anidados → una fila por dot | **Aplanar** datos anidados |
| **3** | **Quita las ventanas sin job** | ⚠️ **Corrección importante** (ver abajo) |
| 4 | Resume cada mapa: `n_mobs`, `nivel_mob`, `hp_mob`, `exp_mob` | **Promedio ponderado** por cantidad de mobs |
| 5 | `merge` jugadores + mapas; descarta los que no casan (8,7 %) | **Unir fuentes** y **limpieza de datos** |
| 6 | Crea `dif_nivel` y `exp_por_hp` | **Feature engineering** |
| 7 | Crea la etiqueta `recomendado` (top 3 por grupo) | Construir la variable de clasificación |
| 8 | Guarda `dataset.csv` y `catalogo_mapas.csv` | Separar `raw/` de `processed/` |

### ⚠️ La corrección: jugadores contados dos veces

En los datos hay ventanas con el **job vacío**: `Warrior||solo|34`. Son el **resumen de toda la clase**
(Hero + Paladin + Dark Knight juntos), así que esos mismos jugadores **ya están** en sus ventanas por
job. En tu notebook a mano quedaban dentro, y por eso te salían 23 424 filas. Con la corrección son
**13 361**: menos filas, pero **cada jugador cuenta una sola vez**.

Esto es bueno para la exposición: *«al revisar los datos detectamos que una parte eran agregados
duplicados (11 058 filas) y los eliminamos para no sesgar el modelo»*. Demuestra que entiendes tus
datos.

**Resultado del paso 1:** 13 361 filas · 123 mapas con jugadores · 17,4 % de filas «recomendado».

---

## Paso 2 — `02_eda.ipynb`: conocer los datos antes de entrenar

| Gráfico (en `informe/capturas/`) | Qué muestra | Qué decisión tomamos |
|---|---|---|
| `01_distribucion_exp.png` | La EXP/h está **muy sesgada** a la derecha | Entrenar con **`log(exp_hr)`** |
| `02_nivel_vs_exp.png` | A más nivel, más EXP, pero en **curva** | Probar la **polinomial** y modelos no lineales |
| `03_boxplot_clase_modo.png` | Diferencias entre clases y entre solo y party | Usar clase, job y modo_entrenamiento como variables |
| `04_dif_nivel.png` | El rendimiento cambia según qué tan fuertes son los mobs | `dif_nivel` es útil |
| `05_correlacion.png` | `nivel_central` explica mucho (0,88), pero las variables están muy correlacionadas **entre sí** | Los árboles deberían rendir mejor que la lineal |
| `06_balance_clases.png` | Solo un 17 % es «recomendado» | Usar **F1**, `stratify` y `class_weight` |

**Concepto:** el EDA no es «hacer gráficos». Cada gráfico **justifica una decisión** del modelado. Así
lo dices en la exposición: *«vimos X, por eso hicimos Y»*.

---

## Paso 3 — `03_regresion.ipynb`: predecir la EXP/h

### Preprocesamiento (sección 1)
- **X** = 7 numéricas (`nivel_central`, `nivel_mob`, `dif_nivel`, `n_mobs`, `hp_mob`, `exp_mob`, `exp_por_hp`) + 3 de texto (`clase`, `job`, `modo_entrenamiento`).
- **y** = `log(1 + exp_hr)`.
- **One-Hot Encoder:** convierte el texto en columnas 0/1. **StandardScaler:** pone las numéricas en la misma escala.
- **`Pipeline`:** preprocesamiento + modelo en **un solo objeto**. Se guarda entero en el `.joblib`, así
  la app le pasa datos «en crudo» y él los transforma igual que al entrenar. (El profesor quizá usó
  `get_dummies`; el Pipeline hace lo mismo y además evita errores al desplegar.)
- **Train/test 80/20:** se evalúa con datos que el modelo **nunca vio**.

### Resultados (sección 2)

| Modelo | R² | MAE (EXP/h) | RMSE |
|---|---|---|---|
| Regresión Lineal | 0,815 | 13 510 | 18 275 |
| Regresión Polinomial (grado 2) | 0,850 | 12 225 | 16 444 |
| SVR (muestra de 5 000) | 0,866 | 11 247 | 15 557 |
| Árbol de Decisión | 0,881 | 10 522 | 14 629 |
| **Random Forest** | **0,888** | **10 211** | **14 202** |

- **R²** = qué parte de la variación explica el modelo (1 = perfecto).
- **MAE** = error medio en EXP/h (el más fácil de explicar: «se equivoca en ±10 000 EXP/h de media»).
- **RMSE** = como el MAE, pero castiga más los errores grandes.

### El método sin ML vs ML (sección 3)
Predecir con la **mediana** del mismo grupo y mapa, que es lo que haría una tabla de rankings
(estadística descriptiva), da **R² 0,869**. El **Random Forest lo supera (0,888)** y además **puede
predecir cuando no hay datos**, cosa que la mediana no puede. **Este es el argumento de por qué usar
ML.**

¿Por qué no llega a 1? Jugadores con el mismo personaje en el mismo mapa ganan distinto (equipo,
habilidad). Eso no está en los datos y ningún modelo puede adivinarlo.

### Importancia de variables (sección 5)
Muestra qué variables usa más el Random Forest. Sirve para explicar el modelo y no presentarlo como
una «caja negra».

### Prueba dura: mapas nunca vistos (sección 6) ⭐
Separando **por mapa** (el 20 % de los mapas fuera del entrenamiento):

| Modelo | R² en mapas nuevos |
|---|---|
| **Regresión Lineal** | **0,725** |
| Árbol de Decisión | 0,646 |
| Random Forest | 0,612 |

**El ganador cambia.** El Random Forest casi «memoriza» los mapas que vio; la lineal aprende una regla
general que se traslada mejor. **Decisión:** la app usa **Random Forest si el mapa tiene datos** y
**Regresión Lineal si nadie lo midió**. Es el hallazgo más interesante del proyecto: muestra que el
mejor modelo depende de **para qué** lo vas a usar.

---

## Paso 4 — `04_clasificacion.ipynb`: ¿el mapa es recomendado?

- **`stratify=y`:** el mismo 17 % de recomendados en train y en test.
- **Línea base (`DummyClassifier`):** siempre dice «no». Es el mínimo a superar.
- **`class_weight="balanced"`:** equivocarse con la clase rara cuesta más; sin eso los modelos dirían siempre «no».

| Modelo | Accuracy | Precision | Recall | **F1** |
|---|---|---|---|---|
| Línea base (siempre «no») | **0,826** | 0 | 0 | **0** |
| Regresión Logística | 0,772 | 0,415 | 0,767 | 0,539 |
| Árbol de Decisión | 0,903 | 0,655 | 0,931 | 0,769 |
| **Random Forest** | **0,978** | **0,893** | **0,994** | **0,941** |

**La lección:** la línea base tiene **82,6 % de accuracy sin aprender nada** (F1 = 0). Por eso elegimos
con **F1**.
- **Precision:** de los mapas que el modelo recomendó, ¿cuántos lo eran?
- **Recall:** de los mapas realmente buenos, ¿cuántos encontró?
- **F1:** el equilibrio entre ambas.

**Matriz de confusión** (`11_matrices_confusion.png`): filas = realidad, columnas = predicción; la
diagonal son los aciertos.

**Prueba dura (sección 5):** en mapas nuevos el F1 baja mucho (Logística 0,39, la mejor; RF 0,29).
Decidir si un mapa está en el «top 3» exige compararlo con los demás, y eso es difícil sin haberlo
visto. **Decisión:** mapa con datos → Random Forest; sin datos → Regresión Logística, con aviso de
confianza baja. **Dilo en la exposición como limitación:** es honesto y suma puntos.

---

## Paso 5 — La app (Streamlit)

Mismo esquema que la app del profesor: **menú lateral con dos páginas**.

| Archivo | Qué hace |
|---|---|
| `app.py` | `st.navigation` arma el menú con las 2 páginas y ejecuta la elegida |
| `utils.py` | Carga datos y modelos (`@st.cache_resource`: una sola vez, no en cada clic), arma el formulario y la fila de entrada |
| `paginas/clasificacion.py` | ¿Recomendado? + probabilidad + **top 5 mapas** para tu personaje |
| `paginas/regresion.py` | EXP/h estimada + **horas para subir de nivel** (con `tabla_exp.json`) |

**El flujo, igual que lo pensaste para Compass:**
1. Eliges un **mapa** y ves sus **mobs**.
2. Pones tu **personaje**: clase, job, nivel, solo o party.
3. Pulsas **Predecir entrenamiento**.
4. Ves el resultado y la **confianza**: *alta* si hay jugadores parecidos medidos en ese mapa, *media*
   si hay datos del mapa pero de otros personajes, *baja* si nadie lo midió.

**Lo más importante de entender, `fila_entrada()` en `utils.py`:** el modelo espera **exactamente las
mismas columnas** con que se entrenó. La función calcula `dif_nivel` y `exp_por_hp` igual que en el
notebook 01. Si la app las calculara distinto, el modelo daría basura.

### Probarla en tu PC
```powershell
cd C:\Users\Erick\Desktop\proyecto-final-ml
```
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```
Se abre en `http://localhost:8501`.

---

## Paso 6 — Publicarla (GitHub + Streamlit Cloud)

1. Crea un repositorio **público** en GitHub (por ejemplo `prediccion-entrenamiento-ml`).
2. Súbelo desde la terminal (el `.gitignore` ya excluye `.venv`):
   ```bash
   git init
   git add .
   git commit -m "Proyecto final ML: predecir entrenamiento"
   git branch -M main
   git remote add origin https://github.com/TU_USUARIO/prediccion-entrenamiento-ml.git
   git push -u origin main
   ```
3. Entra a **share.streamlit.io** con tu GitHub → **Create app** → elige el repo, rama `main`, archivo
   principal **`app.py`** → **Deploy**.
4. En **Advanced settings** elige **Python 3.12 o superior** (scikit-learn 1.9.1 lo necesita).
5. Te da un link `https://....streamlit.app`. Ese link va al informe y a la exposición.

---

## Paso 7 — Entregables

- **Tarea N° 10:** comprime la carpeta **sin `.venv`** (pesa mucho y el profe la recrea con `requirements.txt`).
- **Informe N° 04:** usa las secciones de esta guía como índice, con las 11 capturas de
  `informe/capturas/` y una captura de la app funcionando:
  1. Problema y fuente de datos (MCWO + datos del juego)
  2. Construcción y limpieza (duplicados, merge, 8,7 % descartado)
  3. EDA (6 gráficos, cada uno con su decisión)
  4. Preprocesamiento (log, One-Hot, escalado, split)
  5. Regresión (tabla, sin ML vs ML, importancia, prueba dura)
  6. Clasificación (desbalance, F1, matriz de confusión, prueba dura)
  7. Modelos elegidos y por qué
  8. Despliegue (Streamlit + link)
  9. Integración en **Henesys Compass** (ya hecha y publicada, ver [GUIA_COMPASS.md](GUIA_COMPASS.md)) y
     trabajo futuro: reentrenarlo con sus propias sesiones

## Limitaciones (van al informe, y conviene decirlas antes de que te las pregunten)
1. **El nivel es el centro de la ventana** (13, 20, 27…): un jugador de nivel 31 y otro de 37 quedan
   ambos como «34». El modelo trabaja con saltos de 7 niveles.
2. **Ventanas ampliadas:** en 206 de 337 ventanas MCWO amplió el rango a ±5 niveles por falta de datos,
   así que un mismo jugador puede aparecer en dos ventanas vecinas.
3. **Mismo jugador en varios mapas:** los datos son anónimos; quien entrenó en 5 mapas aporta 5 filas.
4. **Grupos con pocos mapas:** en 33 grupos hay 3 mapas o menos, y todos quedan como «recomendado»
   (227 filas, el 1,7 %).
5. **Niveles altos:** solo hay datos hasta el nivel ~88; la app no deja elegir más.
6. **Mapas nuevos:** la clasificación generaliza poco a mapas sin datos (F1 0,39).
7. **El techo de mobs del juego:** hoy los mobs llegan hasta ~nivel 61, así que desde el nivel ~70 la EXP/h
   **se aplana** (+7 %, +5 % por tramo) y por encima del 76 hay muy pocos jugadores medidos (41). Lo que hicimos:
   - «Mejores mapas»: el rango de búsqueda (mobs de −20 a +12 niveles) se adapta. Si a niveles altos quedan
     menos de 10 mapas, se baja el límite inferior hasta tener 10 (`utils.mapas_candidatos`).
   - La regresión lineal y la logística, que se usan en mapas sin datos, no saben del techo: seguirían
     subiendo (a nivel 83 la lineal daba +27 % sobre lo real). Se les pasa como mucho el último nivel con
     ≥ 100 jugadores, hoy el 69 (`utils.nivel_tope_lineal`).
   - El catálogo quita los mapas que no son de entrenamiento: jump quests con mobs que no dan EXP y mapas de
     solo jefe (8 mapas; ninguno tenía mediciones).
   - Si el juego añade mobs más fuertes, hay que **reentrenar** con datos nuevos (*data drift*).

## Frases clave para la exposición
1. «Cada fila es un jugador real: 13 361 mediciones de 123 mapas.»
2. «Encontramos datos duplicados y nombres mal leídos por OCR, y los limpiamos.»
3. «El Random Forest predice la EXP/h con un error medio de ±10 000 EXP/h y supera al método de medianas.»
4. «Con clases desbalanceadas, la accuracy engaña: un modelo que dice siempre "no" tiene 83 %.»
5. «El mejor modelo depende del uso: en mapas sin datos generaliza mejor la regresión lineal, y la app elige el adecuado.»
6. «La EXP/h se aplana desde el nivel ~70 porque el juego aún no tiene mobs de más de nivel 61: el modelo
   aprende la situación actual del juego y adaptamos la app para no extrapolar más allá.»
