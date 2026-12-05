# Guía parte 2: cómo funciona «Predecir entrenamiento» dentro de Henesys Compass

> **Cómo usar esta guía:** en VS Code, abre **Archivo → Agregar carpeta al área de trabajo…** y elige
> `Desktop\MS explorer`. Así tendrás los dos proyectos a la izquierda: el del curso y Compass.
>
> Los enlaces de esta guía abren el archivo de Compass **en la línea exacta**. Usa Ctrl+clic, o
> Ctrl+Shift+V para ver la guía con formato y hacer clic normal.
>
> Lee en el orden de las **paradas**: siguen el viaje de un clic, desde el botón de la web hasta el modelo
> y de vuelta.

---

## 0. La idea en una frase

Es **la misma receta que en los notebooks** (mismos datos, mismas variables, mismos 4 modelos), pero ahora
vive **en el servidor de Compass**. Cualquiera que abra la ficha de un mapa en
**compass.henesys.city** pulsa **«Predecir entrenamiento»** y recibe la predicción para su personaje.

## Equivalencias: curso ↔ Compass

> **Ojo con los nombres:** en el curso las columnas se llaman `job`, `modo_entrenamiento` y `nivel_central`.
> El código de Compass usa sus nombres originales: `rama` (= job), `modo` (= modo_entrenamiento) y
> `nivel` (= nivel_central). Son exactamente lo mismo.

Si entendiste el curso, ya entiendes el 80 %. Esto es lo mismo, en otro lugar:

| En el curso | En Compass | Qué hace |
|---|---|---|
| `01_construir_dataset.ipynb` | [`train.py · build_dataset()`](../MS%20explorer/server/ml/train.py#L30) | JSON → tabla de entrenamiento |
| Variables del notebook 01 + `utils.py · fila_entrada()` | [`features.py · row()`](../MS%20explorer/server/ml/features.py#L67) | La fila que entra al modelo |
| `03_regresion` / `04_clasificacion` | [`train.py · _pipelines()` y `evaluate()`](../MS%20explorer/server/ml/train.py#L66) | Los 4 modelos y sus métricas |
| `joblib.dump(...)` → `models/` | [`train.py · train()`](../MS%20explorer/server/ml/train.py#L131) | Guarda los `.joblib` |
| `utils.py · cargar_modelos()` | [`predictor.py · models()`](../MS%20explorer/server/ml/predictor.py#L40) | Carga los modelos una sola vez |
| `utils.py · confianza()` | [`predictor.py · _confidence()`](../MS%20explorer/server/ml/predictor.py#L94) | Alta / media / baja |
| Páginas de Streamlit | [`predict.js`](../MS%20explorer/web/src/js/predict.js) | Formulario y tarjeta de resultado |
| (no existía) | [`api.py`](../MS%20explorer/server/ml/api.py) | La «puerta» HTTP entre la web y el modelo |

**La gran diferencia:** en Streamlit el modelo y la página viven juntos en un solo programa. En Compass
están **separados**:

```
  NAVEGADOR (compass.henesys.city)                  SERVIDOR (datos.henesys.city)
  ┌──────────────────────────────┐   HTTP GET      ┌───────────────────────────────────┐
  │ maps.js  → botón             │ ─────────────▶  │ api.py      → recibe la consulta  │
  │ predict.js → formulario      │  /v1/public/    │ predictor.py → elige modelo,      │
  │            → tarjeta         │   predict?...   │                predice, confianza │
  │                              │ ◀─────────────  │ features.py  → arma la fila       │
  └──────────────────────────────┘   JSON          │ *.joblib     → los 4 modelos      │
                                                   └───────────────────────────────────┘
```

Por eso la web no necesita scikit-learn: solo pide y muestra. Todo el ML ocurre en el servidor.

---

## Parada 1: el botón ([`maps.js` líneas 382 y 386](../MS%20explorer/web/src/js/maps.js#L382))

- **Línea 382:** en la ficha de un mapa, si el mapa tiene mobs (`m.mb.length`), se dibuja el botón
  `#mappredict`. Un pueblo no tiene mobs y no tendría sentido predecir ahí.
- **Línea 386:** al hacer clic se llama a `predictDialog(id)`, con el id del mapa.

## Parada 2: el formulario ([`predict.js · predictDialog()` línea 60](../MS%20explorer/web/src/js/predict.js#L60))

1. **[Línea 10](../MS%20explorer/web/src/js/predict.js#L10):** la dirección del servidor,
   `https://datos.henesys.city`.
2. **`options()` ([línea 20](../MS%20explorer/web/src/js/predict.js#L20)):** primero pide
   `/v1/public/predict/options`. El servidor responde qué clases y caminos conoce el modelo y el rango de
   niveles (10–88). **El formulario se arma con lo que el modelo sabe**, así nadie puede pedir algo con
   lo que no se entrenó.
3. **`form()` ([línea 27](../MS%20explorer/web/src/js/predict.js#L27)):** clase, camino de job, nivel y
   solo/party.
4. **`run()`:** valida el nivel y **guarda el personaje** en el navegador
   ([línea 77](../MS%20explorer/web/src/js/predict.js#L77), `store.set`). La próxima vez predice directo
   ([línea 87](../MS%20explorer/web/src/js/predict.js#L87)). Es lo que pediste: «usa los datos guardados
   en su sesión o, si no, se los pide».
5. **[Línea 81](../MS%20explorer/web/src/js/predict.js#L81):** la consulta real:
   `/v1/public/predict?map=10002021&class=Warrior&path=Hero&level=34&mode=solo`.

## Parada 3: la puerta del servidor ([`api.py`](../MS%20explorer/server/ml/api.py#L17))

- **`/v1/public/predict/options`** y **`/v1/public/predict`**: dos rutas de FastAPI.
- `ip_quota(request)` limita las consultas por IP, igual que el resto de la API pública.
- Los errores se traducen a códigos HTTP:
  - **422**: datos inválidos (nivel 99, clase que no existe, mapa sin mobs). La web muestra «No se pudo
    predecir con esos datos».
  - **503**: los modelos aún no están listos. La web muestra «El modelo se está preparando».

## Parada 4: la fila de entrada ([`features.py`](../MS%20explorer/server/ml/features.py))

**Lo más importante para explicar.** Es lo mismo que `fila_entrada()` en el curso:

- **[`map_features()` línea 22](../MS%20explorer/server/ml/features.py#L22):** resume los mobs del mapa
  con **medias ponderadas por cantidad**. Monkey Forest I tiene 9 Green Mushroom y 14 Lupin, así que
  pesa más el Lupin. El resultado es `n_mobs`, `nivel_mob`, `hp_mob` y `exp_mob`.
- **[`catalog_features()` línea 38](../MS%20explorer/server/ml/features.py#L38):** lo hace para todos
  los mapas, salvo los de eventos (`EXCLUDED_REGIONS`).
- **[`row()` línea 67](../MS%20explorer/server/ml/features.py#L67):** arma la fila completa. Calcula
  `dif_nivel = nivel_mob − nivel` y `exp_por_hp = exp_mob / hp_mob`, y añade clase, rama y modo.

**Frase clave:** «La misma función `row()` arma la fila **al entrenar** y **al predecir**. Si las
variables se calcularan distinto en cada lado, el modelo daría basura. Por eso es una sola función,
compartida».

## Parada 5: el entrenamiento ([`train.py`](../MS%20explorer/server/ml/train.py))

Es tu notebook 01 + 03 + 04 en un solo archivo:

| Línea | Qué hace | Notebook equivalente |
|---|---|---|
| [45](../MS%20explorer/server/ml/train.py#L45) | `if not rama: continue`: **quita las ventanas sin rama** (jugadores duplicados) | 01, sección 3 ⚠️ |
| [48](../MS%20explorer/server/ml/train.py#L48) | Cruza el nombre del mapa con el catálogo del juego (→ id). Lo que no casa se descarta | 01 |
| [59](../MS%20explorer/server/ml/train.py#L59) | Etiqueta `recomendado` = top 3 por mediana de EXP/h en su grupo | 04 |
| [66](../MS%20explorer/server/ml/train.py#L66) | `_pipelines()`: Pipeline = preprocesado (StandardScaler + OneHotEncoder) + modelo | 03 y 04 |
| [97](../MS%20explorer/server/ml/train.py#L97) | `GroupShuffleSplit`: la «prueba dura» con mapas que el modelo no vio | 03, sección 6 |
| [117](../MS%20explorer/server/ml/train.py#L117) | `median_baseline`: el método sin ML, para comparar | 03, sección 3 |
| [138](../MS%20explorer/server/ml/train.py#L138) | Si hay menos de 500 filas, **no entrena** (protección) | — |
| [162](../MS%20explorer/server/ml/train.py#L162) | `os.replace`: **escritura atómica** | — |

**¿Qué es la escritura atómica?** Los modelos nuevos se guardan primero en una carpeta temporal y se mueven
a su sitio solo cuando todo salió bien. Si el entrenamiento falla a medias, **los modelos anteriores siguen
funcionando**. El usuario nunca ve un modelo roto.

**Métricas en producción** (el servidor las calculó solo, el 05/12/2026):

| Modelo | Mapas conocidos | Mapas nuevos |
|---|---|---|
| Random Forest (regresión, R²) | **0,904** | 0,585 |
| Regresión Lineal (R²) | 0,843 | **0,744** |
| Random Forest (clasificación, F1) | **0,945** | 0,391 |
| Regresión Logística (F1) | 0,532 | **0,547** |
| Mediana sin ML (R²) | 0,862 | — |

Son casi iguales a las del curso (13 704 filas en vez de 13 361, porque la referencia del servidor es un
poco más reciente).

## Parada 6: la predicción ([`predictor.py · predict()` línea 100](../MS%20explorer/server/ml/predictor.py#L100))

Aquí está la «inteligencia» de la integración. Paso a paso:

1. **Elige el modelo ([línea 112](../MS%20explorer/server/ml/predictor.py#L112)):**
   - **¿El mapa tiene jugadores medidos?** Usa **Random Forest**, que gana en mapas conocidos.
   - **¿Nadie lo midió?** Usa **Regresión Lineal + Logística**, que generalizan mejor a mapas nuevos
     ([línea 120](../MS%20explorer/server/ml/predictor.py#L120)).

   Es exactamente la conclusión de la sección 6 del notebook 03.

2. **El rango «probable»:**
   - **Random Forest ([línea 115](../MS%20explorer/server/ml/predictor.py#L115)):** el bosque tiene 150
     árboles y cada uno da su propia predicción. Se toman los **percentiles 10 y 90** de esas 150
     opiniones. Si los árboles coinciden, el rango es estrecho; si discrepan, es ancho.
   - **Lineal ([línea 125](../MS%20explorer/server/ml/predictor.py#L125)):** ±1,28 veces el error típico
     (RMSE) medido en mapas nuevos. Cubre más o menos el 80 % de los casos, como el 10–90 del bosque.
3. **Horas por nivel ([línea 129](../MS%20explorer/server/ml/predictor.py#L129)):** EXP que falta para
   subir (tabla del juego) ÷ EXP/h estimada.
4. **Confianza ([`_confidence()` línea 94](../MS%20explorer/server/ml/predictor.py#L94)):**
   - **alta**: al menos 3 jugadores como tú midieron ese mapa;
   - **media**: el mapa tiene datos, pero de otros personajes;
   - **baja**: nadie lo midió.
5. **Puesto y veredicto ([líneas 131–137](../MS%20explorer/server/ml/predictor.py#L131)):** ver la
   Parada 7, es la parte más interesante para la exposición.

**Recarga automática ([`models()` línea 40](../MS%20explorer/server/ml/predictor.py#L40)):** el
servidor mira la fecha de `ml_info.json`. Si cambió porque hubo un reentreno, recarga los modelos **sin
reiniciarse**.

## Parada 7: cuando los dos modelos no están de acuerdo ⭐

Pasó de verdad, y es una gran historia para contar:

> Para un **Hero nivel 34 solo en Monkey Forest I**, la regresión lo pone **1.º de 111 mapas** por
> EXP/h. El clasificador, en cambio, le da solo **43 %** de estar en el top 3. La primera versión decía
> «Hay mapas mejores para ti» y, debajo, lo listaba **primero**. Se contradecía.

**¿Por qué pasa?** Porque son **dos modelos distintos que responden preguntas distintas**:

- la **regresión** estima un número (EXP/h), y con él se ordenan todos los mapas;
- el **clasificador** estima una probabilidad de «top 3 de su grupo», aprendida de otra etiqueta.

Las diferencias entre los primeros mapas son pequeñas (97K vs 90K), así que el clasificador duda.

**La solución ([línea 137](../MS%20explorer/server/ml/predictor.py#L137))** es un **veredicto conjunto**:

| Regresión (¿top 3 por EXP/h?) | Clasificador (¿≥ 50 %?) | Veredicto |
|---|---|---|
| sí | sí | **Recomendado para ti** |
| sí | no | **Buena opción, con dudas** |
| no, pero puesto ≤ 10 | sí | **Buena opción, con dudas** |
| no | no (o puesto > 10) | **Hay mapas mejores para ti** |

En la web ([`predict.js` líneas 44–45](../MS%20explorer/web/src/js/predict.js#L44)) la tarjeta dice si
los modelos **coinciden o no**, con el puesto y la probabilidad.

**Frase clave:** «No escondimos el desacuerdo entre modelos: lo mostramos. Es una forma honesta de
expresar incertidumbre, como hace un *ensemble* cuando sus miembros votan distinto».

## Parada 8: cómo se mantiene solo ([`server/app.py` líneas 79–95](../MS%20explorer/server/app.py#L79))

- **Al arrancar:** si no hay modelos, **entrena solo** en unos 10 segundos (`retrain()`).
- **Tras actualizar los datos:** cuando el panel de administración descarga datos nuevos, se reentrena
  ([`compass_admin.py` línea 187](../MS%20explorer/server/compass_admin.py#L187)).
- **En segundo plano:** el entrenamiento corre en un hilo aparte
  ([`api.py · train_in_background()`](../MS%20explorer/server/ml/api.py#L38)). El servidor sigue
  atendiendo mientras tanto.

**¿Por qué entrenar en el servidor y no subir los `.joblib` desde el PC?** Un `.joblib` solo carga con la
**misma versión de scikit-learn** con que se guardó. Entrenando allí, la versión siempre coincide.

## Parada 9: las pruebas ([`tests/unit/test_server_ml.py`](../MS%20explorer/tests/unit/test_server_ml.py))

Son 8 pruebas automáticas con datos sintéticos pequeños:

| Prueba | Comprueba que… |
|---|---|
| `test_dataset_drops_class_summary_and_unmatched` | las ventanas sin rama y los nombres sin pareja **no entran** |
| `test_train_writes_models_and_metrics` | el entrenamiento produce los 4 modelos y sus métricas |
| `test_train_refuses_tiny_data` | con datos insuficientes no entrena y no rompe nada |
| `test_predictor_known_and_new_maps` | mapa medido → Random Forest; mapa nuevo → lineal con confianza baja; el puesto coincide con la lista; entradas inválidas dan error |
| `test_api_predict_and_options` / `test_api_without_models_is_503` | las rutas HTTP responden bien (200, 422, 503) |

---

## Guion de la demo en vivo (2–3 minutos)

1. Abre **compass.henesys.city** y busca **Monkey Forest I** (Hidden Street). Muestra que la ficha tiene
   mobs, drops y minimapa.
2. Pulsa **«Predecir entrenamiento»** y elige Warrior, Hero, nivel 34, solo. Pulsa **Predecir**.
3. Explica la tarjeta de arriba abajo:
   - **EXP/h estimada** (~97 000) y su rango → regresión, Random Forest.
   - **Horas para subir de nivel** (~1,6 h) → la predicción convertida en algo útil.
   - **Chip del veredicto** + «los modelos no coinciden» → regresión vs clasificación (Parada 7).
   - **Confianza media** → hay datos del mapa, pero no de un Hero 34 exactamente.
   - **Los mejores mapas para tu personaje** → el ranking de la regresión.
4. Cierra y vuelve a abrir: **predice solo**, porque recordó el personaje.
5. Abre un mapa que **nadie midió**, por ejemplo **Forest West of Henesys** (Victoria Road), con nivel 12:
   - el modelo cambia a **Regresión Lineal**;
   - la confianza pasa a **baja**;
   - di: «aquí el Random Forest se equivocaba más, y elegimos el modelo que generaliza mejor».
6. Opcional, para mostrar que es una API real: abre en el navegador
   `https://datos.henesys.city/v1/public/predict?map=10002021&class=Warrior&path=Hero&level=34&mode=solo`
   y se ve el JSON.

> Compass no muestra en ninguna parte el nombre de la fuente de los datos. En la exposición y el informe
> del curso sí puedes citar MCWO como origen.

## Preguntas probables y respuestas cortas

- **«¿Por qué no usar solo el Random Forest?»** Porque en mapas que nunca vio generaliza peor (R² 0,585
  vs 0,744 de la lineal). La elección depende del caso.
- **«¿Cómo sabe si el mapa tiene datos?»** Al entrenar se guarda `coverage.json`, con cuántos jugadores
  hay por clase, rama, modo, nivel y mapa.
- **«¿Qué pasa si llegan datos nuevos?»** Se reentrena solo. Si falla, quedan los modelos anteriores
  (escritura atómica).
- **«¿Cuánto tarda una predicción?»** Milisegundos. Los modelos se cargan una vez y quedan en memoria.
- **«¿Y el futuro?»** Fase 2: sumar al entrenamiento las sesiones que los propios usuarios de Compass
  envían al servidor, para que el modelo **mejore con su comunidad** y no dependa de una fuente externa.
