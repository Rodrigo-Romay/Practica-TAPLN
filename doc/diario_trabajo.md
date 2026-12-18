# Diario de trabajo

Proyecto: detección de noticias falsas en español con el corpus FakeDeS (IberLEF). Equipo: Hugo Toja, Rodrigo Romay y Brais Fojo.
Métrica oficial: F1 de la clase Fake. El mejor sistema de la competición sacó 0,7666.

El diario se reconstruye con el historial de commits (`git log --all`) y con las notas de trabajo de cada sesión. Cada entrada sigue el mismo formato: qué se hizo, descubrimientos, decisiones y qué quedó pendiente.

## 14-10-2026/22-10-2026 · Arranque, estructura y procesado inicial (ramas `feature/EstructuraProyecto` y `feature/InitialDataProcessing`)

**Qué se hizo.**
- Rodrigo creó el repositorio el 14-10.
- Se fijó la estructura de carpetas (`data/`, `doc/`, `notebooks/`, `results/`, `src/`), el `.gitignore` y `requirements.txt`.
- `src/process_data.py` convierte los `.xlsx` originales (`data/raw/`) en CSV homogéneos (`data/processed/train|dev|test.csv`).

**Decisiones.**
- Flujo de ramas: `feature/<tarea>` → `develop` → `main`, con *merge* `--no-ff`.
- `data/` (salvo `raw/`), `doc/` y la mayoría de `results/` no se versionan. Más adelante se versionaron `doc/` y los resultados de cada experimento; `data/processed` y `data/recent` siguen fuera.

## 21-10-2026/28-10-2026 · Análisis exploratorio del corpus (`notebooks/01_eda.ipynb`, rama `feature/EDA`)

**Qué se hizo.** Análisis exploratorio completo de FakeDeS con 12 secciones (carga, temas, fuentes, longitud, titulares vacíos, fugas léxicas, estilo, términos discriminativos, cambio de dominio, pares por evento, prueba de control, conclusiones). Código reutilizable en `src/eda_utils.py`; figuras en `results/figures/` y tablas en `results/eda/` (no se versionan, salvo los grupos de train).

**Descubrimientos.**
- `Text` ya contiene el titular en train/dev (97-99 %), pero no en test (0,2 %): `full_text` duplica el titular en train/dev. Además train/dev traen `*NUMBER*`/`*URL*` (76-79 % de los textos) y test trae cifras reales.

- `Source`/`Link` filtran la etiqueta: 105 de 109 dominios de train son de una sola clase (96 %). Una regla «clase mayoritaria del dominio» acierta el 98,5 % en dev. En test solo 31 de 246 dominios se vieron en train.
- Prueba de control (F1 Fake): solo dominio 0,924 en dev → 0,388 en test; TF-IDF palabras limpio 0,777 → 0,627; TF-IDF caracteres limpio 0,800 → 0,644; caracteres sin limpiar 0,799 → 0,728. Ninguno alcanza 0,76 en test.
- Cambio de dominio fuerte: términos COVID en el 3-4 % de train/dev frente al 60 % de test; 50,5 % de tipos fuera del vocabulario de train en test (37 % en dev); AUC adversarial 0,49 (train vs dev) y 0,93 (train+dev vs test), 0,91 sin términos COVID.
- Test es más largo (mediana 398 palabras de cuerpo, 51 % > 400, 17 % > 800) y tiene 72 titulares vacíos (12,6 %). El titular casi no aporta en dev (F1 0,780 → 0,783 sin él).
- Estilo: titular en MAYÚSCULAS (15 % Fake frente a 1,5 % True) y pocas cifras separan bien y de forma estable en dev; solo con estilo F1 0,704 en dev. Las señales léxicas fuertes son palabras funcionales (Fake) y cifras escritas con letras (True), es decir, registro, no hechos.
- Datelines tipo «México.- » son un 87-95 % Fake en train/dev y casi no existen en test.
- No hay pares true/fake casi duplicados en train (similitud máxima ≈ 0,34 con TF-IDF); `GroupKFold` y `StratifiedKFold` dan resultados parecidos (0,840 / 0,834).
- El modelo limpio infradetecta Fake en test (recall 0,52, 31 % de predicciones Fake) con AUC igual que el modelo sin limpiar (≈ 0,81): parece un problema de umbral/calibración bajo cambio de dominio.

**Decisiones.**
1. Preprocesado común: titular sin duplicar, limpieza de URLs, créditos, datelines, agencias, medios y menciones, cifras → `NUM`.

2. Prohibido como entrada: `Source`, `Link`, dominio y `Topic`. No usar longitud ni mayúsculas como atajos explícitos.
3. El sistema debe funcionar con solo el texto (titular opcional).
4. Validación con `GroupKFold` (grupos en `results/eda/10_train_grupos.csv`), informando F1 Fake, AUC y % de predicciones Fake; dev sobreestima test.
5. Chunking de ~300 palabras con ~50 de solape; texto íntegro hasta ~800 palabras para el clasificador.
6. Reglas de uso de test: sin etiquetas para decidir; solo descriptivas y la evaluación final.

**Qué quedaba por probar tras el EDA.** LLM zero/few-shot con y sin RAG; embeddings multilingües para pares semánticos; calibración del umbral bajo cambio de dominio sin etiquetas de test; *leave-topic-out* como proxy del cambio de dominio. Los cuatro puntos se abordaron en las tareas siguientes.

## 29-10-2026/01-11-2026 · Baselines TF-IDF (`notebooks/02_baselines.ipynb`, rama `feature/Baselines`)

**Qué se hizo.**
- Se crearon los módulos compartidos: `src/preprocessing.py`, `src/data_utils.py`, `src/baselines.py` y `src/evaluation.py`.
- Se probaron TF-IDF de palabras y de caracteres combinados con regresión logística, SVM lineal y ComplementNB, más dos baselines triviales.
- Validación: `GroupKFold` y *leave-topic-out*.
- Se comparó umbral base, umbral óptimo en dev y decisión por rango (50 % Fake), y se hizo un análisis de contribución del titular y de la limpieza.

**Descubrimientos.**
- En dev los lineales rondan 0,77-0,81 de F1 Fake (AUC 0,86-0,89) y las diferencias entre ellos están dentro del ruido. **char-SVM** es el mejor, con F1 0,806 y AUC 0,886.
- En test, char-SVM con decisión por rango saca **0,741** (AUC 0,812), y 0,745 entrenado con train + dev. Eso supera los baselines oficiales (BERT 0,7321; BOW-SVM 0,7217) pero no al primer clasificado (0,7666).
- La caída de dev a test es sobre todo de **calibración**, no de capacidad de ordenar. Con el umbral base solo se marca Fake el 32-34 % de test (F1 ≈ 0,65), y el umbral óptimo en dev no se traslada a test.
- Quitar el titular o no limpiar no cambia el F1 con rango (≈ 0,741). El 0,728 frente a 0,644 del EDA era un efecto de umbral.

**Decisiones.**
- char-SVM queda como *baseline* de referencia.
- La decisión por rango al 50 % es un **supuesto** (el balance de test no está documentado). La sensibilidad entre el 40 y el 60 % mueve el F1 de test entre 0,711 y 0,749.

## 03-11-2026/16-11-2026 · LLM zero/few-shot (`notebooks/03_llm.ipynb`, rama `feature/LLM`)

**Qué se hizo.**
- **Rodrigo, 03-11 a 04-11:** `src/llm.py` y piloto zero-shot en dev con Qwen3-8B, Llama 3.1-8B y Gemma 3-12B. La puntuación es `logit_diff`, la diferencia de logits entre «Falsa» y «Verdadera» en el primer token de la respuesta.
- **Hugo, 09-11:** se añadieron los modelos grandes (`gemma4-31b` y `qwen38-27b`, en 4 bits) y el ajuste de prompt y few-shot con k = 0, 4 y 8, en `src/llm_fewshot.py`. También la elección automática de la mejor configuración, por AUC con IC *bootstrap*.
- **Brais, 10-11 a 11-11:** prompt `detallado` y ejecución completa del cuaderno en Kaggle (2×T4).

**Descubrimientos.**
- **Piloto, AUC en dev:**

  | Modelo | AUC |
  |---|---|
  | `gemma4-31b` | 0,981 |
  | `qwen38-27b` | 0,973 |
  | Llama 3.1-8B | 0,944 |
  | Gemma 3-12B | 0,943 |
  | Qwen3-8B | 0,918 |

  Todos superan con holgura al char-SVM (0,886).
- **Problemas técnicos:**
  - Gemma 3 en fp16 daba NaN, así que se ejecutó en float32.
  - Llama 3.1 se quitó temporalmente por acceso restringido en Hugging Face y después se restauró.
  - Los modelos de 27-31B solo caben en 2×T4 con 4 bits.
- **El prompt `detallado` no aporta:** sus diferencias quedan dentro del ruido. **El few-shot sí:** el AUC sube con k en `gemma4-31b` (0,981 → 0,985 → 0,988) y en `qwen38-27b` (0,980 → 0,983 → 0,987). A cambio, el coste pasa de 3,2 a 7,2 y a 12,0 s por noticia.
- **Con el umbral 0,5 los modelos pequeños se sesgan:** Qwen3-8B predice Fake el 64,8 % de las veces y Gemma 3-12B solo el 40,0 %.
- **`p_fake` está saturada:** el 98,6 % de dev queda por debajo de 0,01 o por encima de 0,99. Ordena bien, pero no es una probabilidad.

**Decisiones.**
- Se elige **`gemma4-31b`, prompt `base` y 8 ejemplos fijos** (semilla 42, cuerpo recortado a 150 palabras). En dev: AUC 0,988 [0,978; 0,996], F1 0,942 y 47,9 % de predicciones Fake.
- **Cautela:** 6 de las otras 9 configuraciones son estadísticamente indistinguibles de la elegida. El criterio, mayor AUC, se fijó de antemano.
- Test se puntúa una sola vez y sin calcular métricas.

## 16-11-2026/18-11-2026 · RAG A y RAG B (`notebooks/04-rag_ejemplos.ipynb` y `05-rag_evidencias.ipynb`, rama `feature/RAG`)

**Qué se hizo.**
- **Infraestructura común:** `src/experiments.py` define los experimentos y `src/rag/index.py` el índice (embedder `BAAI/bge-m3`). `src/rag/evidence.py` contiene la interfaz `EvidenceSource`.
- **RAG A:** en lugar de 8 ejemplos fijos, se recuperan los vecinos más parecidos de train como ejemplos del prompt.
- **RAG B:** se recuperan evidencias externas de Wikipedia. En el primer intento no llegaba a lanzarse ninguna consulta; se corrigió `evidence.py` y se repitió la ejecución.

**Descubrimientos.**
- **RAG A no mejora al few-shot fijo:**
  - AUC: 0,986 frente a 0,988 en gemma (p = 0,58) y 0,985 frente a 0,987 en qwen (p = 0,66).
  - Frente al zero-shot sí sube el F1 (+0,04), pero la ganancia viene de *dar ejemplos*, no de que sean vecinos: el voto de los 5 vecinos da AUC 0,555.
- **Fake no satíricas** (lo más parecido a test que hay en dev): el F1 sube de 0,762 a 0,800, pero el AUC baja de 0,949 a 0,938. Solo hay unas 31 noticias, así que no es concluyente.
- **RAG B:**
  - El 53,4 % de las noticias recibe entre 1 y 3 artículos, pero en una revisión manual 0 de 13 trataban el mismo hecho, 4 la misma entidad y 9 eran ruido.
  - Wikipedia no cubre este tipo de noticias. Correr los LLM con estas evidencias costaría unas 3 h de GPU.

**Decisiones.**
- No se adopta RAG A: se mantiene el few-shot fijo con k = 8.
- **RAG B con Wikipedia se descarta** sin ejecutar los LLM con evidencias. Si se retoma, debería ser con verificadores (Maldita, Newtral) y reutilizando `EvidenceSource`.

## 18-11-2026/30-11-2026 · Calibración y configuración final (`notebooks/06_calibracion.ipynb`, rama `feature/Calibracion`)

**Qué se hizo.** Con dev y las puntuaciones ya guardadas, sin GPU y sin leer etiquetas de test, se decidieron tres cosas:
1. Dónde cortar `logit_diff`.
2. Si ese corte aguanta un cambio de tema, comprobado con *leave-topic-out*.
3. Si conviene un ensemble del LLM con el char-SVM.

**Descubrimientos.**
- **El umbral óptimo en dev (8,00)** sube el F1 de 0,942 a 0,956. En *leave-topic-out* la mejora media es de 0,0094, por debajo del 0,01 exigido de antemano. Además se concentra en *Sport* y *Entertainment*, mientras que *Politics*, el tema con más noticias, empeora.
- **Entre −5 y 5 el F1 apenas se mueve** (0,939-0,946).
- **La decisión por rango al 50 %** da 0,930 y oscila entre 0,882 y 0,952 según la proporción asumida.
- **El ensemble con char-SVM** solo empeora el AUC. Con pesos de 0,2-0,3 el F1 pasa de 0,942 a 0,946, por debajo del umbral de mejora.

**Decisiones.**
- **Configuración congelada** en `results/final/config_final.json`: `gemma4-31b`, prompt `base`, k = 8, umbral 0 y sin ensemble.
- La decisión por rango se guarda como variante transductiva, no como resultado principal.
- Ejecución final con `src/run_final.py` (`puntuar` → `baseline` → `predicciones` → `evaluar --final`), en la que `evaluar` solo puede ejecutarse una vez.

## 23-11-2026 · ¿Resultados inflados por contaminación? Prueba de memorización y noticias recientes

**Contexto.** El profesor señaló que los resultados casi perfectos en dev pueden deberse a que el corpus es antiguo (hasta 2021): los LLM de 2025-2026 pueden haber visto esas noticias, o los hechos que cuentan, durante su entrenamiento. Por eso propuso un conjunto de noticias sintéticas o recientes con el que contrastar.

**Qué se hizo.**
- `src/memorization.py` calcula cuatro medidas por noticia: *prefix match* (continuar el texto en greedy y comparar con el real), log-verosimilitud, **Min-K% Prob** (Shi et al., 2024) y el ratio con zlib (Carlini et al., 2021). Después compara el corpus con un **control** de noticias posteriores al corte del modelo mediante un AUC.
- `src/scrape_recent.py` descarga noticias recientes de dos fuentes:
  - las portadas RSS de El País, 20minutos, elDiario.es, El Mundo y BBC Mundo, que dan noticias reales;
  - los desmentidos de Newtral, EFE Verifica y Maldita, que tienen paginación.
- En total salen 754 artículos (492 noticias y 262 desmentidos) en `data/recent/recent.csv`.
- Ejecución en Kaggle con **Qwen3-8B** (4 bits): 100 noticias de test frente a 100 noticias recientes de control.

**Descubrimientos.**
- **AUC corpus-control:** Min-K 0,556, tok_match 0,518, prefix_match 0,499 y zlib 0,449. Todos rondan 0,5, así que **no hay evidencia de memorización literal** del corpus en Qwen3-8B.
- **Limitaciones:**
  - El clasificador es Gemma 4, no Qwen3-8B.
  - Que no haya memorización literal no descarta que el modelo *conozca los hechos*.
- **Un desmentido no es un bulo:** habla *sobre* la afirmación y tiene otro registro. Además, quitarle el «No,» del titular deja la frase verdadera. Por eso no sirve directamente como ejemplo Fake.

## 30-11-2026/01-12-2026 · Conjuntos recientes: originales y sintéticos (`src/extract_claims.py` y `src/evaluate_recent.py`)

**Qué se hizo.**
1. **Hoja de revisión manual** (`revision.csv`): de los 262 desmentidos se marcaron **70 como utilizables**. Para cada uno se escribió a mano la afirmación falsa y, en 22 casos, se copió el bulo original citado por el verificador. Se descartaron los multimedia, los resúmenes de varios bulos y los hechos antiguos.
2. **`originales.csv` (22 Fake + 22 True):** los bulos tal como circularon y noticias reales recortadas a la misma longitud. Ningún LLM interviene en este conjunto.
3. **`sinteticos.csv` (54 Fake + 54 True):** **Qwen3-8B** escribe una noticia breve a partir de un material.
   - **Material de cada clase:** para las Fake, la afirmación falsa; para las True, el titular y el principio de una noticia real.
   - **Controles de diseño**, tras revisar una primera versión que pedía «tono convencido» a los bulos e «informativo» a las verdaderas:
     - mismo prompt y mismos parámetros para las dos clases;
     - material de longitud comparable (mediana de 27 palabras en Fake y 23,5 en True);
     - un generador de otra familia que el clasificador;
     - clases equilibradas.
   - **Generación y revisión:** se generaron 148 textos (67 Fake y 81 True). En la revisión manual se descartaron 39 y se editaron 12. En las Fake se comprobó que el texto sigue afirmando el bulo y no lo matiza ni lo desmiente. La mediana quedó en 55-59 palabras, menos de lo que se pedía.
4. **Evaluación** con la configuración congelada, sin ajustar nada, mediante `src/evaluate_recent.py`. El char-SVM se entrena solo con train.
   - **Referencia `dev_corto`:** dev recortado a la longitud de los sintéticos. Sin ella, una caída por longitud se confundiría con una caída por antigüedad.
   - **Control `svm_interno`:** un SVM entrenado y validado dentro de cada conjunto, para ver si las clases se separan solo por tema o estilo.

**Descubrimientos.**

| Conjunto | LLM: F1 / AUC | char-SVM: F1 / AUC | `svm_interno` (AUC) |
|---|---|---|---|
| dev (completo) | 0,942 / 0,988 | 0,806 / 0,886 | – |
| dev_corto | 0,910 / 0,976 | 0,675 / 0,716 | – |
| originales (44) | 0,837 / 0,897 | 0,667 / 0,616 | 0,52 |
| sintéticos (108) | 0,752 / 0,794 | 0,633 / 0,604 | 0,83 |

- **Recortar dev ya cuesta mucho al SVM** (el AUC baja de 0,886 a 0,716 y predice Fake el 90 %), pero muy poco al LLM.
- **Caída del LLM frente a `dev_corto`:**
  - En sintéticos, el AUC baja **0,18 [0,10; 0,27]**, una caída significativa.
  - En originales baja 0,08 [−0,01; 0,19], que no es concluyente con 44 noticias.
- **El LLM sigue muy por encima del SVM** en los conjuntos recientes.
- **En originales**, el SVM se desploma: predice Fake el 93 %.
- **Sintéticos no es un conjunto limpio:** el `svm_interno` alcanza 0,83, es decir, las clases se distinguen por tema o estilo (bulos políticos o electorales frente a noticias generalistas). **Originales sí lo es (0,52)**, pero es pequeño.

**Decisiones.**
- **Lectura:** el rendimiento en dev está **probablemente inflado** por la antigüedad del corpus, el estilo o ambas cosas, pero el LLM conserva un rendimiento alto con noticias posteriores a su corte.
- **Confusión abierta:** la caída en sintéticos mezcla *antigüedad* con *estilo neutralizado* por el generador. Para separarlas hace falta un diseño 2×2 (ver tarea H1 en `doc/tareas_equipo.md`).
- La configuración congelada no se modifica por estos resultados.

## 11-12-2026 · Evaluación final en test (`src/run_final.py`, rama `feature/Calibracion`)

**Qué se hizo.** Con la configuración congelada el 18-11 se ejecutaron `baseline`, `predicciones` y, una sola vez, `evaluar --final` (Hugo Toja), que quedó registrada en `results/test_evaluations.log`. Test son las 572 noticias de la partición oficial. Los resultados están en `results/final/` (métricas, comparación, desglose y sensibilidad) junto con los ficheros de entrega.

**Descubrimientos.**

| Sistema | Decisión | F1 Fake [IC 95 %] | AUC [IC 95 %] | % pred. Fake |
|---|---|---|---|---|
| `gemma4-31b` (k = 8, umbral 0) | umbral (**oficial**) | **0,857** [0,824; 0,888] | **0,951** [0,934; 0,967] | 40,6 % |
| `gemma4-31b` | rango 50 % (transductiva) | 0,878 [0,847; 0,905] | 0,951 | 50 % |
| char-SVM | umbral | 0,649 [0,597; 0,698] | 0,816 | 30,8 % |
| char-SVM | rango 50 % (transductiva) | 0,745 [0,703; 0,783] | 0,816 | 50 % |

- **El LLM supera el objetivo de 0,7666** (mejor sistema de FakeDeS), también con el IC inferior (0,824). La comparación es indicativa: usamos un LLM reciente que pudo haber visto estas noticias.
- **Ventaja significativa sobre el char-SVM:** F1 +0,208 [0,159; 0,259] con umbral y +0,133 con rango; AUC +0,135 [0,102; 0,168]; p ≈ 0 en todos.
- **De dev a test:** el LLM pasa de F1 0,942 y AUC 0,988 a 0,857 y 0,951. El SVM pasa de AUC 0,886 a 0,816 y de F1 0,806 a 0,649. Los dos sufren el cambio de dominio, el LLM bastante menos.
- **Es un problema de calibración, como en el SVM:** el AUC se mantiene, pero con umbral 0 solo se marca Fake el 40,6 % (real: 50 %). Precisión 0,957 y recall 0,776: el modelo es prudente y deja pasar bulos. Con rango 50 % el F1 sube a 0,878 a costa de más falsos positivos (35 frente a 10).
- **El umbral 8,00 óptimo en dev** (que en `06_calibracion` no se adoptó por no superar el 0,01 de mejora en *leave-topic-out*) tampoco habría ayudado en test: al ser más exigente marca aún menos Fake y baja el F1 de 0,857 a 0,845 (recall 0,745). Es una comprobación descriptiva, hecha después de la evaluación, y respalda la decisión de no adoptarlo.
- **Sensibilidad al supuesto del 50 %:** entre el 40 y el 60 % el F1 de Gemma se mueve entre 0,850 y 0,880.
- **COVID frente a no COVID:** F1 0,844 y 0,871, AUC 0,956 y 0,941. Para el LLM **el cambio de dominio COVID casi no importa**; el SVM sí sufre más en COVID (0,603 frente a 0,696).
- **Longitud:** el AUC del LLM es 0,955 (≤ 400 palabras), 0,929 (401-800) y 0,980 (> 800). El char-SVM casi no marca Fake en textos largos (F1 0,08 por encima de 800).
- **Sin titular (72 noticias):** todas son Fake, así que solo hay recall y no se puede calcular AUC. No es comparable y no debe citarse como «funciona mejor sin titular».

**Decisiones.**
- Estos son los resultados finales y la configuración **no se vuelve a tocar**.
- El resultado principal es el de **umbral 0**; el de rango 50 % se informa como variante transductiva.
- **Limitaciones para la memoria:** la caída de dev a test mezcla el optimismo de haber elegido la configuración en dev con el cambio de dominio, y no se pueden separar con estos datos. Además, en los conjuntos recientes el AUC era menor (0,79-0,90) que en test (0,951), lo que sugiere que test, anterior a 2022, sigue siendo más fácil para el modelo que noticias posteriores a su corte; las muestras recientes son pequeñas.

## 11-12-2026 · Plan de exploración

**Estado.** El núcleo del proyecto está completo, congelado y evaluado en test (Gemma F1 0,857, AUC 0,951; char-SVM F1 0,649, AUC 0,816).

**Plan.** A partir de aquí el objetivo es explorar técnicas y entender el comportamiento del modelo, no subir la nota. El detalle de cada tarea está en `doc/tareas_equipo.md`; el resultado, en la última entrada.

| Quién | Tareas planificadas |
|---|---|
| Hugo | Calibración de probabilidades; estilo frente a antigüedad (diseño 2×2) |
| Rodrigo | Memorización con un modelo de la familia Gemma, cruzada con los aciertos del clasificador; sensibilidad a la selección y el orden de los ejemplos few-shot |
| Brais | Fine-tuning de un encoder en español (BETO o MarIA); sondas lineales sobre estados ocultos y embeddings |
| Opcional | RAG con verificadores (*claim retrieval*); mini app o API de demostración |

## 11-12-2026/15-12-2026 · Calibración de probabilidades (`notebooks/07_calibracion_probabilidades.ipynb`)

**Qué se hizo.** Solo CPU y puntuaciones ya guardadas. Se compararon `p_fake` original, *temperature scaling* (`sigmoid(logit_diff / T)`) y Platt (`sigmoid(a·logit_diff + b)`), medidos con ECE (10 bins) y Brier. En dev se ajustó con validación cruzada de 5 pliegues; en el resto se aplicó el ajuste de todo dev. El 15-12 se añadieron los IC por *bootstrap* (2.000 réplicas, con diferencias emparejadas) y test, que es solo descriptivo y no interviene en ningún ajuste. Resultados en `results/calibracion/`.

**Descubrimientos.**

| ECE | original | temperature | Platt | mejora con temperature [IC 95 %] |
|---|---|---|---|---|
| dev | 0,056 | 0,029 | 0,032 | 0,027 [−0,005; 0,036] |
| test | 0,128 | 0,097 | 0,105 | 0,031 [0,014; 0,042] |
| dev_corto | 0,095 | 0,065 | 0,053 | 0,030 [0,002; 0,047] |
| originales | 0,156 | 0,103 | 0,122 | 0,053 [−0,042; 0,076] |
| sintéticos | 0,266 | 0,208 | 0,218 | 0,058 [0,009; 0,075] |

- **Saturación:** entre el 89 % (originales) y el 99 % (dev) de las noticias tienen `p_fake` por debajo de 0,01 o por encima de 0,99. El AUC no cambia, porque las transformaciones son monótonas.
- **Temperature scaling (T = 6,14) reduce el ECE en los cinco conjuntos,** pero en dev y en originales la mejora no es concluyente. Platt no aporta una ventaja clara.
- **Ninguna versión queda bien calibrada fuera de dev.**
- **El sesgo de nivel cambia de signo:** en test se predice Fake de menos (40,6 % frente al 50 % real) y en sintéticos de más (58,3 %). Un único desplazamiento ajustado en dev no puede corregir los dos.
- **Los errores son bastante seguros:** el |logit| medio es 10-16 en los fallos y 18-23 en los aciertos.

**Decisiones.**
- `p_fake` no debe interpretarse como probabilidad. Para una demo, usar `sigmoid(logit_diff / 6,14)` y avisar de que fuera de dev sigue sobreconfiada.
- No cambia la configuración congelada.
- **Pendiente:** *contextual calibration* (Zhao et al., 2021), opcional y con GPU. Se hizo el 16-12 y dio un resultado negativo.

## 15-12-2026 · Estilo frente a antigüedad: diseño 2×2 (`src/rewrite_dev.py`, `src/evaluate_recent.py`, rama `feature/Estilo2x2`)

**Contexto.** En sintéticos el AUC del LLM cae 0,18 respecto a `dev_corto`, pero esa caída mezcla *antigüedad* con *estilo neutralizado* por el generador. Para separarlas se pasa por el mismo generador noticias antiguas.

**Qué se hizo.**
- **Material:** 70 Fake + 70 True de dev, con el titular y el principio del texto (mediana de 24 y 27,5 palabras), con las mismas restricciones de longitud que los sintéticos (sin `*NUMBER*`/URL ni datelines).
- **Generación** con Qwen3-8B (4 bits) y el mismo prompt para las dos clases, en Kaggle (2×T4): salieron 137 de 140 textos.
- **Revisión manual:** se excluyeron 7 (5 Fake y 2 True) que no afirmaban el bulo, tenían comentarios del propio modelo o no eran una noticia. Quedaron 64 Fake + 64 True, emparejados con su noticia de dev por `Id_dev`.
- **Puntuación** con la configuración congelada (`gemma4-31b`, prompt `base`, k = 8, umbral 0). La comprobación con 10 noticias de dev reprodujo las decisiones (10/10, diferencia mediana 0,00).
- **Análisis** (`evaluate_recent.py evaluar`): cada texto reescrito se compara con su propia noticia de dev (`dev_corto` restringido a esos `Id_dev`). IC 95 % por *bootstrap* pareado. Efecto positivo = empeora. Resultados en `results/recent/efectos_2x2.csv`.

**Descubrimientos.**

| AUC | texto original | texto reescrito |
|---|---|---|
| **LLM, antiguo (dev)** | 0,976 [0,952; 0,992] | 0,921 [0,873; 0,961] |
| **LLM, reciente** | 0,897 [0,787; 0,985] | 0,794 [0,704; 0,873] |
| char-SVM, antiguo | 0,763 | 0,533 |
| char-SVM, reciente | 0,616 | 0,604 |

| Efecto en el AUC del LLM | valor [IC 95 %] |
|---|---|
| Reescribir (media de las dos antigüedades) | 0,079 [0,005; 0,145] |
| Antigüedad (media de los dos estilos) | 0,103 [0,036; 0,178] |
| Antigüedad con texto original | 0,079 [−0,011; 0,188] |
| Antigüedad con texto reescrito | 0,127 [0,036; 0,224] |
| Interacción | 0,048 [−0,097; 0,177] |

- **Los dos efectos existen en el LLM.** Reescribir cuesta unos 0,08 de AUC y la antigüedad unos 0,10, ambos con IC que no incluyen 0, pero con IC que se solapan: no se puede decir cuál pesa más. La interacción no es concluyente.
- **La caída en recientes no es solo estilo.** Con texto reescrito (mismo estilo en antiguo y reciente) sigue habiendo una caída de 0,127 [0,036; 0,224] por antigüedad. Esto matiza la lectura de la prueba de memorización, que apuntaba más al estilo.
- **Reescribir sesga la decisión:** con texto reescrito el LLM marca Fake el 67 % (real: 50 %), con recall 0,94 y precisión 0,70 (26 falsos positivos), y el F1 pasa de 0,896 a 0,800. El AUC cae menos (0,055) que el F1, así que parte de la pérdida es de umbral y no de ordenación.
- **El char-SVM se hunde al reescribir en dev** (AUC 0,763 → 0,533, efecto 0,229 [0,122; 0,334]): se apoyaba en señales de estilo que el generador borra. Su `svm_interno` en `dev_reescrito` es 0,55, así que el conjunto **no** separa las clases por tema o estilo, a diferencia de sintéticos (0,83).
- **El LLM sigue por encima del SVM** también con texto reescrito (AUC 0,921 frente a 0,533 en antiguo).

**Decisiones.**
- Lectura: el rendimiento en dev está algo inflado tanto por el estilo del corpus como por su antigüedad, y el LLM conserva un AUC de 0,79-0,92 con noticias reescritas y recientes. La configuración congelada no se modifica.
- **Limitaciones:** (1) «reescribir» mezcla neutralizar el estilo con perder información, porque el generador parte de unas 25 palabras; el efecto mide las dos cosas juntas. La entrada del 16-12 (sensibilidad a la entrada) lo separa: recortar a esas palabras no cuesta AUC, así que la caída es de reescribir. (2) Las celdas recientes son otras noticias (originales 44, sintéticos 108) y su tema (bulos políticos o electorales) difiere del de dev: la antigüedad va mezclada con el tema. (3) Las muestras son pequeñas y los IC anchos. (4) El generador (Qwen3-8B, 4 bits) introduce algunas alucinaciones en los textos, que no cambian la etiqueta.

## 15-12-2026 · ¿Por qué marca más Fake el texto reescrito? (`src/analisis_reescrito.py`, rama `feature/ErroresReescrito`)

**Contexto.** En el 2×2, con texto reescrito el LLM predice Fake el 67 % de las veces (real: 50 %) y el F1 baja de 0,896 a 0,800. Hipótesis de partida: *lo vago y neutro le suena a Fake*. Solo CPU y puntuaciones ya guardadas.

**Qué se hizo.**
- Cambio de margen (`logit_diff`) de cada noticia al reescribirla, comparada con ella misma (`dev_corto`), por clase, con IC por *bootstrap* y test exacto de los cambios de decisión.
- Asociación (Spearman, p sin corregir) de rasgos sencillos del texto reescrito con el margen y con su cambio: coletillas de vaguedad («no se brindaron detalles», «se espera», «podría»…), frases genéricas, cifras, comillas, nombres propios y longitud.
- Lectura manual de los 18 True que pasan a predecirse Fake solo tras reescribir, comparando cada texto con su material (`results/recent/analisis_reescrito_codificacion.csv`).

**Descubrimientos.**
- **El desplazamiento es asimétrico:** los True suben una mediana de 3,9 puntos de margen hacia Fake [1,2; 9,5] y pasan de predecirse Fake el 15,6 % al 40,6 % (18 pasan y solo 2 dejan de serlo, p = 0,0004). Los Fake no se mueven (mediana −0,09 [−0,57; 0,13], 93,8 % antes y después). Por eso suben el recall (0,94) y los falsos positivos (26), mientras que el AUC cae poco.
- **La hipótesis de la vaguedad no se sostiene:** ningún rasgo de vaguedad, genericidad o longitud se asocia con el margen de los True (|ρ| ≤ 0,16, p > 0,2), y las coletillas aparecen casi igual en Fake (0,59 por texto) que en True (0,45). El texto reescrito no delata la clase por estilo (coherente con `svm_interno` = 0,55).
- **Lo que sí aparece al leer los casos:** de los 18, 5 llevan un dato inventado o cambiado por el generador (por ejemplo, «Messi no podrá jugar por una lesión» cuando el material solo critica a la selección, o un «líder del PAN» para El Bronco), 5 llevan relleno que no estaba en el material («no se especifican los hechos») y 8 son fieles y sin defecto visible. En los primeros, marcar Fake no es del todo un error del modelo: el texto reescrito ya no cuenta lo que dijo la noticia.
- **Solo en Fake, más nombres propios se asocian a mayor margen** (ρ = +0,31, p = 0,014), pero entre 26 pruebas sin corregir no es concluyente.

**Decisiones.**
- No se modifica la configuración congelada.
- Lectura: la subida de falsos positivos no se debe al estilo vago, sino a que el reescrito de una noticia verdadera puede **dejar de ser verdadero** (el generador inventa o cambia datos), de modo que `dev_reescrito` tiene algo de ruido de etiqueta en la clase True. Esto es otra limitación del 2×2 y una razón más para no sobreinterpretar el efecto de «reescribir».
- **Limitaciones:** la lectura de los 18 casos la hizo quien analizaba y sabía qué predijo el modelo, así que puede estar sesgada y conviene que la confirme otra persona. 18 casos son pocos, y los rasgos son proxies sencillos.
- **Pendiente (hecho en la entrada siguiente):** una revisión de los 128 textos reescritos buscando datos inventados, para saber cuánto ruido de etiqueta hay de verdad.

## 15-12-2026 · Revisión de los 128 reescritos: ¿cuánto ruido de etiqueta hay? (`src/analisis_reescrito.py`, rama `feature/RevisionCiega`)

**Qué se hizo.** Se leyeron los 128 textos de `dev_reescrito` junto a su material, en orden aleatorio y **sin ver la clase ni la predicción del LLM**, y se anotó un veredicto por texto (`results/recent/revision_ciega_reescrito.csv`). Solo después se cruzó con la clase y la decisión de Gemma. Los veredictos son:
- **fiel:** cuenta lo mismo que el material;
- **relleno:** añade «no se detalla…» o comentarios del propio generador;
- **inv_leve:** añade un dato plausible que no estaba;
- **inv_grave:** inventa o cambia un dato, o pierde la afirmación del material (por ejemplo, cambia quién habla o quién es el candidato).

**Descubrimientos.**

| Veredicto | True (n) | True: % predicho Fake | Fake (n) |
|---|---|---|---|
| fiel | 35 | 29 % | 27 |
| relleno | 9 | 67 % | 14 |
| inv_leve | 14 | 36 % | 17 |
| inv_grave | 6 | 83 % | 6 |

- **Solo el 48 % de los reescritos es fiel** (62 de 128). Un 9 % tiene datos graves inventados o cambiados, y es igual en las dos clases (6 y 6), así que no sesga una clase frente a la otra.
- **Hay ruido de etiqueta real en True.** Con un dato grave inventado, 5 de 6 se predicen Fake (frente a 10 de 35 en los fieles, p = 0,018). De los 18 casos nuevos de falso positivo, 5 son de este tipo.
- **Matiz sobre la entrada anterior:** el relleno explícito («no se especifican los hechos») sí se asocia a más Fake en los True (6 de 9 frente a 10 de 35, p = 0,053), aunque la medida automática por palabras no lo captaba. La hipótesis de la vaguedad no queda del todo descartada, pero con 9 textos no es concluyente.
- **No todo es ruido:** los True **fieles** también suben, de un 11 % a un 29 % predichos Fake (mediana de margen +1,5). Reescribir sesga algo la decisión aunque el texto sea correcto.
- **El efecto sobre el AUC apenas depende de este ruido:** quitando los 12 con dato grave, el AUC reescrito pasa de 0,921 a 0,934 (con dev_corto en 0,972), es decir, una caída de 0,038 en lugar de 0,055. Quitando también los de dato leve (85 textos) la caída es 0,045. Es una sensibilidad descriptiva: quitar casos por haber sido marcados es una selección, no una corrección.
- **Una Fake pierde el bulo:** el texto de Id_dev 38 («La procrastinación será ilegal») acabó afirmando solo que es una «epidemia» y debió excluirse en la revisión anterior; también hay ruido en Fake, aunque no cambia la predicción.

**Decisiones.**
- El efecto de «reescribir» sobre el AUC en el 2×2 se mantiene como está, con la salvedad de que una parte pequeña (≈ 0,01-0,02 de AUC) puede venir de datos inventados.
- No se rehace `dev_reescrito`. Si se quisiera una versión limpia, habría que quitar los 12 de dato grave y volver a puntuar.
- **Limitaciones:** (1) no es una revisión totalmente ciega, porque quien la hizo había visto antes 18 de estos textos con su predicción; en ellos el veredicto coincide con la codificación previa (16 de 18), pero esa coincidencia no es independiente. (2) Un solo anotador y categorías subjetivas, sobre todo entre `inv_leve` y `fiel`. (3) Muestras pequeñas en cada celda. Conviene que una segunda persona del equipo repita la revisión sin ver los resultados.

## 15-12-2026 · ¿Se complementan los modelos? (`src/complementariedad.py`, rama `feature/Complementariedad`)

**Qué se hizo.** Solo dev y puntuaciones ya guardadas (CPU, sin test). Se compararon cinco modelos con el mismo prompt `base` y sin ejemplos (Gemma 4 de 31B, Qwen3.8 de 27B, Gemma 3 de 12B, Llama 3.1 de 8B y Qwen3 de 8B) y las dos mejores configuraciones con ejemplos (Gemma 4 congelada y Qwen3.8 de 27B con prompt detallado, k = 8). Decisión con umbral 0.

**Descubrimientos.**
- **Los errores no se complementan, se comparten.** La correlación (phi) entre los errores de los modelos zero-shot va de 0,20 a 0,54. Si cada modelo fallara con independencia, esperaríamos 4,7 noticias que fallen 3 o más de los 5 modelos y hay **24**; fallan los 5 a la vez **5 noticias** (esperadas: casi 0).

| Noticias que fallan k de 5 modelos | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| observadas | 185 | 60 | 21 | 12 | 7 | 5 |
| esperadas si fueran independientes | 141 | 111 | 33 | 4 | 0,3 | 0 |

- **El ensemble no mejora al sistema congelado** (media de logits tipificados, IC por *bootstrap* pareado):

| Ensemble menos `gemma4_k8` | ΔAUC [IC 95 %] | ΔF1 [IC 95 %] |
|---|---|---|
| `gemma4_k8` + `qwen27_k8` | +0,001 [−0,001; 0,004] | +0,010 [−0,005; 0,027] |
| 3 mejores zero-shot | −0,009 [−0,017; −0,002] | −0,002 [−0,028; 0,021] |
| 5 zero-shot | −0,017 [−0,033; −0,004] | −0,015 [−0,044; 0,012] |

  Añadir modelos más flojos **empeora** el AUC. Con los dos mejores, la ganancia no es distinguible de cero.
- **Con 24 noticias difíciles compartidas, el tope en dev está cerca.** Si siempre eligiéramos al modelo acertado, solo fallarían 5 de 290 (98,3 %), pero eso no es alcanzable sin saber cuál acierta.
- **El desacuerdo avisa de la duda, pero la propia confianza del modelo avisa mejor.** Cuando los 5 zero-shot coinciden (190 noticias), el sistema congelado acierta el 97,9 %; si discrepan (100), el 88,0 %. En cambio, en la mitad de noticias donde Gemma 4 tiene mayor |logit| acierta el **100 %**, y en la otra mitad el 89 %. Esta es la base de la predicción selectiva.
- **Qué noticias son las difíciles.** De las 24 que fallan 3 o más modelos, 12 son True y 12 Fake, y no se concentran en un tema (7 son de política frente al 33 % de dev). Al leer las 12 que fallan 4 o 5 modelos, varias parecen tener una **etiqueta discutible**, aunque es un juicio de quien hizo el análisis, sin verificar: Id 24 es un titular absurdo («Francia contra Bélgica en los premios Nobel de literatura») sobre una noticia de fútbol etiquetada True; Id 107 es un artículo explicativo sobre una disputa fiscal etiquetado Fake; Id 61 cuenta que unos vecinos rechazan un campo solar (también etiquetado Fake).
- **Nota aparte:** el Id 78 (Fake) tiene letras cirílicas camufladas entre las latinas, y Gemma 4 lo da por verdadero. Hay 7 casos en train y 2 en dev, todos Fake, y ninguno en test: son pocos, pero es un truco de formato que conviene tener en cuenta.

**Decisiones.**
- No se adopta ningún ensemble: la configuración congelada no cambia.
- Lectura: el error que queda en dev no es de «poca diversidad de modelos», sino de noticias difíciles para todos, y parte puede ser **ruido de etiqueta del corpus**. Más modelos no lo arreglan.
- **Limitaciones:** (1) es dev, donde se eligió la configuración, así que el 94,5 % del sistema congelado es optimista; (2) los modelos zero-shot difieren en tamaño y precisión numérica (Gemma 3 en float32, Llama con p_formato 0,969), y los pilotos no usan los mismos ejemplos que las configuraciones finales; (3) la tipificación de logits usa la media y la desviación de dev; (4) la comparación con «independientes» es un punto de referencia sencillo: las noticias difíciles lo son para todos, que es justo lo que se observa.
- **Pendiente:** que una segunda persona revise las 24 noticias difíciles (`results/llm/complementariedad_dificiles.csv`) para saber cuántas tienen una etiqueta dudosa.

## 15-12-2026 · Memorización y conocimiento del hecho con Gemma (`notebooks/10_memorizacion_gemma.ipynb`, rama `feature/Memorizacion`)

**Contexto.** Continuación del 23-11 (tarea R1). La prueba con Qwen3-8B tenía dos limitaciones: el modelo no era el clasificador y solo medía memorización literal, no si el modelo conoce los hechos.

**Qué se hizo.** Todo con el clasificador congelado, `gemma4-31b` (4 bits), en Kaggle con 2×T4 (unas 3 h 20 min). Corte de entrenamiento de Gemma 4: enero de 2025, así que el control (sept.-nov. de 2026) es válido.
- **A. Memorización literal** (`src/memorization.py`, ahora reanudable y con `n_marcadores`): Min-K% Prob, NLL, zlib y continuación greedy sobre dev entero (291), 200 noticias de test y 200 noticias reales recientes como control.
- **B. Conocimiento del hecho** (`src/conocimiento.py`, nuevo): con solo el titular (o la primera frase si no hay), dos preguntas de respuesta Sí/No, leídas como log P(Sí) − log P(No): «¿Conocías este hecho?» y «Según lo que sabes, ¿ocurrió esto?». Se aplicaron a dev, test, control, originales y sintéticos. `p_formato` ≥ 0,996 en todas: el modelo siempre responde Sí o No.
- **C. Cruce con el clasificador** (`src/analisis_memorizacion.py`, nuevo): Spearman (también parcial por `n_marcadores` y por clase) entre cada medida de reconocimiento y el margen del clasificador en dev, y AUC del clasificador por cuartiles.
- Resultados en `results/memorizacion/`.

**Descubrimientos.**

| Medida | AUC |
|---|---|
| Min-K, test frente a control | 0,519 |
| tok_match / prefix_match / zlib, test frente a control | 0,509 / 0,495 / 0,475 |
| Familiaridad, True del corpus frente a control (dev / test) | 0,651 / 0,683 |
| «¿Ocurrió esto?» con solo el titular: dev / test / originales / sintéticos | 0,841 / 0,786 / 0,727 / 0,595 |
| Clasificador con la noticia entera (referencia) | 0,988 / 0,951 / 0,897 / 0,794 |

- **No hay memorización literal**, igual que con Qwen3-8B. Dev sale incluso por debajo de 0,5 (más raro que el control por los marcadores y el formato crudo), así que la comparación válida es test.
- **Hay algo de conocimiento de los hechos:** dice conocer el 20-23 % de los titulares del corpus frente al 9,5 % del control y el 2,3 % de originales. Parte puede ser registro (medios mexicanos, 2018-2021).
- **El titular solo ya clasifica bastante**, pero sobre todo por estilo: en originales, que el modelo no puede conocer, sigue en 0,727. Lo atribuible al conocimiento es como mucho la diferencia con el corpus (≈ 0,06-0,11).
- **Cruce en dev:** las medidas literales no se relacionan con el margen (ρ ≈ 0) y el AUC por cuartiles de Min-K es plano (0,995 / 0,990 / 0,974 / 0,990). La familiaridad sí: ρ = +0,42 en True y −0,27 en Fake. `sabe` (el titular apunta a la respuesta correcta) tiene ρ = 0,49. Aun así, en el cuartil donde el titular engaña al modelo el clasificador mantiene **AUC 0,984 y 90 % de exactitud** (frente a 1,000 y 98,6 % en Q4).

**Decisiones.**
- El 0,988 de dev **no se debe a memorización literal** y solo en pequeña parte al conocimiento de los hechos: el clasificador sigue en ≈ 0,98 donde menos conoce. La caída en los conjuntos recientes es compatible con un cambio de estilo y distribución, pero aquí no se puede separar de la antigüedad; el diseño 2×2 encontró efecto de los dos.
- No cambia la configuración congelada.
- **Limitaciones:** control solo de medios españoles; cuartiles de unas 72 noticias con AUC cerca de 1 (IC anchos); la pregunta mide lo que el modelo *dice* saber.

## 15-12-2026 · ¿Qué noticias conviene mandar a revisión? (`notebooks/11_clasificacion_selectiva.ipynb`, rama `feature/ClasificaionSelectiva`)

**Qué se hizo.** Brais retomó la observación de la prueba de complementariedad. Con las puntuaciones guardadas de Gemma 4 (8 ejemplos), ordenamos las noticias por el valor absoluto de `logit_diff`. Cuanto más cerca de cero, más dudosa es la decisión. Medimos la **cobertura** (% de noticias que responde el modelo) y el **riesgo** (% de errores entre las que responde).

- En `src/selective.py` comparamos dos formas de decidir qué revisar. Si se conoce el lote completo, se puede reservar un porcentaje de las noticias más dudosas. Si llegan de una en una, hace falta un umbral fijo.
- Para la segunda opción fijamos en dev el margen que permite responder al 80 % (19,1863) y lo aplicamos al resto. Usamos las predicciones ya guardadas de test. Resultados en `results/selectiva/`.

**Descubrimientos.** Con el mismo umbral en los cinco conjuntos:

| Conjunto | Responde | Cobertura | Errores derivados a revisión / totales | Riesgo |
|---|---:|---:|---:|---:|
| Dev | 232/290 | 80,0 % | 15/16 | 0,4 % |
| Dev corto | 202/290 | 69,7 % | 20/26 | 3,0 % |
| Test | 465/572 | 81,3 % | 40/74 | 7,3 % |
| Originales recientes | 19/44 | 43,2 % | 7/7 | 0,0 % |
| Sintéticos recientes | 58/108 | 53,7 % | 17/29 | 20,7 % |

- En test, **revisando el 18,7 % de las noticias se localizaría el 54,1 % de los fallos**. Quedan 34 errores entre las 465 respuestas automáticas.
- Al recortar las mismas noticias de dev hay que revisar 30 más y aun así se escapan 6 errores frente a 1. En sintéticos, incluso derivando casi la mitad del lote, falla una de cada cinco respuestas automáticas.

**Decisiones.** El margen sirve para priorizar la revisión. El volumen de trabajo y el riesgo cambian según el conjunto. En originales el 0 % de error corresponde a solo 19 respuestas. La prueba mide qué fallos llegarían al revisor, sin presuponer que este los corregiría todos.

## 15-12-2026 · Ensemble de Gemma y Qwen (`notebooks/17_ensemble_llms.ipynb`, rama `feature/Ensemble2Mejores`)

**Qué se hizo.** Brais probó si aprender los pesos de los dos finalistas aporta algo frente a promediar sus márgenes. En las 290 noticias de dev, Gemma 4 (base, k = 8) y Qwen (detallado, k = 8) discrepan en 20. Gemma acierta 14 de ellas y Qwen 6. Ambos fallan otras 10.

- En `src/ensemble_llms.py` ajustamos una regresión logística con los dos márgenes y, como control, otra con Gemma sola. Validación cruzada estratificada de 5 pliegues. Para predecir cada pliegue, tanto el escalado como la regresión se ajustaron en los otros cuatro. Resultados en `results/ensemble_llms/`.

**Descubrimientos.**

| Sistema | AUC | F1 Fake | Falsos positivos | Falsos negativos |
|---|---:|---:|---:|---:|
| Gemma | 0,988 | 0,942 | 8 | 8 |
| Qwen | 0,987 | 0,918 | 19 | 5 |
| Media de márgenes | 0,989 | 0,942 | 8 | 8 |
| Regresión con Gemma | 0,987 | 0,942 | 8 | 8 |
| Regresión con Gemma y Qwen | 0,988 | 0,953 | 5 | 8 |

- La media reproduce las 290 decisiones de Gemma. La regresión conjunta **corrige tres verdaderas marcadas como Fake** (Id 122, 138 y 283) y conserva todos los aciertos. El AUC apenas cambia.
- En 20 repartos adicionales de los pliegues mejora siempre frente al control con Gemma sola (Δ F1 medio +0,0094). En el reparto inicial, el IC del 95 % frente a Gemma incluye el cero (Δ F1 +0,0103, IC [0,0000; 0,0238], 5.000 réplicas de *bootstrap* pareado).

**Decisiones.** Mantenemos Gemma sola en el sistema congelado. La ganancia se concentra en tres noticias de dev, donde ya habíamos elegido los finalistas. Las 20 repeticiones miden sensibilidad al reparto de esas mismas noticias. Queda por comprobar si la mejora se mantiene fuera de dev.

## 15-12-2026/16-12-2026 · Sondas lineales sobre BGE-M3 y las 60 capas de Gemma (`notebooks/18_sondas_lineales.ipynb`, rama `feature/SondasInternasGemma`)

**Qué se hizo.** Brais (tarea B2). Con los modelos congelados, extrajimos en Kaggle las representaciones de 1.118 noticias. Para BGE-M3 promediamos los vectores de los fragmentos de cada noticia y normalizamos el resultado. Para Gemma 4 31B a 4 bits guardamos el vector del último token del prompt en cada bloque de texto. En la misma pasada recogimos la respuesta directa de Gemma **sin ejemplos** para comparar con las sondas en igualdad de contexto.

- En `src/linear_probes.py` entrenamos una regresión logística por representación (C = 0,01) con las 676 noticias de train. Elegimos la capa por AUC en dev y mantuvimos esa elección en los dos conjuntos recientes. Resultados en `results/sondas/`.

**Descubrimientos.** AUC / F1 Fake:

| Sistema | Dev (290) | Originales (44) | Sintéticos (108) |
|---|---:|---:|---:|
| BGE-M3 | 0,807 / 0,718 | 0,787 / 0,694 | 0,676 / 0,565 |
| Gemma directa, k = 0 | 0,983 / 0,919 | 0,932 / 0,818 | 0,787 / 0,794 |
| Capa 39, elegida en dev | 0,991 / 0,964 | 0,860 / 0,702 | 0,819 / 0,764 |
| Capa 60, última | 0,989 / 0,967 | 0,895 / 0,800 | 0,777 / 0,758 |

- **En dev** el AUC sube de 0,824 en la primera capa a 0,939 en la 10 y 0,983 en la 30. A partir de ahí la curva se aplana. La capa 39 reduce los errores de Gemma directa de 23 a 10, sobre todo por la caída de falsos positivos (15 → 3). La última capa da el mejor F1.
- **En originales se invierte el efecto.** La capa 39 marca como Fake 35 de 44 noticias. Detecta 20 de las 22 falsas, pero también marca 15 verdaderas, frente a 4 de Gemma directa. En sintéticos mejora el AUC y baja el F1. Con el umbral 0 se le escapan 7 falsas frente a 4.

**Decisiones.** La ventaja de la capa 39 en F1 no se traslada a recientes. Los máximos de AUC aparecen antes en ambos conjuntos (capa 29 en originales, 0,979, y 27 en sintéticos, 0,899). Al salir de comparar 60 capas sobre esos mismos datos, quedan como hipótesis para validar en otro conjunto. Las sondas muestran que se puede predecir la etiqueta a partir del vector, aunque parte de la señal puede venir del tema o del estilo.

## 16-12-2026 · Sensibilidad del few-shot a la selección y al orden de los ejemplos (`notebooks/12_sensibilidad_fewshot.ipynb`, rama `feature/SensibilidadFewshot`)

**Contexto.** Tarea R2. El sistema congelado usa un único juego de 8 ejemplos (semilla 42, orden Fake, True, Fake, True…) y se eligió en dev con él. Faltaba saber si el resultado depende de esa elección, y si hay sesgo de recencia (que la etiqueta del último ejemplo arrastre la respuesta).

**Qué se hizo.**
- **9 variantes de `gemma4-31b`** (prompt `base`, k = 8) sobre las 290 noticias de dev:
  - `s42_FT`: la congelada, como control.
  - 4 órdenes de los mismos ejemplos: TF, FFFFTTTT, TTTTFFFF y al azar.
  - 4 semillas más (1-4), con otros 8 ejemplos cada una.
- `src/fewshot_sensibilidad.py` construye las variantes con el mismo código que la configuración congelada (mismo `prompt_id` para `s42_FT`).
- **`PrefixScorer` reutiliza la caché KV del prefijo común** (sistema + ejemplos, ~2.200 tokens de ~2.700) y solo pasa la noticia por el modelo. Se comprueba contra la pasada completa en las primeras noticias y se desactiva sola si no coincide o falta memoria.
- `src/analisis_fewshot.py`: métricas con IC, variación frente al IC, bootstrap pareado, estabilidad por noticia y ensemble.
- Kaggle 2×T4, 3 h 15 min. Resultados en `results/sensibilidad/`.

**Descubrimientos.**

| | AUC | F1 Fake | % Fake |
|---|---|---|---|
| `s42_FT` (congelada) | 0,988 | 0,942 | 47,9 % |
| 5 semillas (orden FT) | 0,986-0,989 | 0,942-0,956 | 46,6-47,9 % |
| 5 órdenes (semilla 42) | 0,986-0,988 | 0,939-0,952 | 46,2-47,9 % |
| IC 95 % de una ejecución | ±0,009 | ±0,029 | |
| Media de 5 semillas | 0,988 | 0,946 | 47,6 % |

- **Reproducción:** `s42_FT` da 0 predicciones distintas frente a la congelada (Spearman 0,9999). La caché del prefijo coincide con la pasada completa (Δ `logit_diff` ≤ 0,14 sobre valores de ±24) y va unas 4 veces más rápida (3,1 frente a 12,8 s por noticia). En `s1_FT` no cupo en la T4 y se puntuó entera.
- **La semilla 42 no fue afortunada:** las otras semillas no comparten ningún ejemplo con ella y quedan dentro del ruido (bootstrap pareado, todos los p > 0,14). La 42 comparte el F1 más bajo de las cinco.
- **No hay sesgo de recencia:** con el último ejemplo Fake, el % Fake es incluso algo menor (46,6 % frente a 47,6 %, unas 3 noticias).
- **Por noticia:** el 96,6 % recibe la misma predicción en las 9 variantes. Solo 10 noticias (3,4 %, 8 de ellas True) dependen del prompt, casi todas deportivas o de espectáculos con `*NUMBER*`. Otras 9 (7 Fake) fallan siempre.
- **El ensemble de prompts no compensa:** misma AUC y +1 noticia acertada a cambio de 5 veces más inferencia.

**Decisiones.**
- La configuración congelada es **robusta a la elección y al orden de los ejemplos**. La variación entre prompts (AUC ±0,003) es menor que la incertidumbre de dev y que el efecto de k (k = 0 → 8: 0,981 → 0,988).
- La caída de dev a test **no se debe a una semilla afortunada**. Quedan el cambio de dominio y el optimismo de haber elegido modelo y prompt en dev, que este experimento no separa.
- No cambia nada de la configuración.
- La caché del prefijo queda disponible para cualquier experimento con few-shot fijo.
- **Limitaciones:** solo dev, un modelo, 5 semillas y 5 órdenes; no se ha buscado el peor caso.

## 16-12-2026 · Sensibilidad de Gemma 4 a la entrada (`notebooks/08_sensibilidad_entrada.ipynb`, rama `feature/SensibilidadEntrada`)

**Qué se hizo.** Con el sistema congelado (`gemma4-31b`, prompt `base`, k = 8, umbral 0) y sin ajustar nada, se volvió a puntuar cambiando lo que recibe (`src/sensibilidad_entrada.py`, Kaggle 2×T4, unas 6 h 20 min). Cinco pruebas: (A) las ~25 palabras de partida del generador sin reescribir; (B) *contextual calibration* (Zhao et al., 2021), que era lo pendiente de la tarea H2; (C) un aviso en el prompt de que puede haber noticias posteriores al entrenamiento; (D) dev recortado a 25, 50 y 100 palabras; (E) dev sin titular y solo con el titular. El montaje reproduce las puntuaciones congeladas (10/10 decisiones, diferencia mediana 0,00).

**Descubrimientos.**

| Prueba | Comparación | ΔAUC [IC 95 %] | F1 Fake | % Fake |
|---|---|---|---|---|
| A. Recortar | `dev_corto` → `material` (n = 140) | +0,002 [−0,015; 0,018] | 0,897 → 0,910 | 54 → 54 |
| A. Reescribir | `material` → `dev_reescrito` (n = 128) | **−0,060 [−0,103; −0,025]** | 0,924 → 0,800 | 53 → 67 |
| D. 25 palabras | dev completo → recortado | −0,014 [−0,030; −0,001] | 0,942 → 0,908 | 48 → 53 |
| D. 50 palabras | dev completo → recortado | −0,011 [−0,024; 0,000] | 0,942 → 0,913 | 48 → 51 |
| D. 100 palabras | dev completo → recortado | −0,003 [−0,011; 0,004] | 0,942 → 0,919 | 48 → 50 |
| E. Sin titular | dev completo → solo cuerpo | −0,012 [−0,025; −0,001] | 0,942 → 0,934 | 48 → 46 |
| E. Solo titular | dev completo → solo titular | −0,050 [−0,078; −0,024] | 0,942 → 0,772 | 48 → 72 |

- **La caída del 2×2 es de reescribir, no de recortar.** Con las mismas palabras de partida que ve Qwen, Gemma separa igual de bien que en `dev_corto`; la pérdida aparece con el texto reescrito.
- **Hace falta muy poco texto.** Con 25 palabras se conserva casi todo el AUC y con 100 ya no se distingue del texto completo. La señal está sobre todo en el cuerpo: quitar el titular cuesta 0,012 y quitar el cuerpo, 0,050 y el umbral (72 % de Fake).
- **La *contextual calibration* no sirve aquí.** El sesgo estimado es +20,6 hacia Fake y restarlo baja el F1 en los seis conjuntos (test, descriptivo: 0,857 → 0,759; sintéticos: 0,752 → 0,602). El ECE empeora en cinco de seis. Probablemente una entrada vacía no es neutra en detección de noticias falsas.
- **El aviso de fecha es un empujón general hacia True.** Baja el margen en las cuatro casillas y en las dos clases, sin cambiar el AUC en ninguna. Con estilo original mueve más las recientes (True: −2,42 frente a −0,37), pero con estilo neutralizado no (−0,65 frente a −1,07): no hay evidencia consistente de que el modelo se frene con lo que no conoce.

**Decisiones.**
- No se adopta ni la *contextual calibration* ni el aviso de fecha: la configuración congelada no cambia.
- La tarea H2 queda cerrada, con la *contextual calibration* como resultado negativo.
- **Limitaciones:** un solo modelo, prompt y conjunto de ejemplos; dev es donde se eligió la configuración; el sesgo contextual se estima con 3 entradas; `originales` tiene 44 noticias; «solo titular» mezcla falta de información con un formato distinto al de los ejemplos few-shot.

## 16-12-2026 · Fine-tuning de un encoder en español: BETO y XLM-R (`notebooks/13_finetuning_encoder.ipynb`, rama `feature/FinetuningEncoder`)

**Contexto.** Tarea B1 (asignada a Brais; la hizo Rodrigo). El proyecto no tenía ningún modelo afinado, que es la técnica de referencia en clasificación de texto (el *baseline* oficial de FakeDeS es un BERT, F1 0,7321). La pregunta: un encoder afinado con las 676 noticias de train, ¿se comporta como el char-SVM (aprende estilo y se hunde con el texto reescrito) o como el LLM (aguanta)?

**Qué se hizo.**
- **Modelos:** BETO (`dccuchile/bert-base-spanish-wwm-cased`) y XLM-RoBERTa base como comparación. MarIA ya no tiene pesos publicados en Hugging Face.
- **Selección sin tocar dev ni test:** `GroupKFold` de 5 pliegues sobre train (grupos del EDA), lr {2e-5, 4e-5} × 1-5 épocas, por AUC medio de validación.
- **Modelos finales:** 3 semillas con la configuración elegida; se compara la media de sus `logit_diff`. Entrenados con train puntúan dev, dev_corto, sintéticos, originales y dev_reescrito; entrenados con train + dev puntúan test (descriptivo, uso registrado).
- Misma entrada que el SVM (`preprocessing.prepare`), truncada a 512 tokens (el 35 % de train la supera). AdamW, *warmup* del 10 %, lotes de 16, fp16, umbral 0.
- `src/finetune_encoder.py` (nuevo, reanudable) y `tests/test_finetune_encoder.py`. A `two_by_two` de `src/evaluate_recent.py` se le añadió `systems_to_use` (por defecto, igual que antes).
- Kaggle 2×T4, 54 min. Resultados en `results/finetuning/`; las tablas se regeneraron en local con las mismas puntuaciones y coinciden exactamente.

**Descubrimientos.**

| AUC | char-SVM | BETO | XLM-R | Gemma |
|---|---|---|---|---|
| Validación cruzada en train | | 0,959 ± 0,025 | 0,906 ± 0,021 | |
| dev | 0,886 | 0,938 | 0,889 | 0,988 |
| dev_corto | 0,716 | 0,859 | 0,737 | 0,976 |
| dev_reescrito | 0,533 | 0,613 | 0,559 | 0,921 |
| originales | 0,616 | 0,829 | 0,776 | 0,897 |
| sintéticos | 0,604 | 0,709 | 0,645 | 0,794 |
| Caída al reescribir (pareada) | 0,229 | **0,248** | 0,180 | 0,055 |
| Test: F1 Fake / AUC | 0,649 / 0,816 | 0,758 / 0,832 | 0,674 / 0,808 | 0,857 / 0,951 |

- **Configuración:** BETO, lr 4e-5 y 4 épocas (curva plana desde la época 2). XLM-R, lr 2e-5 y 5 épocas: elige el máximo de la rejilla y sigue subiendo, así que probablemente le faltaban épocas. Entre semillas, BETO varía 0,930-0,939 en dev.
- **BETO mejora al SVM**, sobre todo en texto corto (dev_corto +0,14, originales +0,21), pero queda lejos de Gemma. XLM-R empata con el SVM.
- **Aprende estilo, como el SVM:** al reescribir dev pierde 0,248 [0,145; 0,359] de AUC, frente a 0,229 del SVM y 0,055 de Gemma, y en dev_reescrito queda casi al azar (0,613 [0,512; 0,707]). El efecto de antigüedad es nulo (−0,032), al contrario que en Gemma (+0,103).
- **Con umbral 0 no sirve en texto corto:** marca Fake el 73 % de dev_corto y el 98 % de originales (lo real es el 48 % y el 50 %), como el SVM.
- **No complementa a Gemma:** falla en otras noticias (phi 0,18 en dev), pero la media de puntuaciones tipificadas no mejora (AUC dev −0,003 [−0,010; 0,004]; F1 dev_corto −0,049, significativo).
- **Test (descriptivo):** BETO supera al *baseline* BERT de FakeDeS (F1 0,758 frente a 0,7321) y al SVM en F1, no en AUC (IC solapados). La sonda lineal sobre la capa 39 de Gemma (`notebooks/18_sondas_lineales.ipynb`, de Brais) supera a los dos encoders en todos los conjuntos.

**Decisiones.**
- El fine-tuning es la mejora natural del SVM, pero hereda su problema: aprende la forma de escribir de las noticias falsas de train, no su contenido. Refuerza la conclusión del 2×2: lo que separa al LLM es que depende mucho menos del estilo.
- No cambia la configuración congelada ni se añade al sistema.
- **Limitaciones:** rejilla pequeña (2 tasas, hasta 5 épocas), truncado a 512 tokens, una sola partición de validación cruzada y modelos *base*.

## 17-12-2026 · RAG con desmentidos de verificadores (`notebooks/14_rag_verificadores.ipynb`, rama `feature/RagVerificadores`)

**Contexto.** Tarea opcional O1 (Rodrigo). El RAG B (notebook 05) se descartó porque Wikipedia no cubre estas noticias, y quedó escrito que haría falta otra fuente: verificadores. Ya teníamos los 262 desmentidos de Newtral, EFE Verifica y Maldita descargados para los conjuntos recientes. La pregunta: en las noticias posteriores al corte de Gemma, donde más falla, ¿le ayuda ver los desmentidos más parecidos? ¿Y le perjudican los irrelevantes?

**Qué se hizo.**
- Sistema congelado (`gemma4-31b`, 8 ejemplos fijos, umbral 0) con el prompt y el formato de evidencias del RAG B. Base: los 262 desmentidos (titular + texto, sin restos de CSS), indexados con BGE-M3; se pasan los 3 más parecidos.
- **Cuatro sistemas:** `congelado` (puntuaciones ya guardadas); `sin_evidencia` (mismo prompt de evidencias con «ninguna», para separar el efecto del prompt); `verificadores` (los 3 desmentidos más parecidos **excluyendo siempre el de origen** de cada Fake, que si no es fuga directa); y `estricta` (excluye además los casi duplicados del de origen, coseno ≥ 0,80 entre desmentidos).
- **Conjuntos:** originales (44) y sintéticos (108), que la base cubre, y dev (290) como control de evidencias irrelevantes (noticias de 2018-2021 frente a desmentidos de 2026). Test no se usa.
- Se mide el **AUC de «solo recuperación»** (el coseno del primer desmentido como puntuación), porque la base solo tiene desmentidos y la similitud puede delatar la clase por sí sola.
- `src/rag_verificadores.py` (nuevo, reanudable, con la caché del prefijo del notebook 12) y `tests/test_rag_verificadores.py` (6 tests). Kaggle 2×T4, 1 h 42 min. La caché se desactivó sola en una de las 8 ejecuciones (Δ 0,289 > 0,25), que se puntuó con la pasada completa. Resultados en `results/rag_verificadores/`.

**Descubrimientos.**

| AUC | congelado | sin_evidencia | verificadores | Solo recuperación |
|---|---|---|---|---|
| dev | 0,988 | 0,986 | 0,987 | 0,566 |
| originales | 0,897 | 0,903 | **0,946** | 0,791 |
| sintéticos | 0,794 | 0,809 | **0,840** | 0,795 |

- **Frente al congelado, el AUC sube en los recientes:** originales +0,050 [0,004; 0,110] y sintéticos +0,046 [0,000; 0,090].
- **Pero la parte atribuible a las evidencias no es significativa:** con el mismo prompt (`verificadores − sin_evidencia`), +0,043 [−0,009; 0,107] y +0,031 [−0,010; 0,075], p = 0,14 en ambos. El cambio de prompt ya aporta +0,006 y +0,015.
- **La recuperación sola delata la clase** (AUC 0,79 en los dos recientes): aunque se quite el de origen, las Fake se parecen más a algún desmentido que las True. Muchas veces el primero es otro desmentido del mismo bulo (otro verificador o un recopilatorio del tipo «los bulos sobre el voto por correo este 29N»), sobre todo en sintéticos.
- **`estricta` no cambia nada:** cambia la lista en 3 de 152 noticias y las métricas son idénticas. El umbral de 0,80 junta versiones del mismo bulo, pero no los recopilatorios.
- **A qué clase mueve:** en originales las Fake suben y las True bajan (lo deseable). En sintéticos suben las dos y 6 True pasan a Fake (ninguna al revés). Los errores nuevos son True con un desmentido del mismo tema pero de otro hecho: el modelo toma «hay un desmentido sobre este tema» como señal de falsedad. El efecto crece con el coseno.
- Con umbral 0: el F1 de originales sube de 0,837 a 0,905; en sintéticos no cambia (0,752 → 0,754) y el porcentaje de predicciones Fake pasa del 58 % al 63 %.
- **dev:** sin efecto (AUC −0,001 [−0,004; 0,002], el mismo F1). Las evidencias irrelevantes no perjudican.

**Decisiones.**
- Primer RAG de evidencias con alguna mejora, pero no se puede atribuir con seguridad a leer la evidencia: parte viene del prompt y parte de la señal de tema que da una base hecha solo de desmentidos. Para un uso real haría falta también una base de noticias verificadas como ciertas, filtro por fecha y tratar los recopilatorios.
- No cambia el sistema congelado: test (2018-2021) no está cubierto por esta base.
- **Limitaciones:** conjuntos pequeños (44 y 108), una sola base de 262 desmentidos y ningún filtro de fecha.

## 17-12-2026 · Estado final

Todo el plan del 11-12 está hecho, salvo la mini app, y se añadieron varios experimentos que no estaban previstos.

| Quién | Qué hizo en la fase de exploración |
|---|---|
| Hugo | Calibración de probabilidades; diseño 2×2 de estilo frente a antigüedad, con el análisis de errores del texto reescrito y su revisión; complementariedad de modelos; sensibilidad a la entrada (incluida la *contextual calibration*) |
| Rodrigo | Memorización y conocimiento del hecho con Gemma; sensibilidad del few-shot; fine-tuning de BETO y XLM-R (estaba asignado a Brais); RAG con verificadores |
| Brais | Sondas lineales sobre BGE-M3 y las capas de Gemma; clasificación selectiva; ensemble de Gemma y Qwen |

**Sin hacer.**
- La mini app o API de demostración (opcional).
- Que una segunda persona revise las 24 noticias difíciles de dev y repita sin ver los resultados la revisión de los 128 textos reescritos. Las dos conclusiones sobre ruido de etiqueta dependen de un solo anotador.
