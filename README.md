# Detección de noticias falsas en español con LLM y RAG (FakeDeS)

Práctica de **Técnicas Avanzadas de Procesamiento del Lenguaje Natural**. Equipo: Hugo Toja, Rodrigo Romay y Brais Fojo.

Clasificamos noticias en español como **Fake** o **True** con el corpus FakeDeS (IberLEF 2021). Comparamos *baselines* clásicos (TF-IDF + SVM), LLM abiertos con *prompting* y *few-shot*, tres variantes de RAG y un encoder afinado. Después estudiamos **por qué funciona el mejor sistema**: si depende de la memorización, del conocimiento de los hechos o del estilo del corpus.

La métrica oficial es el **F1 de la clase Fake**. El mejor sistema de la competición sacó 0,7666.

## Resultado principal

El sistema final es **Gemma 4 31B** (`google/gemma-4-31B-it`, 4 bits) con 8 ejemplos fijos en el prompt y umbral 0 sobre `logit_diff` = log P(«Falsa») − log P(«Verdadera»). Se eligió solo con dev y se congeló en [`results/final/config_final.json`](results/final/config_final.json) antes de mirar test.

| Sistema | dev: F1 Fake / AUC | **test: F1 Fake [IC 95 %]** | test: AUC |
|---|---|---|---|
| **Gemma 4 31B, k = 8 (sistema final)** | 0,942 / 0,988 | **0,857** [0,824; 0,888] | 0,951 |
| BETO afinado (media de 3 semillas) | 0,853 / 0,938 | 0,758 [0,717; 0,798] | 0,832 |
| TF-IDF de caracteres + SVM | 0,806 / 0,886 | 0,649 [0,597; 0,698] | 0,816 |
| *Baseline* oficial BERT (organizadores) | – | 0,7321 | – |
| Mejor sistema de FakeDeS 2021 | – | 0,7666 | – |

Test se evaluó **una sola vez** con la configuración congelada. La evaluación final quedó registrada en [`results/test_evaluations.log`](results/test_evaluations.log). Las evaluaciones descriptivas posteriores (como la del encoder) se indican como tales en el diario. La comparación con la competición es orientativa: un LLM de 2025-2026 puede haber visto noticias del corpus, que llega hasta 2021. Eso es justo lo que estudian los experimentos de la segunda parte.

## Qué hemos aprendido

- **El LLM con *few-shot* es claramente el mejor.** Supera al SVM en +0,21 de F1 en test. Recuperar ejemplos parecidos de train (RAG) no lo mejora, Wikipedia no tiene evidencias útiles para estas noticias y los *ensembles* con otros modelos tampoco ganan de forma significativa. Con desmentidos de verificadores como evidencia, el AUC sube en las noticias recientes (+0,05), pero la parte atribuible a las evidencias no es significativa y en parte se debe a que la base solo contiene desmentidos. Los errores que quedan son noticias difíciles para todos los modelos, algunas con etiqueta discutible.
- **No hay memorización literal del corpus** (Min-K% Prob y continuación, AUC ≈ 0,5 frente a noticias posteriores). Sí hay algo de conocimiento de los hechos, pero el clasificador mantiene AUC 0,98 en las noticias que menos conoce.
- **Con noticias posteriores al corte del modelo el rendimiento baja, pero sigue alto.** El AUC pasa de 0,976 en dev recortado a 0,897 en bulos reales recientes y a 0,794 en noticias sintéticas recientes.
- **El LLM depende poco del estilo; el SVM y el encoder, mucho.** Al reescribir las noticias de dev con otro modelo (mismo contenido, otra redacción), el AUC del LLM baja 0,055, el del SVM 0,229 y el de BETO 0,248. Un modelo afinado con 676 noticias aprende sobre todo cómo están escritas las falsas del corpus.
- **El sistema es robusto a sus propias elecciones.** Cambiar la semilla o el orden de los ejemplos mueve el AUC ±0,003, menos que la incertidumbre de dev. Con 25 palabras de la noticia conserva casi todo el AUC.
- **`p_fake` no es una probabilidad.** Está saturada, y *temperature scaling* mejora el ECE sin llegar a calibrarla fuera de dev. El margen sí sirve para decidir qué noticias revisar a mano: en test, revisando el 18,7 % se captaría el 54 % de los fallos.

El detalle de cada experimento, con sus cifras, decisiones y limitaciones, está en el **[diario de trabajo](doc/diario_trabajo.md)**.

## Notebooks

Se leen en orden y se guardan con sus salidas. Los que necesitan GPU se ejecutaron en Kaggle (2× T4); en local, sin GPU, la mayoría se salta la puntuación y reanaliza los resultados guardados en `results/` (el 18 solo funciona en Kaggle).

| Notebook | Qué hace | GPU |
|---|---|---|
| [01_eda](notebooks/01_eda.ipynb) | Análisis exploratorio: fugas por fuente, cambio de dominio (COVID), longitud, estilo | No |
| [02_baselines](notebooks/02_baselines.ipynb) | TF-IDF de palabras y caracteres con LR, SVM y NB; `GroupKFold` y *leave-topic-out* | No |
| [03_llm](notebooks/03_llm.ipynb) | LLM *zero-shot* y *few-shot* (Gemma, Qwen, Llama); elección de la configuración | Sí |
| [04-rag_ejemplos](notebooks/04-rag_ejemplos.ipynb) | RAG A: ejemplos del prompt recuperados de train con BGE-M3 | Sí |
| [05-rag_evidencias](notebooks/05-rag_evidencias.ipynb) | RAG B: evidencias externas de Wikipedia (descartado) | Sí |
| [06_calibracion](notebooks/06_calibracion.ipynb) | Umbral, *leave-topic-out* y *ensemble* con el SVM; congela la configuración | No |
| [07_calibracion_probabilidades](notebooks/07_calibracion_probabilidades.ipynb) | ECE, *temperature scaling* y Platt | No |
| [08_sensibilidad_entrada](notebooks/08_sensibilidad_entrada.ipynb) | Recortar, quitar el titular, *contextual calibration* y aviso de fecha | Sí |
| [10_memorizacion_gemma](notebooks/10_memorizacion_gemma.ipynb) | Memorización literal y conocimiento de los hechos, cruzados con el clasificador | Sí |
| [11_clasificacion_selectiva](notebooks/11_clasificacion_selectiva.ipynb) | Riesgo-cobertura: qué noticias mandar a revisión | No |
| [12_sensibilidad_fewshot](notebooks/12_sensibilidad_fewshot.ipynb) | Sensibilidad a la selección y al orden de los ejemplos | Sí |
| [13_finetuning_encoder](notebooks/13_finetuning_encoder.ipynb) | Fine-tuning de BETO y XLM-R; ¿aprende estilo como el SVM? | Sí |
| [14_rag_verificadores](notebooks/14_rag_verificadores.ipynb) | RAG con desmentidos de verificadores (*claim retrieval*) en las noticias recientes | Sí |
| [17_ensemble_llms](notebooks/17_ensemble_llms.ipynb) | *Ensemble* aprendido de Gemma y Qwen | No |
| [18_sondas_lineales](notebooks/18_sondas_lineales.ipynb) | Sondas lineales sobre BGE-M3 y las 60 capas de Gemma | Sí |

La numeración tiene huecos (09, 15 y 16): esos números no se llegaron a usar. Varios análisis sin notebook propio (conjuntos recientes, diseño 2×2 de estilo frente a antigüedad, complementariedad de modelos) se ejecutan con los scripts de `src/` y están documentados en el diario.

## Estructura

```
data/raw/          corpus FakeDeS original (.xlsx); data/processed y data/recent no se versionan
doc/               diario de trabajo y reparto de tareas
notebooks/         experimentos, ejecutados y con salidas
results/           métricas, puntuaciones y figuras de cada experimento (final/ = evaluación en test)
src/               código: preprocesado, baselines, LLM, RAG, evaluación y un módulo por experimento
tests/             pruebas con pytest (no descargan modelos)
```

Módulos principales de `src/`:

| Módulo | Para qué |
|---|---|
| `process_data.py`, `preprocessing.py` | De los `.xlsx` a CSV y limpieza común (titular sin duplicar, sin URL, medios ni *datelines*, cifras → `NUM`) |
| `baselines.py`, `data_utils.py` | TF-IDF + clasificadores lineales y particiones por grupos |
| `llm.py`, `llm_fewshot.py` | Puntuación con LLM por `logit_diff` y construcción de prompts *few-shot* |
| `rag/` | Índice BGE-M3 (`index.py`) y fuentes de evidencias (`evidence.py`) |
| `evaluation.py`, `evaluate.py` | Métricas con IC por *bootstrap*, comparación pareada y registro de uso de test |
| `run_final.py` | Ejecución final en test con la configuración congelada |
| `evaluate_recent.py`, `scrape_recent.py`, `extract_claims.py`, `rewrite_dev.py` | Conjuntos de noticias recientes y diseño 2×2 |

## Cómo reproducirlo

Python 3.12. En local basta con la CPU para todo lo que no puntúa con modelos. Los tests necesitan además `torch`, y los del fine-tuning y la caché del prompt, `transformers` (si no está, se saltan).

```bash
pip install -r requirements.txt
pip install torch transformers

# Corpus procesado (data/processed/{train,dev,test}.csv)
python src/process_data.py --train data/raw/train.xlsx --dev data/raw/development.xlsx --test data/raw/test.xlsx

# Pruebas
python -m pytest -q
```

**Notebooks con GPU (Kaggle).** Se importa el `.ipynb` en un notebook de Kaggle con *GPU T4 ×2* e Internet activado. Las primeras celdas preparan el entorno (clonan el repositorio o lo leen de un dataset) y procesan los datos; cada notebook explica al principio qué hay que añadir como *Input*. Los modelos de 27-31B solo caben en 2× T4 cuantizados a 4 bits. Las ejecuciones son reanudables: si se corta, se añade como *Input* la salida de la versión anterior.

**Evaluación final.** Ya está hecha y no debe repetirse. El orden fue este:

```bash
python src/run_final.py puntuar        # GPU: puntúa test sin leer etiquetas
python src/run_final.py baseline       # CPU: char-SVM entrenado con train + dev
python src/run_final.py predicciones
python src/run_final.py evaluar --final --quien "Nombre"   # una sola vez; queda en el registro
```

**Conjuntos recientes.** `data/recent/` (noticias de 2026 y bulos desmentidos por verificadores) no se publica porque son artículos de prensa. Sus puntuaciones y métricas sí están en `results/recent/`. Se reconstruyen con `scrape_recent.py`, `extract_claims.py` y `rewrite_dev.py`.

## Reglas que hemos seguido

- **Test no decide nada.** Toda elección (modelo, prompt, k, umbral, hiperparámetros) se hizo en dev o con validación cruzada en train. Cada uso posterior de test es descriptivo y queda registrado.
- **Sin atajos.** `Source`, `Link`, el dominio y `Topic` no se usan como entrada: en el EDA, la fuente sola acertaba el 98,5 % de dev.
- **Siempre con incertidumbre.** F1 Fake, AUC con IC del 95 % por *bootstrap* y % de predicciones Fake. Las comparaciones entre sistemas son pareadas.
- **Un experimento, una rama.** Cada experimento tiene su rama `feature/<Nombre>`, su notebook, su carpeta en `results/` y su entrada en el diario. Los resultados negativos también se documentan.
