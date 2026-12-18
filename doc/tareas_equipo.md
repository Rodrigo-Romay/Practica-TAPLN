# Tareas desde el 11-12-2026

Reparto interno de la fase de exploración. El resultado de cada tarea está en `doc/diario_trabajo.md`.

**Punto de partida.** El sistema principal ya está congelado en `results/final/config_final.json`: `gemma4-31b`, prompt `base`, 8 ejemplos fijos y umbral 0. En dev saca F1 Fake 0,942 y AUC 0,988. En los conjuntos recientes el AUC baja a 0,79 en sintéticos y a 0,90 en originales.

**Lo que queda no es mejorar la nota, sino explorar.** La pregunta que guía todo es esta:

> ¿El LLM detecta bulos o se apoya en el estilo, en lo que ya sabe o en lo que ha memorizado?

## Reglas comunes (no negociables)

- **Test no se usa para decidir nada.** Primero se cierra la evaluación final (tarea 0). Después, cualquier número en test es *descriptivo* y se dice así en el diario.
- **Cada experimento vive en su notebook y en su rama:** `feature/<Nombre>`, notebook `notebooks/NN_<nombre>.ipynb` y resultados en `results/<carpeta>/`.
- **Al terminar cada experimento, una entrada en `doc/diario_trabajo.md`** con el mismo formato que las demás: qué se hizo, descubrimientos, decisiones y qué queda. Un resultado negativo también se escribe.
- **Métricas siempre:** F1 Fake, AUC con su IC por *bootstrap* (`evaluation.bootstrap_ci`) y % de predicciones Fake. Para comparar con los conjuntos recientes, la referencia es `dev_corto`.
- **Kaggle:** GPU T4 ×2, Internet activado y secreto `HF_TOKEN`. El dataset privado con `data/recent/` es `hugotv/recent-news`; pedídselo a Hugo si no lo veis.

## Reparto

Reparto final; todas las tareas están hechas salvo la mini app.

| Quién | Bloque | GPU | Notebooks |
|---|---|---|---|
| **Hugo** | Evaluación final, estilo frente a antigüedad (2×2), calibración, sensibilidad a la entrada | Poca | 07, 08 |
| **Rodrigo** | Memorización con Gemma, sensibilidad del few-shot, fine-tuning de un encoder (estaba asignado a Brais) | Sí | 10, 12, 13 |
| **Brais** | Sondas sobre representaciones, clasificación selectiva, ensemble de LLMs | Sí | 11, 17, 18 |
| **Quien acabe antes** | RAG con verificadores (hecho por Rodrigo); mini app o API (no se hizo) | Opcional | 14 |
| **Todos** | Diario, memoria y presentación | – | – |

---

## Tarea 0 · Evaluación final en test (Hugo, lo primero)

Cierra el núcleo del proyecto. Sin esto, cualquier cosa que se haga después «toca» test.

```bash
python src/run_final.py baseline
python src/run_final.py predicciones
python src/run_final.py evaluar --final --quien "Hugo Toja"
```

- **Entregable:** métricas de test, con la comparación COVID / no COVID, y una entrada en el diario.
- **Después de esto, `config_final.json` no se toca.**

---

## Hugo

### H1 · Estilo frente a antigüedad: diseño 2×2 (`src/rewrite_dev.py` y `src/evaluate_recent.py`) · hecho

**Pregunta.** En sintéticos el AUC cae 0,18 frente a `dev_corto` y en originales solo 0,08. Pero los sintéticos tienen dos diferencias a la vez: son *recientes* y además tienen el *estilo neutralizado* por Qwen. ¿Cuál de las dos explica la caída?

**Diseño.**

|  | Estilo original | Estilo neutralizado (Qwen3-8B) |
|---|---|---|
| **Antiguo (dev)** | `dev_corto` (ya existía) | `dev_reescrito` (nuevo) |
| **Reciente** | `originales` | `sinteticos` |

**Pasos.**
1. Tomar unas 100 noticias de dev, equilibradas (50 Fake y 50 True), y usar el mismo material de entrada que en `extract_claims.py`: titular más el principio del texto, unas 25 palabras.
2. Generarlas con el **mismo prompt, el mismo modelo y los mismos parámetros** que `extract_claims.py generar`. Sirve reutilizar `generation_jobs` y `generate`.
3. Revisar a mano que las Fake siguen afirmando el bulo, como se hizo con los sintéticos.
4. Puntuar con `evaluate_recent.py puntuar`, añadiendo `dev_reescrito` como conjunto, y sacar las caídas con su IC.

**Lectura.**
- Si `dev_reescrito` cae tanto como sintéticos, el LLM se apoyaba en el **estilo**.
- Si casi no cae, la caída de sintéticos viene de la **antigüedad**, es decir, del conocimiento.

**Variante opcional (adversarial).** Reescribir las Fake en tono de agencia y las True en tono sensacionalista. Si el LLM se invierte, el resultado es muy fuerte.

### H2 · Calibración en serio (`07_calibracion_probabilidades`, solo CPU) · hecho; la *contextual calibration*, en `08_sensibilidad_entrada`

**Pregunta.** `p_fake` está saturada: el 98,6 % de dev queda por debajo de 0,01 o por encima de 0,99. ¿Se puede convertir en una probabilidad útil? ¿Aguanta en los conjuntos recientes?

**Pasos.**
1. Hacer diagramas de fiabilidad y calcular el ECE sobre las puntuaciones que ya están guardadas: dev, recientes y test una vez hecha la tarea 0.
2. Probar *temperature scaling* y Platt sobre `logit_diff`, ajustados en dev con validación cruzada.
3. Opcional, con GPU: *contextual calibration* (Zhao et al., 2021). Se puntúa una entrada vacía («N/A») con el mismo prompt y se resta ese sesgo.

**Entregable:** tabla de ECE antes y después, con un diagrama por conjunto.

---

## Rodrigo

### R1 · Memorización con el modelo de verdad (`10_memorizacion_gemma`) · hecho

**Lo que ya hay.** El 23-11 se corrió `src/memorization.py` en Kaggle con **Qwen3-8B**, comparando 100 noticias de test con 100 noticias recientes de control. Los AUC corpus-control salieron en torno a 0,5 (Min-K 0,556; tok_match 0,518), es decir, no hay señal de memorización literal. **Pero el clasificador es Gemma 4**, así que con eso no basta.

**Pasos.**
1. Correr `memorization.py` con un modelo de la familia Gemma (`gemma-3-12b-it` o `gemma-4-31b` en 4 bits), con `--n 200` sobre **dev** y sobre test y con `--control data/recent/recent.csv`.
2. **La clave:** cruzar, noticia a noticia de dev, la puntuación de memorización (Min-K%) con el acierto del clasificador (`|logit_diff|` en la dirección correcta, desde `results/llm/ajuste_dev_gemma4-31b__base_k8.csv`). Calcular la correlación de Spearman y el AUC del clasificador por cuartiles de memorización.
3. Separar **memorización literal** de **conocimiento del hecho**. Para lo segundo, una prueba simple: preguntar al modelo «¿Ocurrió X?» con solo la afirmación central, sin el texto.

**Lectura.** Si el clasificador acierta más justo en las noticias que «reconoce», los buenos resultados en dev están inflados por contaminación.

### R2 · Sensibilidad del few-shot (`12_sensibilidad_fewshot`) · hecho

**Pregunta.** Los 8 ejemplos se eligieron con la semilla 42. ¿Cuánto cambia el resultado si son otros, o si se presentan en otro orden?

**Pasos.**
1. Probar 5 semillas de selección y, para una de ellas, 3 órdenes distintos, con `gemma4-31b` y k = 8 sobre dev. Si va justo de GPU, usar k = 4, que es un 40 % más rápido.
2. Medir la variación del AUC, del F1 y del % de predicciones Fake.
3. Opcional: comparar una muestra de unas 60 noticias con *chain-of-thought* («razona y luego responde») frente a la respuesta directa, y la confianza verbalizada frente al logit.

**Entregable:** gráfico de cajas por semilla y una frase con la conclusión: «el resultado depende o no depende de qué ejemplos se elijan».

---

## Brais

### B1 · Fine-tuning de un encoder en español (`13_finetuning_encoder`) · hecho por Rodrigo (BETO y XLM-R; MarIA ya no tiene pesos publicados)

**Por qué.** Todo el proyecto es TF-IDF más prompting; no hay **ningún modelo afinado**, y es la técnica central de la asignatura que falta. Además, el baseline oficial de los organizadores es un BERT (0,7321).

**Pasos.**
1. Elegir modelo: BETO (`dccuchile/bert-base-spanish-wwm-cased`) o MarIA (`PlanTL-GOB-ES/roberta-base-bne`). Si hay tiempo, mDeBERTa-v3 como multilingüe.
2. Entrada: `model_input` limpio, igual que el resto (sin `Source`, `Link` ni `Topic`). Truncar a 512 tokens. Opcional: trocear con la ventana del EDA (unas 300 palabras con 50 de solape) y promediar los trozos.
3. Entrenar en train, elegir épocas y LR en dev y validar con `GroupKFold`. Cuenta con unos 20 minutos en una T4.
4. Evaluar en dev, `dev_corto`, sintéticos y originales. En test, solo de forma descriptiva y después de la tarea 0.

**Pregunta interesante.** ¿Cae igual que el SVM en los conjuntos recientes (aprende estilo) o aguanta como el LLM? Mirar también el `svm_interno`.

**Opcional.** QLoRA sobre Qwen3-8B con el mismo split, como punto medio entre encoder y LLM.

### B2 · Sondas lineales sobre representaciones (`18_sondas_lineales`) · hecho

**Pregunta.** ¿Dónde está la información de «Fake» dentro del modelo, y basta con un clasificador lineal encima?

**Pasos.**
1. **Rápido (CPU):** regresión logística sobre los embeddings bge-m3 que ya están calculados en `results/rag/emb.npy`. Hay que comprobar con qué ids se corresponden.
2. **Completo (GPU):** extraer el estado oculto del último token, capa a capa, de `gemma4-31b` (o de un Gemma más pequeño si no cabe) para train y dev, en una sola pasada. Entrenar una regresión logística por capa.
3. Hacer la curva de AUC por capa y compararla con el prompting (0,988) y con el char-SVM (0,886).
4. Aplicar la mejor sonda a sintéticos y originales: ¿generaliza mejor o peor que el prompting?

---

## Opcionales (quien acabe antes)

### O1 · RAG con verificadores (`14_rag_verificadores`) · hecho por Rodrigo
El notebook 05 descartó Wikipedia y dejó escrito que «haría falta otra fuente (verificadores)». Ya tenemos 262 desmentidos en `data/recent/recent.csv`.

- Indexarlos con bge-m3 y reutilizar la interfaz `EvidenceSource` de `src/rag/evidence.py`.
- Para cada noticia de originales o sintéticos, recuperar los 3 desmentidos más parecidos **excluyendo el desmentido del que salió esa noticia**, porque si no hay fuga.
- Comparar el LLM con y sin evidencias. Es *claim retrieval* (recuperar afirmaciones ya verificadas), una tarea conocida en la literatura.

### O2 · Mini app o API · no se hizo
Una demo con FastAPI más una página simple, o Gradio: se pega una noticia y devuelve la etiqueta, la puntuación y las frases que más pesan, usando `src/explain.py`. Lo hace visible para la presentación, pero solo vale si sobra tiempo. No dio tiempo: `src/explain.py` quedó escrito y probado, pero sin usar.

---

## Orden sugerido

1. **Hugo:** tarea 0, que es lo primero porque desbloquea al resto para mirar test.
2. **Todos en paralelo:** H1, R1 y B1, que son los tres experimentos principales.
3. **Después:** H2, R2 y B2.
4. **Si sobra tiempo:** O1 u O2.
5. **Al final:** reunir todo en la memoria. Cada uno escribe su parte del diario conforme termina, no al final.
