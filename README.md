# 🧾 ContaIA — Asistente contable y tributario con Machine Learning + RAG

**Proyecto Integrador de Aula · Inteligencia Artificial 1**
Institución Universitaria de Colombia · Ingeniería de Sistemas · 2026
**Autora:** Maritza Lutder Velásquez · **Docente:** Amaury Giovanni Méndez Aguirre

🔗 **App en línea:** ``https://contaia-maritza.streamlit.app/"
🎥 **Video de sustentación:** `PEGAR_AQUI_URL_DEL_VIDEO`

---

## 1. Problema e impacto

En Colombia la mayoría de las empresas son micro y pequeñas, y muchos comerciantes llevan sus cuentas en
cuadernos o mensajes, con su propio lenguaje. Clasificar esas operaciones en el **Plan Único de Cuentas (PUC)** y
aplicar bien el **IVA**, la **retención en la fuente** y los **descuentos** requiere conocimiento contable que no
siempre tienen, lo que genera errores en la contabilidad y en las declaraciones.

**ContaIA** es un prototipo que:

| Módulo | Técnica de IA | Qué hace |
|---|---|---|
| 🏷️ Clasificar transacción | Aprendizaje **supervisado**: Regresión logística, **Red neuronal MLP** (TF-IDF) y **red con embeddings programada desde cero** en NumPy | Sugiere la cuenta PUC de una transacción escrita en lenguaje natural, con su probabilidad, y muestra paso a paso cómo la procesa |
| 💬 Asistente tributario | **RAG**: recuperador híbrido TF-IDF + similitud coseno → **Gemini** (nube) u **Ollama** (local), con temperatura, top-p, top-k y máximo de tokens ajustables | Responde preguntas tributarias citando el artículo de la norma |
| 🧮 Liquidar factura | Herramienta determinística | Calcula descuento, IVA, retención y neto, y propone el asiento |
| 🔍 Grupos | Aprendizaje **no supervisado**: K-Means + SVD | Descubre grupos de transacciones parecidas sin usar etiquetas |
| ⚖️ Ética | Métricas por subgrupo | Mide el sesgo del modelo según la forma de redactar |

## 2. Arquitectura

```mermaid
flowchart LR
    U[Usuario · Streamlit] --> N[Normalización de texto]
    N --> V[TF-IDF palabras + caracteres]
    V --> M[Red neuronal MLP / Regresión logística]
    M --> P[Cuenta PUC + probabilidad]
    V --> K[K-Means]
    U --> R[Recuperador híbrido]
    C[(Corpus tributario · 26 fragmentos)] --> R
    R --> G[Gemini]
    G --> A[Respuesta con citas]
```

## 3. Relación con los temas del curso

| Clase | Tema visto | Dónde se aplica en ContaIA |
|---|---|---|
| 23/11 | Perceptrón, funciones de activación (escalón, sigmoide, ReLU), modelos locales y tokens | Capas ReLU y softmax en las redes; opción de modelo local con **Ollama**; conteo de tokens en el asistente |
| 24/11 | Parámetros de la IA generativa (temperatura, top, límite de tokens y costo), apps web, pesos, sesgo, gradiente, regularización y dropout | Controles de **temperatura, top-p, top-k y máx. tokens**; costo estimado; red desde cero entrenada con **retropropagación, Adam, regularización L2 y dropout del 30 %** |
| 25/11 | Tensores y redes convolucionales | Pesos y lotes manejados como matrices/tensores; **CNN + OCR para leer facturas escaneadas** queda como trabajo futuro |
| 26/11 | Procesamiento de texto: tokenización, normalización con regex, vectores dispersos y densos, TF-IDF, embeddings, ML clásico vs. deep learning, RAG | Normalización con expresiones regulares, **TF-IDF disperso** (ML clásico) frente a **embeddings densos** (deep learning), recuperador del RAG |
| 27/11 | Transformers: atención, consulta/clave/valor, codificación posicional, generación autorregresiva, caché KV | Gemini como transformer generativo; la app explica qué pasa dentro del modelo y por qué el RAG limita el contexto |

## 4. Estructura del repositorio

```
├── app.py                      # Aplicación web (Streamlit)
├── src/
│   ├── texto.py                # Normalización (tildes, montos, facturas)
│   ├── rag.py                  # Recuperación + generación (Gemini u Ollama)
│   ├── red_desde_cero.py       # Red con embeddings, ReLU, dropout y Adam en NumPy
│   └── liquidador.py           # Cálculo de factura, IVA y retención
├── scripts/
│   ├── generar_dataset.py      # Crea y depura data/transacciones.csv
│   ├── corpus_fuente.py        # Crea data/corpus_tributario.jsonl
│   └── entrenar.py             # Entrena, evalúa y guarda modelos y métricas
├── data/
│   ├── transacciones.csv       # Dataset depurado (2.565 filas)
│   ├── corpus_tributario.jsonl # Base de conocimiento del RAG
│   ├── clusters_2d.csv         # Resultado de K-Means para la gráfica
│   └── ejemplo_lote.csv        # Archivo de prueba para clasificar en lote
├── models/                     # Modelos entrenados (.joblib)
├── reports/                    # Métricas, matriz de confusión y reportes
├── docs/guion_video.md         # Guion de la sustentación (7 min)
├── Dockerfile                  # Ejecución en contenedor
└── requirements.txt
```

## 5. Datos

### 5.1 Dataset de transacciones (`data/transacciones.csv`)
Dataset **sintético** generado con `scripts/generar_dataset.py` (semilla 2026) a partir de plantillas redactadas
por la autora, con conocimiento contable, para 15 cuentas del PUC. Incluye variaciones de proveedores, productos,
montos, fechas, medios de pago (Nequi, Daviplata, PSE…) y cuatro estilos de redacción.

| Columna | Descripción |
|---|---|
| `descripcion` | Texto libre de la transacción |
| `cuenta_puc` | Cuenta PUC (etiqueta) — 15 clases |
| `nombre_cuenta` | Nombre de la cuenta según el Decreto 2650 de 1993 |
| `estilo` | `formal`, `informal`, `con_errores`, `corto` (para medir sesgo) |
| `plantilla` | Plantilla de origen (para evaluar sin fuga de datos) |

**Depuración:** normalización de espacios, eliminación de vacíos y duplicados exactos (3.000 → 2.565 filas),
y eliminación de descripciones idénticas con cuentas distintas (ambiguas).

### 5.2 Corpus del RAG (`data/corpus_tributario.jsonl`)
26 fragmentos: **resúmenes didácticos** del Estatuto Tributario (arts. 368, 420, 424, 437, 447, 454, 468, 477, 485,
488, 490, 600, 616-1, 771-2, 911), del DUR 1625 de 2016, del PUC (Decreto 2650 de 1993) y de notas de clase. Cada
fragmento trae su fuente para que el usuario verifique el texto oficial en el normograma de la DIAN.

## 6. Modelos y resultados

Para no inflar las métricas, **una plantilla de redacción por cuenta y estilo se reserva solo para prueba**: el modelo
se evalúa con frases que nunca vio (2.042 filas de entrenamiento, 523 de prueba).

| Modelo | Exactitud | F1 macro |
|---|---|---|
| Regresión logística (TF-IDF) | 79,5 % | 74,9 % |
| **Red neuronal MLP** (TF-IDF → 128 neuronas ReLU → softmax) | **82,4 %** | **78,8 %** |
| Red con embeddings desde cero en NumPy | 80,5 % | 75,8 % |

**Red desde cero (`src/red_desde_cero.py`).** Sin frameworks, para mostrar lo que pasa por dentro:
tokens (palabras + subpalabras de 3 letras) → **embedding** de 32 dimensiones (vector denso) → promedio →
capa oculta de 64 neuronas `z = x·W1 + b1` con **ReLU** → **dropout del 30 %** (solo en entrenamiento) →
capa de salida con **softmax**. Se entrena con **retropropagación** (regla de la cadena), el optimizador **Adam**,
entropía cruzada y regularización L2, durante 40 épocas. Tiene 39.727 parámetros. Las curvas de pérdida por época
están en la app y en `reports/metricas.json`.

**K-Means (k = 15):** pureza 41,6 %, ARI 0,12. Los grupos son interpretables (arriendos, seguros, reparaciones,
honorarios…), pero mezclan cuentas con vocabulario parecido; por eso la clasificación final se hace con aprendizaje
supervisado y K-Means se usa para explorar.

La matriz de confusión y los reportes por clase están en `reports/`.

## 7. Sesgos y marco ético-legal

**Exactitud por estilo de redacción:**

| Estilo | Regresión logística | MLP | Red con embeddings |
|---|---|---|---|
| Formal | 83 % | 86 % | 83 % |
| Muy corta | 79 % | 84 % | 74 % |
| Informal | 75 % | 75 % | 79 % |
| Con errores ortográficos | 60 % | 62 % | 66 % |

El modelo funciona peor con la redacción informal o con errores, que es justamente la de muchos tenderos y
microempresarios. La causa es la **representación desigual**: 73 % de los ejemplos son formales.
**Mitigaciones:** n-gramas de caracteres (toleran errores), normalización de tildes y montos, pesos balanceados por
clase y aviso de **confianza baja** en la app. Las **subpalabras de la red con embeddings** reducen la brecha: es el
modelo que mejor trata el lenguaje informal y con errores. **Mejora futura:** recolectar ejemplos reales informales, anonimizados.

Otros riesgos: datos sintéticos; normas que cambian (tarifas, UVT, bases); posibles alucinaciones del LLM, que se
reducen obligándolo a responder solo con los fragmentos recuperados y mostrando las fuentes.

**Marco normativo:** Colombia no tiene aún una ley específica de IA; el referente es el **CONPES 4144 de 2025 —
Política Nacional de Inteligencia Artificial** (eje de ética y gobernanza) y la **Guía Ética de IA para entidades
públicas (MinTIC, 2026)**. Como referente internacional, el **Reglamento (UE) 2024/1689** ubicaría esta app en
riesgo limitado, con deber de **transparencia**: la app avisa que las respuestas son generadas por IA. No se
almacenan datos personales (Ley 1581 de 2012) y se aclara que no reemplaza al contador público (Ley 43 de 1990).

## 8. Cómo ejecutarlo

```bash
git clone https://github.com/maritzalutder/contaia.git
cd contaia
pip install -r requirements.txt
python scripts/generar_dataset.py     # opcional: regenera el dataset
python scripts/corpus_fuente.py       # opcional: regenera el corpus
python scripts/entrenar.py            # opcional: reentrena los modelos
streamlit run app.py
```

Para activar Gemini, copie `.streamlit/secrets.toml.example` como `.streamlit/secrets.toml` y pegue su clave de
Google AI Studio. Sin clave, la app funciona igual y el asistente muestra los fragmentos recuperados.

**Modelo local con Ollama (opcional):** instale Ollama, ejecute `ollama pull llama3.2` y en la app elija
*Ollama (local)* en los parámetros del asistente. Solo funciona cuando la app corre en su propio computador.

**Con Docker:**
```bash
docker build -t contaia .
docker run -p 8501:8501 -e GEMINI_API_KEY=su_clave contaia
```

## 9. Despliegue

Desplegada en **Streamlit Community Cloud** (Python 3.13). La clave de Gemini se guarda en *App settings → Secrets*,
nunca en el repositorio.

## 10. Referencias

- Consejo Nacional de Política Económica y Social. (2025). *Documento CONPES 4144: Política Nacional de Inteligencia Artificial*. Departamento Nacional de Planeación.
- Ministerio de Tecnologías de la Información y las Comunicaciones. (2026). *Guía ética para la implementación, desarrollo y uso de sistemas de inteligencia artificial en entidades públicas de Colombia*.
- Parlamento Europeo y Consejo de la Unión Europea. (2024). *Reglamento (UE) 2024/1689 de inteligencia artificial*.
- Presidencia de la República de Colombia. (1989). *Decreto 624 de 1989, Estatuto Tributario*.
- Presidencia de la República de Colombia. (1993). *Decreto 2650 de 1993, Plan Único de Cuentas para comerciantes*.
- Presidencia de la República de Colombia. (2016). *Decreto 1625 de 2016, Decreto Único Reglamentario en materia tributaria*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.
