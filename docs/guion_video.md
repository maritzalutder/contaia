# Guion de la sustentación (máximo 7 minutos)

**Formato:** cámara abierta en una esquina + pantalla compartida (app abierta en el navegador y GitHub en otra pestaña).
**Antes de grabar:** abre la app (que esté "despierta"), ten listas las pestañas y cierra notificaciones.

---

### 0:00 – 0:40 · Presentación y problema
> "Hola, soy Maritza Lutder Velásquez, estudiante de Ingeniería de Sistemas de la Universitaria de Colombia, y este es
> mi proyecto final de Inteligencia Artificial 1: **ContaIA**. Como contadora pública he visto que muchos comerciantes
> pequeños anotan sus cuentas en un cuaderno, con sus propias palabras, y les cuesta saber en qué cuenta del PUC va cada
> gasto o cómo aplicar el IVA y la retención. ContaIA les ayuda a clasificar, entender la norma y calcular."

**Pantalla:** pestaña *Inicio*.

### 0:40 – 1:30 · Arquitectura
> "La solución tiene tres partes. Primero, un clasificador de aprendizaje supervisado: el texto se normaliza, se
> convierte en vectores TF-IDF y una red neuronal predice la cuenta. Segundo, un pipeline RAG: se recuperan los
> fragmentos de norma más parecidos a la pregunta y Gemini redacta la respuesta solo con ellos. Tercero, K-Means,
> que es aprendizaje no supervisado, para descubrir grupos de transacciones."

**Pantalla:** diagrama de arquitectura.

### 1:30 – 2:45 · Demo 1: clasificador (inferencia en tiempo real)
1. Escribe: `compre 20 cajas de colores pa vender` → cuenta **1435 Mercancías**.
2. Escribe: `pague la luz del local` → **5135 Servicios**.
3. Abre **¿Cómo lo procesa el modelo?** y explica: normalización con regex → tokens → vector TF-IDF disperso →
   capa oculta ReLU → softmax.
4. Cambia a **Red con embeddings desde cero (NumPy)**: muestra el vector denso de 32 números y di
   "esta red la programé sin frameworks: embedding, ReLU, dropout del 30 % y retropropagación con Adam".
5. (Si sobra tiempo) Abre *Clasificar varias transacciones* y sube `data/ejemplo_lote.csv`.
> "El modelo responde en tiempo real y muestra su nivel de confianza. Si la confianza es baja, la app lo advierte."

### 2:45 – 4:00 · Demo 2: asistente con RAG
1. Abre **Parámetros de la IA generativa**: "dejo la temperatura en 0,2 porque en normas y cálculos quiero
   respuestas exactas, no creativas; top-p y top-k limitan los tokens candidatos y el máximo de tokens controla el costo".
2. Pregunta: *¿El descuento por pronto pago disminuye el IVA de la factura?*
3. Muestra la respuesta con la cita **[ET art. 454]** y el conteo de tokens.
4. Abre *Ver fragmentos recuperados* y luego **¿Qué pasa dentro de Gemini?** (transformer: atención, generación token a token).
> "Aquí se ve la parte de recuperación: estos son los fragmentos y su similitud. Gemini no inventa: debe responder
> solo con ellos y citar la fuente. Eso reduce las alucinaciones."

### 4:00 – 4:40 · Demo 3: liquidador y grupos
1. *Liquidar factura*: 59 unidades a $74.000, descuento del 7 %, comprador agente de retención → neto **$4.730.342**
   y asiento cuadrado.
2. *Grupos*: muestra la gráfica y la tabla de palabras por grupo.

### 4:40 – 5:30 · Código y datos en GitHub
**Pantalla:** el repositorio.
> "El código está organizado en `src`, `scripts`, `data`, `models` y `reports`. El dataset tiene 2.565 transacciones
> depuradas de 15 cuentas. Para evaluar sin trampa, separé plantillas de redacción completas para la prueba. La red
> neuronal MLP logró 82,4 % de exactitud, la red con embeddings que programé desde cero 80,5 % y la regresión
> logística 79,5 %. En las curvas se ve cómo baja la pérdida en cada época."

### 5:30 – 6:40 · Sesgo y ley de IA
**Pantalla:** pestaña *Métricas, sesgos y ética*.
> "Analicé si el modelo funciona igual para todos. Con texto formal acierta 86 %, pero con errores ortográficos baja
> a 62 %. Eso es un sesgo por representación: hay menos ejemplos informales, y justamente así escriben muchos
> microempresarios. Lo mitigué con n-gramas de caracteres, pesos balanceados y alertas de confianza baja, y la red
> con embeddings de subpalabras reduce la brecha: con errores sube a 66 % y con lenguaje informal a 79 %.
> En cuanto a la ley: Colombia todavía no tiene una ley específica de IA; se guía por el CONPES 4144 de 2025,
> la Política Nacional de IA. Siguiendo el principio de transparencia, la app avisa que las respuestas son de IA y
> que no reemplazan a un contador. Además no guarda datos personales, por la Ley 1581 de 2012."

### 6:40 – 7:00 · Cierre
> "ContaIA muestra cómo el aprendizaje supervisado, el no supervisado, las redes neuronales y el RAG pueden apoyar a
> los pequeños comerciantes colombianos. Como mejora futura, quiero entrenarlo con transacciones reales anonimizadas.
> Muchas gracias."
