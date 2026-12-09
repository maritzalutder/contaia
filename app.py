"""ContaIA — Asistente contable y tributario con Machine Learning + RAG.
Proyecto Integrador de Aula · Inteligencia Artificial 1 · Universitaria de Colombia.
Ejecutar:  streamlit run app.py
"""
import json, os
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.texto import normalizar
import numpy as np
from src.rag import Recuperador, generar, generar_local, Parametros
from src.red_desde_cero import RedEmbeddings, tokenizar
from src.liquidador import liquidar, tarifa_retencion

RAIZ = Path(__file__).parent
st.set_page_config(page_title="ContaIA · Asistente contable", page_icon="🧾", layout="wide")

NOMBRES = {
    "1435": "Mercancías no fabricadas por la empresa", "1524": "Equipo de oficina",
    "1528": "Equipo de computación y comunicación", "4135": "Comercio al por mayor y al por menor (ventas)",
    "4175": "Devoluciones en ventas", "4210": "Ingresos financieros", "5105": "Gastos de personal",
    "5110": "Honorarios", "5115": "Impuestos", "5120": "Arrendamientos", "5130": "Seguros",
    "5135": "Servicios", "5145": "Mantenimiento y reparaciones", "5195": "Gastos diversos",
    "5305": "Gastos financieros",
}
pesos = lambda v: "$" + f"{v:,.0f}".replace(",", ".")

@st.cache_resource
def cargar_modelos():
    return {"Red neuronal MLP (scikit-learn)": joblib.load(RAIZ / "models" / "red_neuronal_mlp.joblib"),
            "Red con embeddings desde cero (NumPy)": RedEmbeddings.cargar(RAIZ / "models" / "red_embeddings_numpy.npz"),
            "Regresión logística": joblib.load(RAIZ / "models" / "regresion_logistica.joblib")}

def probabilidades(modelo, textos):
    """Las redes desde cero normalizan por dentro; los pipelines de sklearn reciben el texto normalizado."""
    if isinstance(modelo, RedEmbeddings):
        return modelo.predict_proba(list(textos))
    return modelo.predict_proba([normalizar(t) for t in textos])

@st.cache_resource
def cargar_recuperador():
    return Recuperador()

@st.cache_data
def cargar_metricas():
    return json.loads((RAIZ / "reports" / "metricas.json").read_text(encoding="utf-8"))

def secreto(nombre):
    try:
        return st.secrets.get(nombre, "")
    except Exception:
        return ""

def api_key():
    k = secreto("GEMINI_API_KEY")
    return st.session_state.get("clave_usuario") or k or os.getenv("GEMINI_API_KEY", "")

def paso_a_paso(m, nombre, texto, proba):
    st.markdown("**1. Normalización** (minúsculas, sin tildes, montos y facturas reemplazados con expresiones regulares)")
    st.code(f"Original:    {texto}\nNormalizado: {normalizar(texto)}")
    st.markdown("**2. Tokenización** (palabras + subpalabras de 3 letras, útiles cuando hay errores de ortografía)")
    st.write(" · ".join(f"`{t}`" for t in tokenizar(texto)[:40]))
    if isinstance(m, RedEmbeddings):
        X = m.bolsa([texto]); conocidos = int(X.nnz)
        h0 = (X @ m.E)[0]; z1 = h0 @ m.W1 + m.b1; h1 = np.maximum(0, z1)
        st.markdown(f"**3. Embedding (vector denso):** {conocidos} tokens conocidos de un vocabulario de {len(m.vocab):,} "
                    f"se convierten cada uno en un vector de {m.E.shape[1]} números y se promedian:".replace(",", "."))
        st.bar_chart(pd.DataFrame({"valor": h0}), height=160)
        st.markdown(f"**4. Capa oculta:** z = x·W1 + b1 con {m.W1.shape[1]} neuronas y activación **ReLU** → "
                    f"{int((h1 > 0).sum())} neuronas activas y {int((h1 == 0).sum())} apagadas (salida 0) para esta frase. "
                    f"El **dropout del 30 %** solo se aplica durante el entrenamiento.")
        st.caption(f"Parámetros totales de la red: {m.num_parametros():,}".replace(",", "."))
    else:
        tf, clf = m.named_steps["tfidf"], m.named_steps["clf"]
        x = tf.transform([normalizar(texto)])
        nombres = np.concatenate([[f"{n}: {t}" for t in v.get_feature_names_out()] for n, v in tf.transformer_list])
        idx = x.indices[np.argsort(x.data)[::-1][:8]]
        st.markdown(f"**3. Vector TF-IDF (disperso):** de {x.shape[1]:,} posiciones solo {x.nnz} son distintas de cero. "
                    "Pesan más los términos frecuentes en la frase y raros en el resto del dataset:".replace(",", "."))
        st.dataframe(pd.DataFrame({"término": nombres[idx], "peso TF-IDF": x.toarray()[0, idx].round(3)}), hide_index=True)
        if hasattr(clf, "coefs_"):
            h = np.maximum(0, x @ clf.coefs_[0] + clf.intercepts_[0])
            st.markdown(f"**4. Capa oculta:** {clf.coefs_[0].shape[1]} neuronas con **ReLU** → {int((h > 0).sum())} activas para esta frase. "
                        f"Regularización L2 de los pesos (alpha = {clf.alpha}); optimizador Adam.")
        else:
            st.markdown("**4. Modelo lineal:** una suma ponderada (pesos + sesgo) por cada cuenta, sin capas ocultas: "
                        "es como 15 perceptrones en paralelo.")
    st.markdown("**5. Softmax:** convierte las puntuaciones de salida en probabilidades que suman 1 "
                f"(la más alta: {proba.max():.0%}).")

# ---------------- Barra lateral ----------------
with st.sidebar:
    st.title("🧾 ContaIA")
    st.caption("Asistente contable y tributario para pequeños comerciantes en Colombia.")
    st.markdown("**Autora:** Maritza Lutder Velásquez  \n**Curso:** Inteligencia Artificial 1  \n"
                "**Docente:** Amaury Giovanni Méndez Aguirre  \nUniversitaria de Colombia · 2026")
    st.divider()
    if api_key():
        st.success("Gemini conectado ✅")
    else:
        st.warning("Sin clave de Gemini: el asistente mostrará solo los fragmentos recuperados.")
        st.text_input("Clave de Gemini (opcional, no se guarda)", type="password", key="clave_usuario")
    st.divider()
    st.info("⚠️ Herramienta académica. Las respuestas son generadas por IA y **no reemplazan** "
            "la asesoría de un contador público ni el texto oficial de la norma.")

t_inicio, t_clas, t_rag, t_liq, t_grupos, t_etica = st.tabs(
    ["🏠 Inicio", "🏷️ Clasificar transacción", "💬 Asistente tributario (RAG)",
     "🧮 Liquidar factura", "🔍 Grupos (no supervisado)", "⚖️ Métricas, sesgos y ética"])

# ---------------- Inicio ----------------
with t_inicio:
    st.header("¿Qué problema resuelve?")
    st.write("En Colombia la gran mayoría de las empresas son micro y pequeñas, y muchos comerciantes "
             "registran sus operaciones en cuadernos o mensajes de texto, con su propio lenguaje. "
             "Clasificarlas en el Plan Único de Cuentas (PUC) y entender reglas como el IVA, la retención "
             "en la fuente o los descuentos exige conocimiento contable que no siempre tienen. "
             "**ContaIA** ayuda en tres frentes:")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 🏷️ Clasifica\nEscribe una transacción como la dirías y un modelo de ML sugiere la cuenta del PUC.")
    c2.markdown("### 💬 Explica\nUn pipeline RAG busca en normas tributarias y Gemini responde citando el artículo.")
    c3.markdown("### 🧮 Calcula\nLiquida la factura: descuento, IVA, retención y neto, con el asiento contable.")
    st.subheader("Arquitectura")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF3FB", fontname="Helvetica"];
      U [label="Usuario\\n(Streamlit)", fillcolor="#FFF4D6"];
      N [label="Normalización\\nde texto"]; V [label="TF-IDF\\npalabras + caracteres"];
      M [label="Red neuronal MLP /\\nRegresión logística"]; P [label="Cuenta PUC\\n+ probabilidad", fillcolor="#E6F4EA"];
      C [label="Corpus tributario\\n(26 fragmentos)"]; R [label="Recuperador híbrido\\n(similitud coseno)"];
      G [label="Gemini\\n(generación)"]; A [label="Respuesta\\ncon citas", fillcolor="#E6F4EA"];
      K [label="K-Means\\n(no supervisado)"];
      U -> N -> V -> M -> P; U -> R; C -> R -> G -> A; V -> K;
    }""")
    st.subheader("Relación con los temas del curso")
    st.dataframe(pd.DataFrame([
        ("23/11", "Perceptrón, funciones de activación, modelos locales y tokens", "Capas ReLU y softmax; opción de modelo local con Ollama; conteo de tokens"),
        ("24/11", "Parámetros de la IA generativa, Flask, pesos, sesgo, gradiente, dropout", "Temperatura/top-p/top-k/máx. tokens; red desde cero con retropropagación, Adam, L2 y dropout 30 %"),
        ("25/11", "Tensores y redes convolucionales", "Matrices de pesos y lotes como tensores; CNN para leer facturas escaneadas como trabajo futuro"),
        ("26/11", "Procesamiento de texto: tokenización, TF-IDF, vectores dispersos y densos, embeddings, RAG", "Normalización con regex, TF-IDF disperso, embeddings densos y recuperador del RAG"),
        ("27/11", "Transformers: atención, consulta/clave/valor, posición, caché KV", "Gemini como transformer generativo; explicación dentro de la app"),
    ], columns=["Clase", "Tema", "Dónde se aplica en ContaIA"]), hide_index=True, use_container_width=True)

# ---------------- Clasificador ----------------
with t_clas:
    st.header("Clasificar una transacción en el PUC")
    st.write("Escribe la transacción con tus palabras. El modelo fue entrenado con 2.565 descripciones depuradas.")
    modelos = cargar_modelos()
    ejemplos = ["Pago de arriendo del local de noviembre", "compre 20 cajas de colores pa vender",
                "le pague al tecnico que arreglo la nevera", "comision del banco por transferencias",
                "Compra de impresora multifuncional para la oficina"]
    col_a, col_b = st.columns([3, 1])
    texto = col_a.text_input("Descripción de la transacción", value=ejemplos[1])
    nombre_modelo = col_b.selectbox("Modelo", list(modelos))
    st.caption("Ejemplos: " + " · ".join(f"_{e}_" for e in ejemplos))
    if texto.strip():
        m = modelos[nombre_modelo]
        proba = probabilidades(m, [texto])[0]
        clases = m.clases_ if isinstance(m, RedEmbeddings) else m.classes_
        top = pd.DataFrame({"cuenta": clases, "probabilidad": proba}).nlargest(3, "probabilidad")
        mejor = top.iloc[0]
        st.metric("Cuenta sugerida", f"{mejor.cuenta} · {NOMBRES[mejor.cuenta]}", f"{mejor.probabilidad:.0%} de confianza")
        if mejor.probabilidad < 0.5:
            st.warning("Confianza baja: revisa la sugerencia o escribe la transacción con más detalle.")
        top["cuenta"] = top["cuenta"] + " " + top["cuenta"].map(NOMBRES)
        st.bar_chart(top.set_index("cuenta"), horizontal=True)
        with st.expander("🔬 ¿Cómo lo procesa el modelo? (paso a paso)"):
            paso_a_paso(m, nombre_modelo, texto, proba)
    with st.expander("Clasificar varias transacciones (archivo CSV con columna 'descripcion')"):
        archivo = st.file_uploader("Archivo CSV", type="csv")
        if archivo:
            lote = pd.read_csv(archivo)
            if "descripcion" in lote:
                m = modelos[nombre_modelo]
                P = probabilidades(m, lote["descripcion"].astype(str))
                lote["cuenta_sugerida"] = np.asarray(m.classes_ if not isinstance(m, RedEmbeddings) else m.clases_)[P.argmax(1)]
                lote["nombre_cuenta"] = lote["cuenta_sugerida"].map(NOMBRES)
                lote["confianza"] = P.max(axis=1).round(2)
                st.dataframe(lote, use_container_width=True)
            else:
                st.error("El archivo debe tener una columna llamada 'descripcion'.")

# ---------------- RAG ----------------
with t_rag:
    st.header("Asistente tributario con RAG")
    st.write("Pregunta sobre IVA, retención, descuentos, devoluciones o el PUC. El sistema **recupera** los "
             "fragmentos de norma más parecidos a tu pregunta y **Gemini** redacta la respuesta usando solo esos fragmentos.")
    preguntas = ["¿El descuento por pronto pago disminuye el IVA de la factura?",
                 "¿Qué requisitos debo cumplir para ser no responsable de IVA?",
                 "¿Le practico retención a un proveedor del Régimen SIMPLE?",
                 "¿Cuál es la diferencia entre un bien excluido y uno exento?"]
    sel = st.selectbox("Preguntas de ejemplo", ["(escribe la tuya)"] + preguntas)
    pregunta = st.text_area("Tu pregunta", value="" if sel.startswith("(") else sel, height=80)
    with st.expander("⚙️ Parámetros de la IA generativa", expanded=False):
        c1, c2 = st.columns(2)
        motor = c1.radio("Modelo generativo", ["Gemini (nube)", "Ollama (local, solo en tu PC)"])
        modelo_local = c2.text_input("Modelo de Ollama", "llama3.2", disabled=motor.startswith("Gemini"))
        c1, c2, c3, c4 = st.columns(4)
        temperatura = c1.slider("Temperatura", 0.0, 2.0, 0.2, 0.1,
                                help="Baja para respuestas exactas (normas, cálculos); alta para textos creativos.")
        top_p = c2.slider("Top-p", 0.1, 1.0, 0.9, 0.05, help="Probabilidad acumulada de los tokens candidatos.")
        top_k = c3.slider("Top-k", 1, 100, 40, help="Cantidad máxima de tokens candidatos en cada paso.")
        max_tok = c4.slider("Máx. tokens de salida", 100, 4000, 2000, 50, help="Limita la extensión y el costo.")
        k = st.slider("Fragmentos a recuperar (k)", 2, 6, 4, help="Más fragmentos = más contexto, pero más tokens de entrada.")
    params = Parametros(temperatura, top_p, top_k, max_tok)
    if st.button("Preguntar", type="primary") and pregunta.strip():
        frags = cargar_recuperador().buscar(pregunta, k)
        clave = api_key()
        resp = None
        try:
            if motor.startswith("Ollama"):
                with st.spinner("El modelo local está generando…"):
                    resp, modelo_usado, uso = generar_local(pregunta, frags, modelo_local, params=params)
            elif clave:
                with st.spinner("Gemini está redactando la respuesta…"):
                    resp, modelo_usado, uso = generar(pregunta, frags, clave, secreto("GEMINI_MODEL") or None, params)
        except Exception as e:
            st.error(f"No se pudo generar la respuesta ({e}). Abajo están los fragmentos recuperados.")
        if resp:
            st.markdown(resp)
            st.caption(f"Respuesta generada con IA ({modelo_usado}). Verifica siempre la norma vigente.")
            if uso.get("total"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Tokens de entrada", uso["entrada"]); c2.metric("Tokens de salida", uso["salida"]); c3.metric("Total", uso["total"])
                if motor.startswith("Gemini"):
                    costo = (uso["entrada"] or 0) / 1e6 * 1.50 + (uso["salida"] or 0) / 1e6 * 7.50
                    st.caption(f"Costo estimado si se pagara (referencia: USD 1,50 entrada y 7,50 salida por millón de tokens): "
                               f"USD {costo:.5f}. Con la clave gratuita de AI Studio no se cobra, pero hay límite de uso.")
        elif not clave and motor.startswith("Gemini"):
            st.info("Modo sin clave: estos son los fragmentos más relevantes para tu pregunta.")
            st.markdown(f"**{frags[0].titulo}** [{frags[0].fuente}]: {frags[0].texto}")
        with st.expander("Ver fragmentos recuperados (transparencia del RAG)", expanded=not resp):
            for f in frags:
                st.markdown(f"**{f.titulo}** — _{f.fuente}_ · similitud {f.puntaje:.2f}\n\n{f.texto}\n\nFuente: {f.referencia}")
                st.divider()
    with st.expander("🧠 ¿Qué pasa dentro de Gemini? (transformers)"):
        st.markdown("""
1. **Tokenización:** la pregunta y los fragmentos se parten en tokens (palabras o pedazos de palabra).
2. **Embeddings + posición:** cada token se convierte en un vector denso y se le suma información de su posición en el texto.
3. **Atención (consulta, clave, valor):** cada token "pregunta" (*query*) a los demás qué tan relevantes son (*key*) y toma
   su información (*value*). Se hace en paralelo para todos los tokens, por eso los transformers son más rápidos que las redes recurrentes.
4. **Generación autorregresiva:** la respuesta se produce token por token; cada token nuevo depende de los anteriores.
   La *caché KV* guarda las claves y valores ya calculados para no repetir el trabajo.
5. **Ventana de contexto:** el modelo solo "ve" lo que cabe en su contexto. Por eso el RAG le pasa únicamente los *k*
   fragmentos más relevantes, en lugar de todo el Estatuto Tributario.

La **temperatura**, el **top-p** y el **top-k** controlan cómo se escoge cada siguiente token entre los más probables.
""")

# ---------------- Liquidador ----------------
with t_liq:
    st.header("Liquidar una factura de compra")
    c1, c2, c3 = st.columns(3)
    cant = c1.number_input("Cantidad", 1, 100000, 59)
    precio = c2.number_input("Precio unitario antes de IVA", 0, 100_000_000, 74000, step=1000)
    desc = c3.number_input("Descuento comercial (%)", 0.0, 100.0, 7.0, step=1.0) / 100
    c4, c5, c6 = st.columns(3)
    iva_ok = c4.checkbox("Vendedor responsable de IVA (19 %)", True)
    agente = c5.checkbox("El comprador es agente de retención", True)
    simple = c6.checkbox("El vendedor está en el SIMPLE", False)
    declarante = st.radio("El vendedor es…", ["Declarante de renta", "No declarante"], horizontal=True) == "Declarante de renta"
    tr = tarifa_retencion(agente, simple, declarante)
    L = liquidar(cant, precio, desc, 0.19 if iva_ok else 0.0, tr)
    filas = [("Subtotal", L.subtotal), ("(−) Descuento comercial", -L.descuento), ("Base gravable", L.base),
             ("(+) IVA 19 %" if iva_ok else "(+) IVA (no aplica)", L.iva), ("Total factura", L.total),
             (f"(−) Retención en la fuente {tr*100:.1f} %".replace(".", ","), -L.retencion), ("Neto a pagar", L.neto)]
    a, b = st.columns(2)
    a.subheader("Factura")
    a.dataframe(pd.DataFrame([(c, pesos(v) if v >= 0 else "−" + pesos(-v)) for c, v in filas], columns=["Concepto", "Valor"]),
                hide_index=True, use_container_width=True)
    b.subheader("Asiento sugerido (comprador)")
    asiento = [("1435", "Mercancías no fabricadas por la empresa", L.base, 0)]
    if L.iva: asiento.append(("2408", "IVA descontable", L.iva, 0))  # comprador responsable de IVA
    asiento.append(("2205", "Proveedores nacionales", 0, L.neto))
    if L.retencion: asiento.append(("236540", "Retención en la fuente – compras", 0, L.retencion))
    df_as = pd.DataFrame(asiento, columns=["PUC", "Cuenta", "Débito", "Crédito"])
    df_as.loc[len(df_as)] = ["", "Sumas iguales", df_as["Débito"].sum(), df_as["Crédito"].sum()]
    b.dataframe(df_as.assign(**{c: df_as[c].map(lambda v: pesos(v) if v else "") for c in ["Débito", "Crédito"]}),
                hide_index=True, use_container_width=True)
    if tr == 0:
        b.caption("Sin retención: " + ("el comprador no es agente de retención." if not agente else
                                        "el vendedor pertenece al SIMPLE (art. 911 ET)." if simple else ""))
    elif L.retencion == 0:
        b.caption("Sin retención: la base no supera 27 UVT ($1.414.098).")

# ---------------- K-Means ----------------
with t_grupos:
    st.header("Descubrir grupos de transacciones (K-Means)")
    st.write("Sin usar las etiquetas, K-Means agrupa las 2.565 descripciones según las palabras que comparten. "
             "Sirve para encontrar patrones de gasto y revisar transacciones parecidas en lote.")
    met = cargar_metricas()["kmeans"]
    puntos = pd.read_csv(RAIZ / "data" / "clusters_2d.csv", dtype={"cuenta_puc": str})
    puntos["grupo"] = "G" + puntos["grupo"].astype(str).str.zfill(2)
    st.scatter_chart(puntos, x="x", y="y", color="grupo", height=420)
    c1, c2 = st.columns(2)
    c1.metric("Pureza de los grupos", f"{met['pureza']:.0%}"); c2.metric("Índice Rand ajustado (ARI)", f"{met['ARI']:.2f}")
    st.dataframe(pd.DataFrame([(f"G{int(g):02d}", ", ".join(t)) for g, t in met["terminos_por_grupo"].items()],
                              columns=["Grupo", "Palabras más representativas"]), hide_index=True, use_container_width=True)
    g = st.selectbox("Ver transacciones del grupo", sorted(puntos["grupo"].unique()))
    st.dataframe(puntos[puntos.grupo == g][["descripcion", "cuenta_puc"]].head(15), hide_index=True, use_container_width=True)

# ---------------- Métricas y ética ----------------
with t_etica:
    st.header("Desempeño, sesgos y uso responsable")
    met = cargar_metricas()
    st.write(f"Evaluación con **{met['n_prueba']} transacciones de prueba** redactadas con plantillas que el modelo "
             f"**nunca vio** en el entrenamiento ({met['n_entrenamiento']} filas), para no inflar los resultados.")
    NOM = {"regresion_logistica": "Regresión logística", "red_neuronal_mlp": "Red neuronal MLP (scikit-learn)",
           "red_embeddings_numpy": "Red con embeddings (NumPy)"}
    tabla = pd.DataFrame({NOM[n]: {"Exactitud": v["exactitud"], "F1 macro": v["f1_macro"]} for n, v in met["modelos"].items()}).T
    st.dataframe(tabla.style.format("{:.1%}"), use_container_width=True)
    st.subheader("¿El modelo funciona igual para todos? Exactitud por estilo de redacción")
    est = pd.DataFrame({NOM[n]: v["exactitud_por_estilo"] for n, v in met["modelos"].items()})
    est.index = est.index.map({"formal": "Formal", "informal": "Informal", "con_errores": "Con errores ortográficos", "corto": "Muy corta"})
    st.bar_chart(est, stack=False, y_label="Exactitud")
    st.markdown("""
**Sesgo detectado.** El modelo acierta más con descripciones formales que con las escritas de manera informal o con
errores ortográficos. Esas formas de escribir son más comunes en tenderos y microempresarios, justo el público que más
podría beneficiarse. La causa es la **representación desigual en los datos** (73 % formales). Mitigaciones aplicadas:
n-gramas de caracteres (toleran errores), normalización de tildes y montos, `class_weight="balanced"` y aviso de
confianza baja. La **red con embeddings de subpalabras** es la que menos sesgo muestra: con errores ortográficos
sube a 66 % y con lenguaje informal a 79 %. Mejora futura: recolectar ejemplos reales informales y anonimizados.

**Otros riesgos:** el dataset es **sintético** (generado con plantillas), así que no representa toda la variedad real;
la norma tributaria **cambia** (tarifas, UVT, bases) y el corpus puede quedar desactualizado; el LLM puede
**alucinar**, por eso el RAG lo obliga a citar los fragmentos y se muestran las fuentes.

**Marco normativo de IA.** Colombia aún no tiene una ley específica de IA; la guía es el **CONPES 4144 de 2025 (Política
Nacional de Inteligencia Artificial)**, con un eje de ética y gobernanza, y la **Guía Ética de IA para entidades públicas
(MinTIC, 2026)**. Como referente internacional, el **Reglamento Europeo de IA (UE 2024/1689)** clasificaría esta app como
de riesgo limitado, con deber de **transparencia**: avisar al usuario que habla con una IA, como se hace aquí.
La app no guarda datos personales (Ley 1581 de 2012) y aclara que no reemplaza al contador público (Ley 43 de 1990).
""")
    st.subheader("Curvas de aprendizaje (pérdida por época)")
    st.caption("La pérdida (entropía cruzada) baja en cada época a medida que el descenso de gradiente ajusta los pesos.")
    c1, c2 = st.columns(2)
    c1.line_chart(pd.DataFrame({"MLP scikit-learn": met["mlp_sklearn"]["curva_perdida"]}), x_label="Época", y_label="Pérdida")
    c2.line_chart(pd.DataFrame({"Red con embeddings (NumPy)": met["red_embeddings_numpy"]["curva_perdida"]}), x_label="Época", y_label="Pérdida")
    st.image(str(RAIZ / "reports" / "matriz_confusion.png"), caption="Matriz de confusión en el conjunto de prueba", width=520)
