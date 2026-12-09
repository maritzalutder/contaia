"""Entrena y evalúa los modelos del clasificador de cuentas PUC.

- Supervisado: Regresión logística y Red neuronal (MLP) sobre TF-IDF (palabras + caracteres).
- No supervisado: K-Means sobre TF-IDF para descubrir grupos de transacciones.
- Evaluación sin fuga de datos: una plantilla de redacción por cuenta y estilo queda
  solo en prueba, así el modelo se evalúa con frases que nunca vio.
- Análisis de sesgo: exactitud por estilo de redacción.

Uso:  python scripts/entrenar.py
"""
import json, random, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src.texto import normalizar
from src.red_desde_cero import RedEmbeddings, tokenizar
from collections import Counter

random.seed(7); np.random.seed(7)
df = pd.read_csv(RAIZ / "data" / "transacciones.csv", dtype={"cuenta_puc": str})
df["texto"] = df["descripcion"].map(normalizar)

# ---- partición por plantilla (sin fuga) ----
prueba = set()
for cuenta in df["cuenta_puc"].unique():
    for tipo in ("F", "I"):
        pl = sorted(df.loc[(df.cuenta_puc == cuenta) & df.plantilla.str.contains(f"-{tipo}"), "plantilla"].unique())
        prueba.add(random.choice(pl))
es_prueba = df["plantilla"].isin(prueba)
tr, te = df[~es_prueba], df[es_prueba]
print(f"Entrenamiento: {len(tr)} filas | Prueba: {len(te)} filas (plantillas no vistas)")

def vectorizador():
    return FeatureUnion([
        ("palabras", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                       max_features=6000, sublinear_tf=True)),
    ])

modelos = {
    "regresion_logistica": Pipeline([("tfidf", vectorizador()),
                                     ("clf", LogisticRegression(max_iter=2000, C=8, class_weight="balanced"))]),
    "red_neuronal_mlp": Pipeline([("tfidf", vectorizador()),
                                  ("clf", MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=40,
                                                        learning_rate_init=3e-3, random_state=7))]),
}
metricas = {"n_entrenamiento": len(tr), "n_prueba": len(te), "modelos": {}}
(RAIZ / "models").mkdir(exist_ok=True); (RAIZ / "reports").mkdir(exist_ok=True)
for nombre, m in modelos.items():
    m.fit(tr["texto"], tr["cuenta_puc"])
    pred = m.predict(te["texto"])
    acc, f1 = accuracy_score(te.cuenta_puc, pred), f1_score(te.cuenta_puc, pred, average="macro")
    por_estilo = {e: round(accuracy_score(g.cuenta_puc, pred[g.index.map(te.index.get_loc)]), 3)
                  for e, g in te.groupby("estilo")}
    metricas["modelos"][nombre] = {"exactitud": round(acc, 3), "f1_macro": round(f1, 3),
                                   "exactitud_por_estilo": por_estilo}
    print(f"\n== {nombre}: exactitud {acc:.3f} | F1 macro {f1:.3f}")
    print("   por estilo:", por_estilo)
    (RAIZ / "reports" / f"reporte_{nombre}.txt").write_text(
        classification_report(te.cuenta_puc, pred, zero_division=0), encoding="utf-8")
    # Reentrenar con todos los datos para la app
    m.fit(df["texto"], df["cuenta_puc"])
    joblib.dump(m, RAIZ / "models" / f"{nombre}.joblib", compress=3)
    if nombre == "regresion_logistica":
        etiquetas = sorted(df.cuenta_puc.unique())
        cm = confusion_matrix(te.cuenta_puc, pred, labels=etiquetas)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(len(etiquetas)), etiquetas, rotation=90, fontsize=8)
        ax.set_yticks(range(len(etiquetas)), etiquetas, fontsize=8)
        for i in range(len(etiquetas)):
            for j in range(len(etiquetas)):
                if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                                     color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Cuenta predicha"); ax.set_ylabel("Cuenta real"); ax.set_title("Matriz de confusión (regresión logística)")
        fig.tight_layout(); fig.savefig(RAIZ / "reports" / "matriz_confusion.png", dpi=130); plt.close(fig)

# ---- Red neuronal con embeddings programada desde cero (NumPy) ----
def construir_vocab(textos, min_df=2):
    c = Counter(tk for t in textos for tk in set(tokenizar(t)))
    return {tk: i for i, tk in enumerate(sorted(k for k, v in c.items() if v >= min_df))}

clases = sorted(df.cuenta_puc.unique())
red = RedEmbeddings(construir_vocab(tr["descripcion"]), clases).entrenar(list(tr["descripcion"]), list(tr["cuenta_puc"]))
pred = red.predict(list(te["descripcion"]))
acc, f1 = accuracy_score(te.cuenta_puc, pred), f1_score(te.cuenta_puc, pred, average="macro")
por_estilo = {e: round(accuracy_score(g.cuenta_puc, pred[[te.index.get_loc(i) for i in g.index]]), 3) for e, g in te.groupby("estilo")}
metricas["modelos"]["red_embeddings_numpy"] = {"exactitud": round(acc, 3), "f1_macro": round(f1, 3), "exactitud_por_estilo": por_estilo}
print(f"\n== red_embeddings_numpy: exactitud {acc:.3f} | F1 macro {f1:.3f}\n   por estilo: {por_estilo}")
red_final = RedEmbeddings(construir_vocab(df["descripcion"]), clases).entrenar(list(df["descripcion"]), list(df["cuenta_puc"]))
red_final.guardar(RAIZ / "models" / "red_embeddings_numpy.npz")
metricas["red_embeddings_numpy"] = {"vocabulario": len(red_final.vocab), "parametros": int(red_final.num_parametros()),
                                    "curva_perdida": [round(float(x), 4) for x in red_final.historial]}
mlp = modelos["red_neuronal_mlp"]
metricas["mlp_sklearn"] = {"entradas": int(mlp.named_steps["clf"].coefs_[0].shape[0]),
                           "parametros": int(sum(w.size for w in mlp.named_steps["clf"].coefs_) + sum(b.size for b in mlp.named_steps["clf"].intercepts_)),
                           "curva_perdida": [round(float(x), 4) for x in mlp.named_steps["clf"].loss_curve_]}

# ---- No supervisado: K-Means ----
# Para agrupar se quitan palabras que no dicen qué es la transacción (fechas, medios de pago, conectores)
RUIDO = ("de del la el los las por para pa a al en con y que se le me mes un una su segun "
         "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre "
         "pagado transferencia efectivo cheque tarjeta debito pse nequi daviplata contado monto factura").split()
vec = TfidfVectorizer(ngram_range=(1, 1), min_df=3, sublinear_tf=True, stop_words=RUIDO, token_pattern=r"[a-zñ]{3,}")
X = vec.fit_transform(df["texto"])
svd = TruncatedSVD(n_components=50, random_state=7); Xr = svd.fit_transform(X)
km = KMeans(n_clusters=15, n_init=10, random_state=7).fit(Xr)
ari = adjusted_rand_score(df.cuenta_puc, km.labels_)
pureza = df.assign(g=km.labels_).groupby("g")["cuenta_puc"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df)
metricas["kmeans"] = {"k": 15, "ARI": round(ari, 3), "pureza": round(float(pureza), 3)}
print(f"\n== K-Means: ARI {ari:.3f} | pureza {pureza:.3f}")
coords = TruncatedSVD(n_components=2, random_state=7).fit_transform(X)
pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "grupo": km.labels_, "cuenta_puc": df.cuenta_puc,
              "descripcion": df.descripcion}).to_csv(RAIZ / "data" / "clusters_2d.csv", index=False)
terminos = np.array(vec.get_feature_names_out())
centros = svd.inverse_transform(km.cluster_centers_)
metricas["kmeans"]["terminos_por_grupo"] = {int(g): list(terminos[np.argsort(c)[::-1][:5]]) for g, c in enumerate(centros)}

(RAIZ / "reports" / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nModelos y métricas guardados.")
