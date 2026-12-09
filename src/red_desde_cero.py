"""Red neuronal con embeddings programada desde cero con NumPy (sin frameworks).

Arquitectura (temas de clase: perceptrón, activaciones, pesos y sesgo, gradiente, dropout, embeddings):

    tokens (palabras + subpalabras de 3 letras)
      -> capa de EMBEDDING (cada token es un vector denso de 32 números)
      -> promedio de los vectores (representación de la frase)
      -> capa OCULTA densa de 64 neuronas:  z = x·W1 + b1  ->  ReLU
      -> DROPOUT 30 % (solo durante el entrenamiento)
      -> capa de SALIDA de 15 neuronas:     z = h·W2 + b2  ->  Softmax (probabilidades)

Se entrena con retropropagación (backpropagation) y el optimizador Adam, minimizando la
entropía cruzada.
"""
import json
import numpy as np
from scipy import sparse
from src.texto import normalizar

def tokenizar(texto):
    """Tokenización: palabras + subpalabras (n-gramas de 3 caracteres) para tolerar errores."""
    palabras = normalizar(texto).split()
    subs = [f"#{w[i:i+3]}" for w in palabras if w.isalpha() and len(w) >= 3 for i in range(len(w) - 2)]
    return palabras + subs

class RedEmbeddings:
    def __init__(self, vocab, clases, d=32, oculta=64, semilla=7):
        rng = np.random.default_rng(semilla)
        self.vocab, self.clases_ = vocab, np.array(clases)
        V, C = len(vocab), len(clases)
        self.E = rng.normal(0, 0.1, (V, d))                      # pesos de la capa de embedding
        self.W1 = rng.normal(0, np.sqrt(2 / d), (d, oculta))     # inicialización He (para ReLU)
        self.b1 = np.zeros(oculta)                               # sesgo capa oculta
        self.W2 = rng.normal(0, np.sqrt(1 / oculta), (oculta, C))
        self.b2 = np.zeros(C)
        self.historial = []

    # ---------- representación ----------
    def bolsa(self, textos):
        """Matriz dispersa n x V: cada fila promedia los tokens conocidos de la frase."""
        filas, cols = [], []
        for i, t in enumerate(textos):
            idx = [self.vocab[tk] for tk in tokenizar(t) if tk in self.vocab]
            filas += [i] * len(idx); cols += idx
        X = sparse.csr_matrix((np.ones(len(cols)), (filas, cols)), shape=(len(textos), len(self.vocab)))
        n = np.asarray(X.sum(1)).ravel(); n[n == 0] = 1
        return sparse.diags(1 / n) @ X

    @staticmethod
    def softmax(z):
        z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

    def adelante(self, X, p_drop=0.0, rng=None):
        h0 = X @ self.E                                  # embedding promedio (vector denso)
        z1 = h0 @ self.W1 + self.b1
        h1 = np.maximum(0, z1)                           # ReLU
        mascara = None
        if p_drop:
            mascara = (rng.random(h1.shape) > p_drop) / (1 - p_drop)   # dropout invertido
            h1 = h1 * mascara
        return h0, z1, h1, mascara, self.softmax(h1 @ self.W2 + self.b2)

    def predict_proba(self, textos):
        return self.adelante(self.bolsa(textos))[-1]

    def predict(self, textos):
        return self.clases_[self.predict_proba(textos).argmax(1)]

    # ---------- entrenamiento ----------
    def entrenar(self, textos, y, epocas=40, lote=64, lr=0.01, p_drop=0.3, l2=1e-4, semilla=7):
        rng = np.random.default_rng(semilla)
        idx_clase = {c: i for i, c in enumerate(self.clases_)}
        Y = np.eye(len(self.clases_))[[idx_clase[v] for v in y]]
        X = self.bolsa(textos)
        params = ["E", "W1", "b1", "W2", "b2"]
        m = {p: np.zeros_like(getattr(self, p)) for p in params}
        v = {p: np.zeros_like(getattr(self, p)) for p in params}
        paso = 0
        for ep in range(epocas):
            orden = rng.permutation(X.shape[0]); perdida = 0.0
            for ini in range(0, len(orden), lote):
                b = orden[ini:ini + lote]; Xb, Yb = X[b], Y[b]
                h0, z1, h1, mask, P = self.adelante(Xb, p_drop, rng)
                perdida += -np.sum(Yb * np.log(P + 1e-12))
                # Retropropagación (regla de la cadena)
                dz2 = (P - Yb) / len(b)
                g = {"W2": h1.T @ dz2 + l2 * self.W2, "b2": dz2.sum(0)}
                dh1 = dz2 @ self.W2.T
                if mask is not None: dh1 = dh1 * mask
                dz1 = dh1 * (z1 > 0)                           # derivada de ReLU
                g["W1"] = h0.T @ dz1 + l2 * self.W1; g["b1"] = dz1.sum(0)
                g["E"] = np.asarray(Xb.T @ (dz1 @ self.W1.T))
                # Optimizador Adam (descenso de gradiente con momento adaptativo)
                paso += 1
                for p in params:
                    m[p] = 0.9 * m[p] + 0.1 * g[p]; v[p] = 0.999 * v[p] + 0.001 * g[p] ** 2
                    mh, vh = m[p] / (1 - 0.9 ** paso), v[p] / (1 - 0.999 ** paso)
                    setattr(self, p, getattr(self, p) - lr * mh / (np.sqrt(vh) + 1e-8))
            self.historial.append(perdida / X.shape[0])
        return self

    # ---------- guardar / cargar ----------
    def guardar(self, ruta):
        np.savez_compressed(ruta, E=self.E, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
                            clases=self.clases_, historial=np.array(self.historial),
                            vocab=np.array(json.dumps(self.vocab, ensure_ascii=False)))

    @classmethod
    def cargar(cls, ruta):
        z = np.load(ruta, allow_pickle=False)
        red = cls.__new__(cls)
        red.vocab = json.loads(str(z["vocab"])); red.clases_ = z["clases"]
        for p in ["E", "W1", "b1", "W2", "b2"]: setattr(red, p, z[p])
        red.historial = list(z["historial"])
        return red

    def num_parametros(self):
        return sum(getattr(self, p).size for p in ["E", "W1", "b1", "W2", "b2"])
