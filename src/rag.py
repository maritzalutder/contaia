"""Pipeline RAG: recuperación (TF-IDF + similitud coseno) y generación con Gemini."""
import json
from dataclasses import dataclass
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.texto import normalizar

CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus_tributario.jsonl"
MODELOS_GEMINI = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-2.5-flash"]

INSTRUCCION = (
    "Eres ContaIA, un asistente académico de contabilidad y tributación colombiana. "
    "Responde en español, de forma clara y breve, usando SOLO la información de los fragmentos "
    "que te doy. Cita la fuente entre corchetes, por ejemplo [ET art. 454]. Si los fragmentos "
    "no alcanzan para responder, dilo con honestidad y sugiere consultar la norma oficial o a un "
    "contador público. No inventes artículos, tarifas ni cifras. Si te piden un cálculo, muestra "
    "la operación paso a paso."
)

@dataclass
class Fragmento:
    id: int; fuente: str; titulo: str; texto: str; referencia: str; puntaje: float = 0.0

class Recuperador:
    def __init__(self, ruta=CORPUS):
        self.docs = [Fragmento(**json.loads(l)) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
        textos = [normalizar(f"{d.titulo} {d.titulo} {d.fuente} {d.texto}") for d in self.docs]
        # Búsqueda híbrida: n-gramas de caracteres (tolera errores) + palabras (precisión)
        self.vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.vec_p = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.Mc, self.Mp = self.vec_c.fit_transform(textos), self.vec_p.fit_transform(textos)

    def buscar(self, pregunta, k=4):
        q = normalizar(pregunta)
        sims = 0.5 * cosine_similarity(self.vec_c.transform([q]), self.Mc).ravel() \
             + 0.5 * cosine_similarity(self.vec_p.transform([q]), self.Mp).ravel()
        orden = sims.argsort()[::-1][:k]
        return [Fragmento(**{**self.docs[i].__dict__, "puntaje": float(sims[i])}) for i in orden]

def construir_prompt(pregunta, fragmentos):
    ctx = "\n\n".join(f"[{f.fuente}] {f.titulo}: {f.texto}" for f in fragmentos)
    return f"FRAGMENTOS RECUPERADOS:\n{ctx}\n\nPREGUNTA DEL USUARIO: {pregunta}\n\nRESPUESTA:"

@dataclass
class Parametros:
    """Parámetros de la IA generativa vistos en clase."""
    temperatura: float = 0.2   # baja = respuestas precisas (normas, cálculos); alta = creativas
    top_p: float = 0.9         # núcleo de probabilidad acumulada de donde se escoge el siguiente token
    top_k: int = 40            # solo se consideran los k tokens más probables
    max_tokens: int = 700      # límite de tokens de salida (controla extensión y costo)

def generar(pregunta, fragmentos, api_key, modelo=None, params: Parametros = Parametros()):
    """Gemini en la nube. Devuelve (respuesta, modelo_usado, uso_de_tokens)."""
    from google import genai
    from google.genai import types
    cliente = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(system_instruction=INSTRUCCION, temperature=params.temperatura,
                                      top_p=params.top_p, top_k=params.top_k, max_output_tokens=params.max_tokens)
    ultimo_error = None
    for m in ([modelo] if modelo else []) + MODELOS_GEMINI:
        try:
            r = cliente.models.generate_content(model=m, contents=construir_prompt(pregunta, fragmentos), config=cfg)
            if r.text:
                u = r.usage_metadata
                uso = {"entrada": getattr(u, "prompt_token_count", None), "salida": getattr(u, "candidates_token_count", None),
                       "total": getattr(u, "total_token_count", None)} if u else {}
                return r.text, m, uso
        except Exception as e:  # modelo no disponible, cuota agotada, etc.
            ultimo_error = e
    raise RuntimeError(f"No fue posible obtener respuesta de Gemini: {ultimo_error}")

def generar_local(pregunta, fragmentos, modelo="llama3.2", url="http://localhost:11434", params: Parametros = Parametros()):
    """Modelo local con Ollama (solo cuando la app corre en el propio computador)."""
    import requests
    r = requests.post(f"{url}/api/chat", timeout=180, json={
        "model": modelo, "stream": False,
        "messages": [{"role": "system", "content": INSTRUCCION},
                     {"role": "user", "content": construir_prompt(pregunta, fragmentos)}],
        "options": {"temperature": params.temperatura, "top_p": params.top_p, "top_k": params.top_k,
                    "num_predict": params.max_tokens}})
    r.raise_for_status(); d = r.json()
    uso = {"entrada": d.get("prompt_eval_count"), "salida": d.get("eval_count")}
    uso["total"] = (uso["entrada"] or 0) + (uso["salida"] or 0)
    return d["message"]["content"], f"{modelo} (Ollama local)", uso
