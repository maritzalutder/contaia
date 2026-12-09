"""Normalización de texto compartida por el entrenamiento y la app."""
import re, unicodedata

def normalizar(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")   # quita tildes
    s = re.sub(r"\$?\d[\d\.,]*\s*(k|mil|millones)?", " <monto> ", s)  # montos -> token
    s = re.sub(r"\b(fe|fv|fc)-\d+", " <factura> ", s)
    s = re.sub(r"[^a-zñ<>0-9x ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
