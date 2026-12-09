"""Herramienta determinística: liquida una factura con descuento, IVA y retención."""
from dataclasses import dataclass, asdict

@dataclass
class Liquidacion:
    subtotal: int; descuento: int; base: int; iva: int; total: int; retencion: int; neto: int

def redondear(x): return int(x + 0.5)

def liquidar(cantidad, precio, desc_comercial=0.0, tarifa_iva=0.19, tarifa_ret=0.0,
             base_minima_ret=1_414_098):
    subtotal = redondear(cantidad * precio)
    descuento = redondear(subtotal * desc_comercial)
    base = subtotal - descuento                    # art. 454 ET: el descuento comercial no integra la base
    iva = redondear(base * tarifa_iva)
    retencion = redondear(base * tarifa_ret) if base >= base_minima_ret else 0
    total = base + iva
    return Liquidacion(subtotal, descuento, base, iva, total, retencion, total - retencion)

def tarifa_retencion(comprador_agente: bool, vendedor_simple: bool, vendedor_declarante: bool):
    if not comprador_agente or vendedor_simple:
        return 0.0
    return 0.025 if vendedor_declarante else 0.035
