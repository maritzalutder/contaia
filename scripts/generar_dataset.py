"""Genera el dataset sintético de transacciones contables etiquetadas con cuentas del PUC.

Cada fila es la descripción libre de una transacción (como la escribiría un comerciante
en su cuaderno o en un software contable) y la cuenta PUC principal que la clasifica.
También se guarda el "estilo" de redacción para poder medir sesgos del modelo.

Uso:  python scripts/generar_dataset.py
"""
import random, re, unicodedata
from pathlib import Path
import pandas as pd

SEED = 2026
random.seed(SEED)
OUT = Path(__file__).resolve().parents[1] / "data"

CUENTAS = {
    "1435": "Mercancías no fabricadas por la empresa",
    "1524": "Equipo de oficina",
    "1528": "Equipo de computación y comunicación",
    "4135": "Comercio al por mayor y al por menor (ventas)",
    "4175": "Devoluciones en ventas",
    "4210": "Ingresos financieros",
    "5105": "Gastos de personal",
    "5110": "Honorarios",
    "5115": "Impuestos",
    "5120": "Arrendamientos",
    "5130": "Seguros",
    "5135": "Servicios",
    "5145": "Mantenimiento y reparaciones",
    "5195": "Gastos diversos",
    "5305": "Gastos financieros",
}

PROV = ["Distribuidora Cóndor", "Mayorista Faro", "Comercializadora Andina", "Importadora Rueda",
        "Suministros El Prado", "Almacén Llanogrande", "Ferretería Titán", "Papelería Galeón",
        "Tecnología Atlas", "Grupo Sabana", "Proveedor Ruiz e Hijos", "Textiles Montaña"]
CLIENTES = ["cliente Sofía Lara", "Tienda La Esquina", "Supertiendas Oriente", "don Héctor",
            "Panadería Trigal", "Colegio San Martín", "Ferretería Doña Inés", "cliente mostrador"]
PROD = ["cables HDMI", "teclados", "cajas de colores", "resmas de papel", "ollas arroceras",
        "termos", "cobijas", "galones de pintura", "audífonos", "cuadernos", "tenis", "bolsos",
        "sillas plásticas", "lámparas LED", "café molido", "juegos de mesa", "cargadores"]
MES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
       "septiembre", "octubre", "noviembre", "diciembre"]

def monto():
    v = random.choice([random.randint(5, 99) * 10_000, random.randint(1, 60) * 100_000,
                       random.randint(10, 999) * 1_000])
    estilos = [f"${v:,.0f}".replace(",", "."), f"{v:,.0f}".replace(",", "."),
               f"{v//1000}k", f"{v/1e6:.1f} millones".replace(".", ",") if v >= 1_000_000 else f"{v//1000} mil"]
    return random.choice(estilos)

def r(lst): return random.choice(lst)

# Plantillas por cuenta: (formal, informal). {p}=proveedor {c}=cliente {x}=producto {m}=monto {mes}=mes
T = {
 "1435": (["Compra de {x} a {p} según factura de venta", "Adquisición de mercancía ({x}) a crédito con {p}",
           "Compra de inventario: {x} por {m}", "Factura de compra de {x} para la venta, proveedor {p}",
           "Ingreso de mercancía al almacén: {x}"],
          ["compre {x} pa vender", "surtido de {x} donde {p}", "mercancia nueva {x} {m}",
           "pedido de {x} a {p} fiado", "llegaron los {x} del proveedor"]),
 "1524": (["Compra de escritorio para la oficina", "Adquisición de archivador metálico",
           "Compra de sillas ergonómicas para administración", "Compra de mueble de recepción por {m}",
           "Adquisición de estantería para la oficina"],
          ["compre escritorio pa la ofi", "silla nueva pa la caja", "archivador pa los papeles",
           "mueble de la oficina {m}", "estante pa la ofi"]),
 "1528": (["Compra de computador portátil para contabilidad", "Adquisición de impresora multifuncional",
           "Compra de celular corporativo", "Compra de servidor y router para la red", "Compra de monitor para la caja registradora"],
          ["compre compu nuevo", "impresora pa la tienda {m}", "celular pa los pedidos", "router del internet nuevo",
           "pantalla pa la caja"]),
 "4135": (["Venta de {x} a {c} según factura electrónica", "Venta de mercancía de contado: {x}",
           "Factura de venta a crédito de {x} a {c}", "Ingreso por venta de {x} por {m}", "Venta al por mayor de {x}"],
          ["vendi {x} a {c}", "venta del dia {m}", "se vendieron {x}", "le fie {x} a {c}", "plata de las ventas de hoy {m}"]),
 "4175": (["Devolución de {x} por parte de {c}, nota crédito", "Nota crédito por devolución en ventas de {x}",
           "El cliente {c} devuelve {x} defectuosos", "Reintegro a {c} por mercancía devuelta", "Devolución en ventas de {x} por {m}"],
          ["{c} devolvio los {x}", "me devolvieron {x} malos", "devolucion de un cliente {x}",
           "le recibi de vuelta los {x} a {c}", "nota credito al cliente"]),
 "4210": (["Rendimientos financieros de la cuenta de ahorros", "Intereses ganados en CDT", "Abono de intereses por inversión temporal",
           "Rendimientos de la fiducia del mes de {mes}", "Descuento por pronto pago obtenido de {p}"],
          ["intereses que dio el banco", "lo que rento el cdt", "rendimientos de la cuenta {m}", "ganancia del cdt", "descuentico por pagar rapido a {p}"]),
 "5105": (["Pago de nómina de {mes}", "Liquidación de prestaciones sociales del vendedor", "Pago de aportes a seguridad social",
           "Pago de prima de servicios de junio", "Auxilio de transporte de los empleados"],
          ["pague la nomina", "sueldo de la muchacha de la tienda", "pago a los empleados {m}", "prima de los trabajadores",
           "pila de seguridad social"]),
 "5110": (["Honorarios del contador público de {mes}", "Pago de asesoría jurídica", "Honorarios por revisoría fiscal",
           "Pago a consultor por asesoría tributaria", "Honorarios por diseño de la página web"],
          ["le pague al contador", "pago al abogado {m}", "asesoria del contador", "plata del revisor fiscal", "pago al que hizo la pagina"]),
 "5115": (["Pago del impuesto de industria y comercio", "Pago de impuesto predial del local", "Impuesto vehicular de la camioneta de reparto",
           "Pago de ICA del bimestre", "Pago de impuesto de timbre"],
          ["pague el ica", "predial del local {m}", "impuesto del carro", "pago de impuestos municipales", "industria y comercio"]),
 "5120": (["Pago de arriendo del local comercial de {mes}", "Canon de arrendamiento de la bodega", "Arrendamiento de oficina",
           "Pago del alquiler del parqueadero", "Arriendo de la bodega por {m}"],
          ["pague el arriendo", "arriendo del local {m}", "alquiler de la bodega", "pago al dueño del local", "arriendo del mes de {mes}"]),
 "5130": (["Pago de póliza de seguro contra incendio", "Seguro todo riesgo del vehículo", "Renovación de póliza de responsabilidad civil",
           "Pago del SOAT de la moto de domicilios", "Póliza de seguro de la mercancía"],
          ["pague el seguro", "soat de la moto", "poliza del local {m}", "seguro del carro", "renove la poliza"]),
 "5135": (["Pago de energía eléctrica de {mes}", "Pago del servicio de acueducto y alcantarillado", "Factura de internet y telefonía",
           "Servicio de vigilancia del local", "Pago de servicio de aseo y transporte de basuras"],
          ["pague la luz", "recibo del agua {m}", "factura del internet", "pago del celador", "recibo de la luz de {mes}"]),
 "5145": (["Mantenimiento preventivo del computador", "Reparación del aire acondicionado", "Mantenimiento de la camioneta de reparto",
           "Arreglo de la puerta del local", "Reparación de la impresora por {m}"],
          ["arreglo de la nevera", "le pague al tecnico del compu", "arreglaron la puerta", "mantenimiento de la moto {m}", "reparacion de la impresora"]),
 "5195": (["Compra de útiles de papelería para la oficina", "Elementos de aseo y cafetería", "Fotocopias y autenticaciones",
           "Compra de bolsas y empaques para despachos", "Gastos de taxis y buses"],
          ["compre cafe y azucar pa la ofi", "fotocopias {m}", "bolsas pa empacar", "taxi pa llevar papeles", "jabon y escobas"]),
 "5305": (["Comisiones bancarias del mes de {mes}", "Gravamen a los movimientos financieros (4x1000)", "Intereses del préstamo bancario",
           "Cuota de manejo de la tarjeta de crédito", "Descuento por pronto pago concedido a {c}"],
          ["comision del banco", "el 4x1000", "intereses del prestamo {m}", "cuota de manejo de la tarjeta", "descuento que le di a {c} por pagar rapido"]),
}

def sin_tildes(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

def errores(s):
    """Introduce errores ortográficos típicos (omitir tildes, letras cambiadas)."""
    s = sin_tildes(s)
    for a, b in [("v", "b"), ("s", "z"), ("ll", "y"), ("ción", "cion"), ("h", "")]:
        if random.random() < 0.35:
            s = s.replace(a, b, 1)
    return s

PAGO_F = ["pagado por transferencia", "en efectivo", "con cheque", "con tarjeta débito", "por PSE"]
PAGO_I = ["por nequi", "en efectivo", "por daviplata", "con transferencia", "de contado"]

def render(t, informal=False):
    s = t.format(p=r(PROV), c=r(CLIENTES), x=r(PROD), m=monto(), mes=r(MES))
    extras = []
    if random.random() < 0.45:
        extras.append(r(PAGO_I if informal else PAGO_F))
    if random.random() < 0.40:
        extras.append(f"{random.randint(1, 28)} de {r(MES)}" if informal else f"el {random.randint(1, 28)} de {r(MES)}")
    if not informal and random.random() < 0.35:
        extras.append(f"factura {r(['FE', 'FV', 'FC'])}-{random.randint(100, 9999)}")
    if random.random() < 0.30 and "$" not in s and "mil" not in s:
        extras.append(f"por {monto()}")
    random.shuffle(extras)
    return (s + (", " if not informal else " ") + " ".join(extras)) if extras else s

def main():
    filas = []
    # Proporciones de estilo: el lenguaje formal domina (como en datos contables reales);
    # el informal y con errores es minoría -> fuente de sesgo que se mide en reports/.
    for cuenta, (formal, informal) in T.items():
        for _ in range(140):
            i = random.randrange(len(formal))
            filas.append((render(formal[i]), cuenta, "formal", f"{cuenta}-F{i}"))
        for _ in range(30):
            i = random.randrange(len(informal))
            filas.append((render(informal[i], True), cuenta, "informal", f"{cuenta}-I{i}"))
        for _ in range(15):
            i = random.randrange(len(informal))
            filas.append((errores(render(informal[i], True)), cuenta, "con_errores", f"{cuenta}-I{i}"))
        for _ in range(15):
            i = random.randrange(len(formal))
            filas.append((" ".join(render(formal[i]).split()[:3]), cuenta, "corto", f"{cuenta}-F{i}"))
    df = pd.DataFrame(filas, columns=["descripcion", "cuenta_puc", "estilo", "plantilla"])
    # Depuración: espacios, duplicados exactos, vacíos
    df["descripcion"] = df["descripcion"].str.replace(r"\s+", " ", regex=True).str.strip()
    antes = len(df)
    df = df[df["descripcion"].str.len() > 3].drop_duplicates(subset=["descripcion", "cuenta_puc"])
    # Una misma descripción con dos cuentas distintas es ambigua: se elimina
    amb = df.groupby("descripcion")["cuenta_puc"].nunique()
    df = df[~df["descripcion"].isin(amb[amb > 1].index)]
    df["nombre_cuenta"] = df["cuenta_puc"].map(CUENTAS)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "transacciones.csv", index=False, encoding="utf-8")
    print(f"Filas generadas: {antes} -> depuradas: {len(df)}")
    print(df["estilo"].value_counts().to_string())

if __name__ == "__main__":
    main()
