"""Cálculos de NextCapital: del Excel de la empresa a los 16 indicadores del modelo.

Las fórmulas son las mismas del cuaderno de datos (panel_flujo) y del EDA, para que
la app y el modelo hablen el mismo idioma. Este archivo no usa Streamlit: se puede probar solo.
"""

import io
import re
import unicodedata

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

TOPE_MESES = 120          # sin quema de caja, la caja dura «10 años» (tope del panel)
UMBRAL_MESES = 3          # caja crítica: menos de 3 meses de caja

# Los 16 indicadores, en el orden en que los vio el modelo
PISTAS = ["meses_caja", "flujo_op_negativo", "variacion_caja_pct", "flujo_op_sobre_caja_final",
          "financiacion_sobre_operacion", "calidad_ganancia", "tiene_servicio_deuda",
          "meses_caja_m1", "meses_caja_m2", "vol_flujo_op", "anios_flujo_neg_3",
          "tendencia_flujo_op", "cambio_meses_caja", "reporta_inversion",
          "reporta_financiacion", "tiene_cobertura_servicio_deuda"]

# Mediana del entrenamiento: con ella se rellenan las razones que no se pueden calcular
# (por ejemplo, dividir entre una caja inicial de cero), igual que en el EDA.
MEDIANAS = {"variacion_caja_pct": 0.0492, "flujo_op_sobre_caja_final": 0.4251,
            "financiacion_sobre_operacion": 0.0, "calidad_ganancia": 0.6284}

# Filas de la plantilla de Excel: (clave, texto que ve la persona, ¿obligatoria?)
FILAS = [
    ("efectivo_inicial", "Efectivo al inicio del año", True),
    ("efectivo_final", "Efectivo al final del año", True),
    ("flujo_operacion", "Flujo de efectivo de operación", True),
    ("flujo_inversion", "Flujo de efectivo de inversión", False),
    ("flujo_financiacion", "Flujo de efectivo de financiación", False),
    ("ganancia", "Utilidad (o pérdida) neta del año", False),
    ("reembolsos", "Pago de préstamos (capital)", False),
    ("intereses", "Intereses pagados", False),
]
# Palabras (sin tildes) con las que se reconoce cada fila aunque la persona cambie el texto
CLAVES = [
    ("efectivo_inicial", ["efectivo al inicio", "efectivo inicial", "al principio", "saldo inicial"]),
    ("efectivo_final", ["efectivo al final", "efectivo final", "saldo final"]),
    ("flujo_operacion", ["operacion"]),
    ("flujo_inversion", ["inversion"]),
    ("flujo_financiacion", ["financiacion", "financiamiento"]),
    ("ganancia", ["utilidad", "ganancia", "resultado neto"]),
    ("reembolsos", ["reembolso", "pago de prestamo", "amortizacion"]),
    ("intereses", ["interes"]),
]


def _sin_tildes(texto):
    t = unicodedata.normalize("NFD", str(texto))
    return "".join(c for c in t if unicodedata.category(c) != "Mn").lower().strip()


def _numero(v):
    """Celda -> número, o None si está vacía o no es un número."""
    if v is None:
        return None
    if isinstance(v, (int, float, np.number)):
        return None if (isinstance(v, float) and np.isnan(v)) else float(v)
    t = str(v).strip().replace("S/", "").replace(" ", "")
    if t in ("", "-", "—"):
        return None
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").replace(",", "")
    try:
        x = float(t)
    except ValueError:
        return None
    return -x if neg else x


# ---------------------------------------------------------------------------
# Plantilla y lectura del Excel
# ---------------------------------------------------------------------------
EJEMPLOS_EXCEL = {
    "empresa_sana": {
        "anios": [2022, 2023, 2024],
        "efectivo_inicial": [30000, 52000, 80000], "efectivo_final": [52000, 80000, 108000],
        "flujo_operacion": [40000, 55000, 62000], "flujo_inversion": [-15000, -20000, -25000],
        "flujo_financiacion": [-3000, -7000, -9000], "ganancia": [28000, 39000, 45000],
        "reembolsos": [8000, 6000, 6000], "intereses": [1500, 1200, 900],
    },
    "empresa_en_riesgo": {
        "anios": [2022, 2023, 2024],
        "efectivo_inicial": [40000, 25000, 8000], "efectivo_final": [25000, 8000, 3000],
        "flujo_operacion": [-12000, -20000, -15000], "flujo_inversion": [-5000, -2000, 0],
        "flujo_financiacion": [2000, 5000, 10000], "ganancia": [-8000, -15000, -11000],
        "reembolsos": [3000, 2500, 2000], "intereses": [1800, 1500, 1400],
    },
}


def plantilla_excel(ejemplo=None):
    """Excel descargable. Sin ejemplo: vacío. Con ejemplo: una empresa de muestra."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Datos"
    azul = PatternFill("solid", fgColor="0A1F44")
    mist = PatternFill("solid", fgColor="EDF2FA")
    entrada = PatternFill("solid", fgColor="FFF8DC")
    borde = Border(*(Side(style="thin", color="BDD0EA"),) * 4)
    datos = EJEMPLOS_EXCEL.get(ejemplo)

    ws["A1"] = "Concepto (montos en soles)"
    anios = datos["anios"] if datos else ["Año t-2", "Año t-1", "Año t"]
    for j, a in enumerate(anios):
        ws.cell(row=1, column=2 + j, value=a)
    for c in range(1, 5):
        ws.cell(row=1, column=c).fill = azul
        ws.cell(row=1, column=c).font = Font(bold=True, color="FFFFFF")
        ws.cell(row=1, column=c).alignment = Alignment(horizontal="center")
    for i, (clave, texto, obligatoria) in enumerate(FILAS, start=2):
        ws.cell(row=i, column=1, value=texto + ("" if obligatoria else " (opcional)")).fill = mist
        for j in range(3):
            c = ws.cell(row=i, column=2 + j, value=datos[clave][j] if datos else None)
            c.fill = entrada
            c.number_format = '#,##0;[Red]-#,##0'
            c.border = borde
        ws.cell(row=i, column=1).border = borde
    ws.column_dimensions["A"].width = 44
    for col in "BCD":
        ws.column_dimensions[col].width = 16
    ws["A11"] = "Cómo llenarlo"
    ws["A11"].font = Font(bold=True)
    notas = [
        "1. Escriba los 3 últimos años seguidos, del más antiguo al más reciente (en la fila 1 puede poner el año).",
        "2. Llene las celdas amarillas, todo en soles. Los egresos y las pérdidas van con signo menos.",
        "3. Son obligatorios: efectivo al inicio, efectivo al final y flujo de operación. El resto es opcional.",
        "4. Todo sale del Estado de Flujo de Efectivo anual (método indirecto) de la empresa.",
        "5. Guarde el archivo y súbalo en la aplicación.",
    ]
    for k, n in enumerate(notas):
        ws.cell(row=12 + k, column=1, value=n)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def leer_excel(archivo):
    """Archivo subido -> dict con 'anios' y las 8 filas (listas de 3 valores, None si falta)."""
    wb = load_workbook(archivo, data_only=True)
    ws = wb["Datos"] if "Datos" in wb.sheetnames else wb.worksheets[0]
    filas = list(ws.iter_rows(values_only=True))
    if not filas:
        raise ValueError("El archivo está vacío.")

    encabezado = filas[0]
    cols = [j for j in range(1, len(encabezado)) if encabezado[j] is not None]
    # Si el encabezado no tiene años, se usan las 3 primeras columnas de datos
    if not cols:
        cols = [1, 2, 3]
    cols = cols[-3:] if len(cols) > 3 else cols
    if len(cols) != 3:
        raise ValueError("Se necesitan exactamente 3 columnas de años (t-2, t-1 y t).")

    anios = []
    for j in cols:
        v = _numero(encabezado[j]) if j < len(encabezado) else None
        anios.append(int(v) if v is not None and 1990 <= v <= 2100 else None)
    if all(a is not None for a in anios):
        orden = sorted(range(3), key=lambda k: anios[k])
        cols = [cols[k] for k in orden]
        anios = [anios[k] for k in orden]

    out = {"anios": anios}
    for fila in filas[1:]:
        if not fila or fila[0] is None:
            continue
        txt = _sin_tildes(fila[0])
        for clave, palabras in CLAVES:
            if clave in out:
                continue
            if any(p in txt for p in palabras):
                out[clave] = [_numero(fila[j]) if j < len(fila) else None for j in cols]
                break
    faltan = [t for (k, t, ob) in FILAS if ob and k not in out]
    if faltan:
        raise ValueError("No encuentro estas filas obligatorias: " + ", ".join(faltan) +
                         ". Use la plantilla de la aplicación.")
    for k, _, _ in FILAS:
        out.setdefault(k, [None, None, None])
    return out


# ---------------------------------------------------------------------------
# Revisión de los datos
# ---------------------------------------------------------------------------
def revisar(d):
    """Devuelve (errores, avisos). Con errores no se calcula."""
    errores, avisos = [], []
    for k, texto, ob in FILAS:
        if ob and any(v is None for v in d[k]):
            errores.append(f"Falta un dato en «{texto}». Son obligatorios los 3 años.")
    a = d["anios"]
    if all(x is not None for x in a) and not (a[1] == a[0] + 1 and a[2] == a[1] + 1):
        errores.append("Los 3 años deben ser seguidos (por ejemplo 2022, 2023, 2024).")
    if errores:
        return errores, avisos
    for j in range(3):
        if d["efectivo_inicial"][j] < 0 or d["efectivo_final"][j] < 0:
            errores.append("El efectivo no puede ser negativo. Revise las filas de efectivo.")
            break
    if errores:
        return errores, avisos
    for j in range(3):
        inv, fin = d["flujo_inversion"][j], d["flujo_financiacion"][j]
        if inv is not None and fin is not None:
            esperado = d["efectivo_inicial"][j] + d["flujo_operacion"][j] + inv + fin
            escala = max(abs(d["efectivo_inicial"][j]), abs(d["efectivo_final"][j]), 1.0)
            if abs(esperado - d["efectivo_final"][j]) > max(1.0, 0.02 * escala):
                avisos.append(f"El año {j + 1} no cuadra: inicio + operación + inversión + financiación "
                              f"= {esperado:,.0f}, pero el efectivo final es {d['efectivo_final'][j]:,.0f}. "
                              "Puede haber diferencia por tipo de cambio. Revise los montos.")
    for j in (1, 2):
        if abs(d["efectivo_inicial"][j] - d["efectivo_final"][j - 1]) > max(1.0, 0.02 * max(d["efectivo_final"][j - 1], 1.0)):
            avisos.append(f"El efectivo al inicio del año {j + 1} no es igual al efectivo final del año {j}.")
    return errores, avisos


# ---------------------------------------------------------------------------
# De montos a indicadores (misma lógica del panel y del EDA)
# ---------------------------------------------------------------------------
def _meses_caja(efectivo_final, flujo_op):
    quema = -flujo_op / 12.0 if flujo_op < 0 else 0.0
    meses = efectivo_final / quema if quema > 0 else TOPE_MESES
    meses = float(np.clip(meses, 0, TOPE_MESES))
    return 0.0 if efectivo_final < 1 else meses


def _div(a, b):
    return a / b if b not in (0, 0.0) else np.nan


def calcular_indicadores(d):
    """d: dict de leer_excel (3 años: posición 0 = t-2, 1 = t-1, 2 = t). Devuelve (16 indicadores, extras)."""
    op = [float(v) for v in d["flujo_operacion"]]
    ini = [float(v) for v in d["efectivo_inicial"]]
    fin_c = [float(v) for v in d["efectivo_final"]]
    meses = [_meses_caja(fin_c[j], op[j]) for j in range(3)]

    inv, fin = d["flujo_inversion"][2], d["flujo_financiacion"][2]
    reporta_inv = int(inv is not None)
    reporta_fin = int(fin is not None)
    inv = 0.0 if inv is None else float(inv)
    fin = 0.0 if fin is None else float(fin)
    gan = d["ganancia"][2]
    reemb = abs(d["reembolsos"][2] or 0.0)
    inter = abs(d["intereses"][2] or 0.0)
    servicio = reemb + inter

    t = 2
    v = {
        "meses_caja": meses[t],
        "flujo_op_negativo": int(op[t] < 0),
        "variacion_caja_pct": _div(fin_c[t] - ini[t], ini[t]),
        "flujo_op_sobre_caja_final": _div(op[t], fin_c[t]),
        "financiacion_sobre_operacion": _div(fin, abs(op[t])),
        "calidad_ganancia": _div(op[t], abs(gan)) if gan is not None else np.nan,
        "tiene_servicio_deuda": int(servicio > 0),
        "meses_caja_m1": meses[1],
        "meses_caja_m2": meses[0],
    }
    ops = np.array([op[2], op[1], op[0]])
    v["vol_flujo_op"] = float(ops.std(ddof=0) / (np.abs(ops).mean() + 1.0))
    v["anios_flujo_neg_3"] = int((ops < 0).sum())
    v["tendencia_flujo_op"] = float((op[2] - op[1]) / (abs(op[2]) + abs(op[1]) + 1.0))
    v["cambio_meses_caja"] = meses[2] - meses[1]
    v["reporta_inversion"] = reporta_inv
    v["reporta_financiacion"] = reporta_fin
    v["tiene_cobertura_servicio_deuda"] = int(servicio > 0)

    # lo que no se puede calcular se rellena con la mediana del entrenamiento
    rellenados = []
    for k, med in MEDIANAS.items():
        if isinstance(v[k], float) and np.isnan(v[k]):
            v[k] = med
            rellenados.append(k)
    v = {k: (float(x) if not isinstance(x, int) else x) for k, x in v.items()}
    extras = {"servicio_deuda": servicio, "flujo_operacion_t": op[2], "efectivo_final_t": fin_c[2],
              "rellenados": rellenados, "meses": meses, "flujo_op": op}
    return {k: v[k] for k in PISTAS}, extras


def monto_maximo(flujo_op_anual, servicio_deuda_anual, tasa_mensual_pct, plazo_meses, dscr=1.25):
    """Regla de cobertura de deuda: (flujo operativo ÷ DSCR − deuda actual) → cuota → monto."""
    cuota = (flujo_op_anual / dscr - servicio_deuda_anual) / 12.0
    if cuota <= 0:
        return 0.0, 0.0
    i = tasa_mensual_pct / 100.0
    monto = cuota * (1 - (1 + i) ** -plazo_meses) / i
    return float(cuota), float(monto)


# ---------------------------------------------------------------------------
# Explicación: cuánto pesó cada grupo de indicadores en la predicción
# ---------------------------------------------------------------------------
# Valores de una empresa «típica sana» (mediana de las empresas que NO llegaron a caja crítica)
REFERENCIA = {"meses_caja": 120.0, "flujo_op_negativo": 0, "variacion_caja_pct": 0.051,
              "flujo_op_sobre_caja_final": 0.4314, "financiacion_sobre_operacion": 0.0,
              "calidad_ganancia": 0.6722, "tiene_servicio_deuda": 0, "meses_caja_m1": 120.0,
              "meses_caja_m2": 120.0, "vol_flujo_op": 0.9513, "anios_flujo_neg_3": 1,
              "tendencia_flujo_op": 0.0631, "cambio_meses_caja": 0.0, "reporta_inversion": 1,
              "reporta_financiacion": 1, "tiene_cobertura_servicio_deuda": 0}

GRUPOS = {
    "Colchón de caja": ["meses_caja", "meses_caja_m1", "meses_caja_m2", "cambio_meses_caja"],
    "Flujo de operación": ["flujo_op_negativo", "anios_flujo_neg_3", "tendencia_flujo_op",
                           "vol_flujo_op", "flujo_op_sobre_caja_final", "calidad_ganancia"],
    "Cambio de la caja": ["variacion_caja_pct"],
    "Deuda y financiación": ["tiene_servicio_deuda", "tiene_cobertura_servicio_deuda",
                             "financiacion_sobre_operacion", "reporta_financiacion", "reporta_inversion"],
}


def peso_por_grupo(valores, predecir):
    """Para cada grupo: cuánto cambia la probabilidad si ese grupo fuera el de una empresa típica sana.
    Positivo = ese grupo sube el riesgo de esta empresa. Es una explicación, no una causa."""
    p = predecir(valores)
    pesos = {}
    for nombre, cols in GRUPOS.items():
        alt = dict(valores)
        for c in cols:
            alt[c] = REFERENCIA[c]
        pesos[nombre] = p - predecir(alt)
    return pesos


def monto_por_plazo(flujo_op_anual, servicio_deuda_anual, tasa_mensual_pct, plazos=(6, 12, 18, 24, 36), dscr=1.25):
    return {n: monto_maximo(flujo_op_anual, servicio_deuda_anual, tasa_mensual_pct, n, dscr)[1] for n in plazos}
