"""NextCapital · Filtro de caja para solicitudes de crédito de MYPEs.

Qué hace: abre modelo.joblib (Random Forest entrenado en Colab), arma un
formulario con las 16 pistas del modelo y, al pulsar «Calcular», muestra la
probabilidad de caja crítica el año siguiente y la decisión según el umbral.

Qué se cambia para otro proyecto: el bloque TEXTOS, EJEMPLOS y RANGOS.
"""

import joblib
import pandas as pd
import streamlit as st

# =====================================================================
# 1. TEXTOS: lo que ve la persona
# =====================================================================
TITULO = "NextCapital · Filtro de caja de la empresa"
DESCRIPCION = ("Ingrese los indicadores de flujo de caja de la empresa que pide el crédito. "
               "El modelo estima la probabilidad de que le quede menos de 3 meses de caja el próximo año.")
RESULTADO = "Probabilidad de caja crítica el próximo año"
SI_SUPERA = "No derivar: caja crítica probable"
NO_SUPERA = "Se puede derivar"
AVISO = ("Proyecto de clase. Modelo entrenado con estados de flujo de efectivo de empresas colombianas "
         "(Supersociedades 2019-2024), no con datos peruanos. Detecta cerca de 44 % de las empresas "
         "que llegan a caja crítica y marca por error a cerca de 19 % de las sanas. "
         "Es un filtro previo: la decisión final la toma una persona.")

# La pregunta que ve la persona por cada pista (derecha). Izquierda: nombre de la columna.
ETIQUETAS = {
    "meses_caja": "Meses de caja que tiene hoy (efectivo final ÷ gasto mensual; 120 si no consume caja)",
    "flujo_op_negativo": "¿El flujo operativo del último año fue negativo?",
    "variacion_caja_pct": "Variación de la caja en el año (0,15 = +15 %)",
    "flujo_op_sobre_caja_final": "Flujo operativo ÷ efectivo final",
    "financiacion_sobre_operacion": "Flujo de financiación ÷ flujo operativo",
    "calidad_ganancia": "Calidad de la ganancia (flujo operativo ÷ utilidad)",
    "tiene_servicio_deuda": "¿Paga servicio de deuda?",
    "meses_caja_m1": "Meses de caja hace 1 año",
    "meses_caja_m2": "Meses de caja hace 2 años",
    "vol_flujo_op": "Volatilidad del flujo operativo (años anteriores)",
    "anios_flujo_neg_3": "Años con flujo operativo negativo en los últimos 3",
    "tendencia_flujo_op": "Tendencia del flujo operativo (-1 baja, +1 sube)",
    "cambio_meses_caja": "Cambio de meses de caja frente al año anterior",
    "reporta_inversion": "¿Reporta flujo de inversión?",
    "reporta_financiacion": "¿Reporta flujo de financiación?",
    "tiene_cobertura_servicio_deuda": "¿El flujo operativo cubre el servicio de deuda?",
}
# Las que son sí/no: la persona ve «Sí»/«No»; el modelo recibe 1/0.
OPCIONES = {p: {1: "Sí", 0: "No"} for p in
            ["flujo_op_negativo", "tiene_servicio_deuda", "reporta_inversion",
             "reporta_financiacion", "tiene_cobertura_servicio_deuda"]}
# Rango que el modelo vio al entrenar (mínimo, máximo, paso). Fuera de él, el modelo inventa.
RANGOS = {
    "meses_caja": (0.0, 120.0, 0.1),
    "variacion_caja_pct": (-1.0, 10.0, 0.05),
    "flujo_op_sobre_caja_final": (-10.0, 10.0, 0.1),
    "financiacion_sobre_operacion": (-10.0, 10.0, 0.1),
    "calidad_ganancia": (-10.0, 10.0, 0.1),
    "meses_caja_m1": (0.0, 120.0, 0.1),
    "meses_caja_m2": (0.0, 120.0, 0.1),
    "vol_flujo_op": (0.0, 1.5, 0.01),
    "anios_flujo_neg_3": (0, 3, 1),
    "tendencia_flujo_op": (-1.0, 1.0, 0.05),
    "cambio_meses_caja": (-120.0, 120.0, 0.1),
}
# Casos para cargar con un clic. Los dos primeros son los de la celda 7 de Colab.
EJEMPLOS = {
    "Caso 1 · empresa con caja crítica probable": {
        "meses_caja": 1.1, "flujo_op_negativo": 1, "variacion_caja_pct": 0.0,
        "flujo_op_sobre_caja_final": -8.0, "financiacion_sobre_operacion": 0.0,
        "calidad_ganancia": -0.9, "tiene_servicio_deuda": 0, "meses_caja_m1": 1.6,
        "meses_caja_m2": 4.4, "vol_flujo_op": 1.07, "anios_flujo_neg_3": 2,
        "tendencia_flujo_op": -0.1, "cambio_meses_caja": 0, "reporta_inversion": 1,
        "reporta_financiacion": 1, "tiene_cobertura_servicio_deuda": 0},
    "Caso 2 · empresa con caja holgada": {
        "meses_caja": 120, "flujo_op_negativo": 0, "variacion_caja_pct": 0.15,
        "flujo_op_sobre_caja_final": 0.4, "financiacion_sobre_operacion": 0.0,
        "calidad_ganancia": 0.8, "tiene_servicio_deuda": 0, "meses_caja_m1": 120,
        "meses_caja_m2": 120, "vol_flujo_op": 0.6, "anios_flujo_neg_3": 0,
        "tendencia_flujo_op": 0.1, "cambio_meses_caja": 0, "reporta_inversion": 1,
        "reporta_financiacion": 0, "tiene_cobertura_servicio_deuda": 0},
}
# Regla de negocio del monto (no es machine learning): cobertura del servicio de deuda.
DSCR = 1.25

st.set_page_config(page_title=TITULO)


# =====================================================================
# 2. ABRIR EL MODELO: una sola vez
# =====================================================================
@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")


# =====================================================================
# 3. LEER EL PAQUETE
# =====================================================================
paquete = cargar_paquete()
modelo = paquete["modelo"]            # el Random Forest ya entrenado
COLUMNAS = paquete["columnas"]        # las columnas que vio el modelo, en su orden
RECORTAR = paquete["recortar"]        # las 4 razones que se recortan a [-10, 10] antes de predecir
UMBRAL = paquete["umbral"]            # el umbral elegido (límite de 20 % de sanas marcadas)

st.title(TITULO)
st.write(DESCRIPCION)

# =====================================================================
# 4. EL FORMULARIO: un campo por cada pista
# =====================================================================
nombre_ej = st.selectbox("Cargar un ejemplo", list(EJEMPLOS), index=0,
                         help="Cambiar el ejemplo rellena el formulario. Puede editar cualquier dato.")
base = EJEMPLOS[nombre_ej]

with st.form("caso"):
    valores = {}
    for pista in COLUMNAS:
        texto = ETIQUETAS.get(pista, pista.replace("_", " ").capitalize())
        clave = f"{pista}|{nombre_ej}"      # cambia con el ejemplo, para que se rellene de nuevo
        if pista in OPCIONES:
            opciones = [1, 0]
            valores[pista] = st.selectbox(
                texto, opciones, index=opciones.index(int(base[pista])), key=clave,
                format_func=lambda v, p=pista: OPCIONES[p][v])
        else:
            mn, mx, paso = RANGOS[pista]
            if isinstance(paso, int):
                valores[pista] = st.number_input(texto, min_value=int(mn), max_value=int(mx),
                                                 value=int(base[pista]), step=1, key=clave)
            else:
                valores[pista] = st.number_input(texto, min_value=float(mn), max_value=float(mx),
                                                 value=float(base[pista]), step=float(paso),
                                                 key=clave)
    enviar = st.form_submit_button("Calcular")

# =====================================================================
# 5. LA PREDICCIÓN: solo cuando se pulsa «Calcular»
# =====================================================================
if enviar:
    caso = pd.DataFrame([valores])[COLUMNAS]
    caso[RECORTAR] = caso[RECORTAR].clip(-10, 10)       # igual que en Colab
    p = float(modelo.predict_proba(caso)[0, 1])
    st.session_state["resultado"] = (dict(valores), p)

# Se muestra solo si los datos del formulario no cambiaron desde el último «Calcular».
if "resultado" in st.session_state and st.session_state["resultado"][0] == valores:
    p = st.session_state["resultado"][1]
    st.metric(RESULTADO, f"{p:.2%}")
    if p > UMBRAL:
        st.warning(f"{SI_SUPERA} (supera el umbral de {UMBRAL:.2%}).")
    else:
        st.success(f"{NO_SUPERA} (no supera el umbral de {UMBRAL:.2%}).")

        # =============================================================
        # 6. MONTO MÁXIMO (regla de negocio, solo si se puede derivar)
        # =============================================================
        with st.expander("Monto máximo sugerido (regla de cobertura de deuda)"):
            st.caption(f"Capacidad anual de pago = flujo operativo proyectado ÷ {DSCR} "
                       "− servicio de deuda actual. Se convierte en monto con la fórmula de la cuota fija.")
            flujo = st.number_input("Flujo operativo anual proyectado (S/)", min_value=0.0,
                                    value=120000.0, step=5000.0)
            deuda = st.number_input("Servicio de deuda anual actual (S/)", min_value=0.0,
                                    value=0.0, step=1000.0)
            tasa = st.number_input("Tasa mensual del préstamo (%)", min_value=0.1, max_value=10.0,
                                   value=2.0, step=0.1)
            plazo = st.number_input("Plazo (meses)", min_value=1, max_value=60, value=12, step=1)
            cuota_max = (flujo / DSCR - deuda) / 12
            if cuota_max <= 0:
                st.info("La capacidad de pago no alcanza para un préstamo nuevo.")
            else:
                i = tasa / 100
                monto = cuota_max * (1 - (1 + i) ** -plazo) / i
                c1, c2 = st.columns(2)
                c1.metric("Cuota mensual máxima", f"S/ {cuota_max:,.0f}")
                c2.metric("Monto máximo", f"S/ {monto:,.0f}")

st.caption(AVISO)
