"""NextCapital · Filtro de caja para solicitudes de crédito de MYPEs.

Qué hace: la persona sube el Excel con el flujo de caja de 3 años de la empresa.
La app calcula los 16 indicadores del modelo, estima la probabilidad de caja crítica
el año siguiente (Random Forest de modelo.joblib) y muestra: veredicto, señales,
monto máximo sugerido y un Excel con el resultado.

Archivos del repositorio: app.py, calculos.py, modelo.joblib, requirements.txt
"""

import io

import joblib
import pandas as pd
import streamlit as st

import calculos as C

# =====================================================================
# 1. TEXTOS: lo que ve la persona
# =====================================================================
TITULO = "NextCapital · Diagnóstico de caja"
DESCRIPCION = ("Suba el Excel con el flujo de efectivo de los últimos 3 años de la empresa. "
               "El resultado aparece al instante.")
RESULTADO = "Probabilidad de caja crítica el próximo año"
SI_SUPERA = "No derivar: caja crítica probable"
NO_SUPERA = "Se puede derivar"
AVISO = ("Proyecto de clase. Modelo entrenado con estados de flujo de efectivo de empresas colombianas "
         "(Supersociedades 2019-2024), no con datos peruanos. Detecta cerca de 44 % de las empresas "
         "que llegan a caja crítica y marca por error a cerca de 19 % de las sanas. "
         "«Caja crítica» significa menos de 3 meses de caja, no es lo mismo que no pagar. "
         "Es un filtro previo: la decisión final la toma una persona.")
DSCR = 1.25      # regla de negocio del monto: el flujo debe cubrir la deuda 1,25 veces

st.set_page_config(page_title=TITULO, layout="centered")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Sora:wght@600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Sora', sans-serif !important; color: #0A1F44; letter-spacing: -.3px; }
.block-container { padding-top: 1.2rem; }
div.stButton > button, div.stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
  background: #2B7FE0; color: #fff; border: 0; border-radius: 10px; font-weight: 600; }
div.stDownloadButton > button:hover, div.stButton > button:hover { background: #1B65C0; color: #fff; }
.veredicto { border-radius: 14px; padding: 18px 20px; margin: 8px 0 14px; }
.veredicto.ok { background: #E8F5EE; border: 1px solid #1E8E5A; }
.veredicto.no { background: #FDECEC; border: 1px solid #C0392B; }
.veredicto .tit { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.35rem; color: #0A1F44; }
.veredicto .sub { color: #2E4A6E; font-size: .92rem; margin-top: 4px; }
.barra { position: relative; height: 12px; border-radius: 8px; background: #EDF2FA; margin: 14px 0 4px; }
.barra .relleno { height: 100%; border-radius: 8px; }
.barra .marca { position: absolute; top: -5px; width: 2px; height: 22px; background: #0A1F44; }
.leyenda { display: flex; justify-content: space-between; font-size: .78rem; color: #2E4A6E; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# 2. ABRIR EL MODELO: una sola vez
# =====================================================================
@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")


paquete = cargar_paquete()
modelo = paquete["modelo"]
COLUMNAS = paquete["columnas"]
RECORTAR = paquete["recortar"]       # 4 razones que se recortan a [-10, 10], igual que en Colab
UMBRAL = paquete["umbral"]


def predecir(valores):
    caso = pd.DataFrame([valores])[COLUMNAS]
    caso[RECORTAR] = caso[RECORTAR].clip(-10, 10)
    return float(modelo.predict_proba(caso)[0, 1])


# =====================================================================
# 3. LA PANTALLA DE RESULTADOS (sirve para el Excel y para el modo manual)
# =====================================================================
def meses_texto(m):
    return "10 años o más (no consume caja)" if m >= C.TOPE_MESES else f"{m:,.1f} meses"


def senales(v, extras=None):
    """Lectura de los indicadores en lenguaje simple. (ícono, texto)."""
    s = []
    m = v["meses_caja"]
    if m < 3:
        s.append(("⚠️", f"Caja al cierre: {meses_texto(m)}. Menos de 3 meses es el nivel que define caja crítica."))
    elif m < 12:
        s.append(("🟡", f"Caja al cierre: {meses_texto(m)}. Alcanza, pero con poco margen."))
    else:
        s.append(("✅", f"Caja al cierre: {meses_texto(m)}. Colchón holgado."))
    n = v["anios_flujo_neg_3"]
    if n == 0:
        s.append(("✅", "El flujo operativo fue positivo los 3 últimos años."))
    elif n == 1:
        s.append(("🟡", "El flujo operativo fue negativo 1 de los 3 últimos años."))
    else:
        s.append(("⚠️", f"El flujo operativo fue negativo {n} de los 3 últimos años."))
    t = v["tendencia_flujo_op"]
    if t < -0.2:
        s.append(("⚠️", "El flujo operativo empeoró frente al año anterior."))
    elif t > 0.2:
        s.append(("✅", "El flujo operativo mejoró frente al año anterior."))
    if v["variacion_caja_pct"] < -0.5:
        s.append(("⚠️", f"La caja cayó {abs(v['variacion_caja_pct']):.0%} en el año."))
    if v["tiene_servicio_deuda"] and extras is not None:
        cob = extras["flujo_operacion_t"] / extras["servicio_deuda"] if extras["servicio_deuda"] else None
        if cob is not None:
            if cob < 1:
                s.append(("⚠️", f"El flujo operativo cubre {cob:.1f} veces el servicio de deuda (menos de 1: no alcanza)."))
            elif cob < DSCR:
                s.append(("🟡", f"El flujo operativo cubre {cob:.1f} veces el servicio de deuda (la regla pide 1,25)."))
            else:
                s.append(("✅", f"El flujo operativo cubre {cob:.1f} veces el servicio de deuda."))
    return s


def pantalla_resultado(valores, extras=None, clave="x"):
    p = predecir(valores)
    supera = p > UMBRAL
    ancho = min(p, 1.0) * 100
    color = "#C0392B" if supera else "#1E8E5A"
    titulo = SI_SUPERA if supera else NO_SUPERA
    sub = ("Derivar significa pasar la solicitud a la evaluación y oferta de crédito. "
           + ("Esta empresa tiene un riesgo alto de quedarse con menos de 3 meses de caja el próximo año."
              if supera else "Esta empresa no muestra señales fuertes de caja crítica para el próximo año."))
    st.markdown(f"""
<div class="veredicto {'no' if supera else 'ok'}">
  <div class="tit">{titulo}</div>
  <div class="sub">{sub}</div>
  <div class="barra"><div class="relleno" style="width:{ancho:.1f}%;background:{color}"></div>
    <div class="marca" style="left:{UMBRAL*100:.1f}%"></div></div>
  <div class="leyenda"><span>0 %</span><span>Umbral {UMBRAL:.1%}</span><span>100 %</span></div>
</div>""", unsafe_allow_html=True)
    st.metric(RESULTADO, f"{p:.2%}")
    st.caption(f"{'Supera' if supera else 'No supera'} el umbral de {UMBRAL:.2%}.")

    st.subheader("Qué dicen los números")
    for icono, texto in senales(valores, extras):
        st.write(f"{icono} {texto}")
    st.caption("Es una lectura simple de los indicadores. El modelo combina los 16 a la vez.")

    # ---- monto máximo (regla de negocio; solo si se puede derivar) ----
    cuota = monto = None
    if not supera:
        st.subheader("Monto máximo sugerido")
        st.caption(f"Regla de cobertura de deuda (no es machine learning): capacidad anual de pago = "
                   f"flujo operativo ÷ {DSCR} − servicio de deuda actual.")
        flujo_def = max(float(extras["flujo_operacion_t"]), 0.0) if extras else 120000.0
        deuda_def = float(extras["servicio_deuda"]) if extras else 0.0
        c1, c2 = st.columns(2)
        flujo = c1.number_input("Flujo operativo anual proyectado (S/)", min_value=0.0,
                                value=flujo_def, step=1000.0, key=f"flujo_{clave}")
        deuda = c2.number_input("Servicio de deuda anual actual (S/)", min_value=0.0,
                                value=deuda_def, step=500.0, key=f"deuda_{clave}")
        c3, c4, c5 = st.columns(3)
        tasa = c3.number_input("Tasa mensual (%)", min_value=0.1, max_value=10.0, value=2.0,
                               step=0.1, key=f"tasa_{clave}")
        plazo = c4.number_input("Plazo (meses)", min_value=1, max_value=60, value=12, step=1,
                                key=f"plazo_{clave}")
        pedido = c5.number_input("Monto solicitado (S/)", min_value=0.0, value=30000.0,
                                 step=1000.0, key=f"pedido_{clave}")
        cuota, monto = C.monto_maximo(flujo, deuda, tasa, plazo, DSCR)
        if monto <= 0:
            st.info("La capacidad de pago no alcanza para un préstamo nuevo.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Cuota mensual máxima", f"S/ {cuota:,.0f}")
            m2.metric("Monto máximo", f"S/ {monto:,.0f}")
            m3.metric("Oferta sugerida", f"S/ {min(pedido, monto):,.0f}")
            if pedido > monto:
                st.caption("El monto solicitado supera lo que el flujo puede pagar: se sugiere el máximo.")

    with st.expander("Ver los 16 indicadores que se calcularon"):
        tabla = pd.DataFrame({"Indicador": [k.replace("_", " ") for k in valores],
                              "Valor": [round(float(x), 4) for x in valores.values()]})
        st.dataframe(tabla, hide_index=True, width="stretch")
        if extras and extras["rellenados"]:
            st.caption("Se rellenaron con la mediana del entrenamiento (no se podían calcular): "
                       + ", ".join(extras["rellenados"]) + ".")

    # ---- Excel descargable con el resultado ----
    resumen = pd.DataFrame({
        "Dato": ["Probabilidad de caja crítica", "Umbral", "Decisión"] +
                (["Cuota mensual máxima (S/)", "Monto máximo (S/)"] if monto else []),
        "Valor": [f"{p:.2%}", f"{UMBRAL:.2%}", titulo] +
                 ([round(cuota, 2), round(monto, 2)] if monto else [])})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        resumen.to_excel(xl, sheet_name="Resultado", index=False)
        pd.DataFrame({"Indicador": list(valores), "Valor": list(valores.values())}).to_excel(
            xl, sheet_name="Indicadores", index=False)
    st.download_button("Descargar el resultado en Excel", buf.getvalue(),
                       file_name="resultado_nextcapital.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key=f"desc_{clave}")


# =====================================================================
# 4. CABECERA Y DOS MODOS: Excel (principal) e indicadores a mano
# =====================================================================
st.title(TITULO)
st.write(DESCRIPCION)

tab_excel, tab_manual = st.tabs(["Subir Excel", "Ingresar indicadores"])

with tab_excel:
    st.write("**1. Descargue la plantilla** (o un ejemplo para probar):")
    b1, b2, b3 = st.columns(3)
    b1.download_button("Plantilla vacía", C.plantilla_excel(), "plantilla_nextcapital.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b2.download_button("Ejemplo: empresa sana", C.plantilla_excel("empresa_sana"),
                       "ejemplo_empresa_sana.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b3.download_button("Ejemplo: empresa en riesgo", C.plantilla_excel("empresa_en_riesgo"),
                       "ejemplo_empresa_en_riesgo.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.write("**2. Llénela con los 3 últimos años** del Estado de Flujo de Efectivo, en soles, y "
             "**3. súbala aquí:**")
    archivo = st.file_uploader("Excel de la empresa (.xlsx)", type=["xlsx"])
    if archivo is not None:
        try:
            datos = C.leer_excel(archivo)
            errores, avisos = C.revisar(datos)
        except Exception as e:                                  # archivo dañado u otro formato
            errores, avisos, datos = [f"No pude leer el archivo: {e}"], [], None
        for e in errores:
            st.error(e)
        for a in avisos:
            st.warning(a)
        if not errores:
            valores, extras = C.calcular_indicadores(datos)
            pantalla_resultado(valores, extras, clave="excel")

with tab_manual:
    st.write("Para usuarios que ya tienen los indicadores calculados. Cambie el ejemplo o edite los datos.")
    ETIQUETAS = {
        "meses_caja": "Meses de caja que tiene hoy (120 si no consume caja)",
        "flujo_op_negativo": "¿El flujo operativo del último año fue negativo?",
        "variacion_caja_pct": "Variación de la caja en el año (0,15 = +15 %)",
        "flujo_op_sobre_caja_final": "Flujo operativo ÷ efectivo final",
        "financiacion_sobre_operacion": "Flujo de financiación ÷ flujo operativo",
        "calidad_ganancia": "Calidad de la ganancia (flujo operativo ÷ utilidad)",
        "tiene_servicio_deuda": "¿Paga servicio de deuda?",
        "meses_caja_m1": "Meses de caja hace 1 año",
        "meses_caja_m2": "Meses de caja hace 2 años",
        "vol_flujo_op": "Volatilidad del flujo operativo (3 años)",
        "anios_flujo_neg_3": "Años con flujo operativo negativo en los últimos 3",
        "tendencia_flujo_op": "Tendencia del flujo operativo (-1 baja, +1 sube)",
        "cambio_meses_caja": "Cambio de meses de caja frente al año anterior",
        "reporta_inversion": "¿Reporta flujo de inversión?",
        "reporta_financiacion": "¿Reporta flujo de financiación?",
        "tiene_cobertura_servicio_deuda": "¿Tiene servicio de deuda con cobertura calculable?",
    }
    OPCIONES = {p: {1: "Sí", 0: "No"} for p in
                ["flujo_op_negativo", "tiene_servicio_deuda", "reporta_inversion",
                 "reporta_financiacion", "tiene_cobertura_servicio_deuda"]}
    RANGOS = {  # (mínimo, máximo, paso): lo que el modelo vio al entrenar
        "meses_caja": (0.0, 120.0, 0.1), "variacion_caja_pct": (-1.0, 10.0, 0.05),
        "flujo_op_sobre_caja_final": (-10.0, 10.0, 0.1), "financiacion_sobre_operacion": (-10.0, 10.0, 0.1),
        "calidad_ganancia": (-10.0, 10.0, 0.1), "meses_caja_m1": (0.0, 120.0, 0.1),
        "meses_caja_m2": (0.0, 120.0, 0.1), "vol_flujo_op": (0.0, 1.5, 0.01),
        "anios_flujo_neg_3": (0, 3, 1), "tendencia_flujo_op": (-1.0, 1.0, 0.05),
        "cambio_meses_caja": (-120.0, 120.0, 0.1)}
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
            "reporta_financiacion": 0, "tiene_cobertura_servicio_deuda": 0}}

    nombre_ej = st.selectbox("Cargar un ejemplo", list(EJEMPLOS), index=0)
    base = EJEMPLOS[nombre_ej]
    with st.form("caso"):
        valores_m = {}
        for pista in COLUMNAS:
            texto = ETIQUETAS.get(pista, pista.replace("_", " ").capitalize())
            clave = f"{pista}|{nombre_ej}"
            if pista in OPCIONES:
                ops = [1, 0]
                valores_m[pista] = st.selectbox(texto, ops, index=ops.index(int(base[pista])), key=clave,
                                                format_func=lambda v, p=pista: OPCIONES[p][v])
            else:
                mn, mx, paso = RANGOS[pista]
                if isinstance(paso, int):
                    valores_m[pista] = st.number_input(texto, min_value=int(mn), max_value=int(mx),
                                                       value=int(base[pista]), step=1, key=clave)
                else:
                    valores_m[pista] = st.number_input(texto, min_value=float(mn), max_value=float(mx),
                                                       value=float(base[pista]), step=float(paso), key=clave)
        enviar = st.form_submit_button("Calcular")
    if enviar:
        st.session_state["manual"] = dict(valores_m)
    if "manual" in st.session_state and st.session_state["manual"] == valores_m:
        pantalla_resultado(valores_m, None, clave="manual")

st.caption(AVISO)
