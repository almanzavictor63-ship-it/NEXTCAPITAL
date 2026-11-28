"""NextCapital · Filtro de caja para solicitudes de crédito de MYPEs.

Qué hace: la persona sube el Excel con el flujo de caja de 3 años de la empresa.
La app calcula los 16 indicadores del modelo, estima la probabilidad de caja crítica
el año siguiente (Random Forest de modelo.joblib) y muestra: veredicto, señales,
monto máximo sugerido y un Excel con el resultado.

Archivos del repositorio: app.py, calculos.py, modelo.joblib, requirements.txt
"""

import io

import altair as alt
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
AZUL, NAVY, CLARO, ROJO, VERDE = "#2B7FE0", "#0A1F44", "#7BB8F5", "#C0392B", "#1E8E5A"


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
        s.append(("✅", "El flujo de operación fue positivo los 3 últimos años."))
    elif n == 1:
        s.append(("🟡", "El flujo de operación fue negativo 1 de los 3 últimos años."))
    else:
        s.append(("⚠️", f"El flujo de operación fue negativo {n} de los 3 últimos años."))
    t = v["tendencia_flujo_op"]
    if t < -0.2:
        s.append(("⚠️", "El flujo de operación empeoró frente al año anterior."))
    elif t > 0.2:
        s.append(("✅", "El flujo de operación mejoró frente al año anterior."))
    if v["variacion_caja_pct"] < -0.5:
        s.append(("⚠️", f"La caja cayó {abs(v['variacion_caja_pct']):.0%} en el año."))
    if v["tiene_servicio_deuda"] and extras is not None and extras["servicio_deuda"]:
        cob = extras["flujo_operacion_t"] / extras["servicio_deuda"]
        if cob < 1:
            s.append(("⚠️", f"El flujo de operación cubre {cob:.1f} veces el pago de deudas (menos de 1: no alcanza)."))
        elif cob < DSCR:
            s.append(("🟡", f"El flujo de operación cubre {cob:.1f} veces el pago de deudas (se pide 1,25)."))
        else:
            s.append(("✅", f"El flujo de operación cubre {cob:.1f} veces el pago de deudas."))
    return s


CONSEJOS = {
    "Colchón de caja": "Junta caja equivalente a por lo menos 3 meses de lo que gastas en operar.",
    "Flujo de operación": "Busca que tu operación genere más efectivo del que gasta: cobra más rápido, ajusta costos o precios.",
    "Cambio de la caja": "Evita que la caja siga cayendo de un año a otro.",
    "Deuda y financiación": "Ordena tus deudas: que el flujo de operación alcance para pagar capital e intereses.",
}


def grafico_flujos(datos):
    """Barras: flujo de operación, inversión y financiación por año."""
    filas = []
    for j, a in enumerate(datos["anios"]):
        for clave, nombre in [("flujo_operacion", "Operación"), ("flujo_inversion", "Inversión"),
                              ("flujo_financiacion", "Financiación")]:
            x = datos[clave][j]
            filas.append({"Año": str(a if a else f"Año {j + 1}"), "Flujo": nombre, "Monto (S/)": float(x or 0)})
    df = pd.DataFrame(filas)
    return (alt.Chart(df, height=230).mark_bar()
            .encode(x=alt.X("Año:O", title=None, axis=alt.Axis(labelAngle=0)),
                    xOffset="Flujo:N", y=alt.Y("Monto (S/):Q", title="Soles"),
                    color=alt.Color("Flujo:N", scale=alt.Scale(domain=["Operación", "Inversión", "Financiación"],
                                                              range=[NAVY, CLARO, AZUL]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Año", "Flujo", alt.Tooltip("Monto (S/):Q", format=",.0f")]))


def grafico_meses(meses, etiquetas):
    """Línea: meses de caja por año, con la zona crítica (menos de 3 meses)."""
    TOPE = 24
    df = pd.DataFrame({"Año": etiquetas, "Meses": [min(m, TOPE) for m in meses],
                       "Texto": [meses_texto(m) for m in meses]})
    linea = (alt.Chart(df, height=230).mark_line(point=alt.OverlayMarkDef(size=90, filled=True), color=AZUL)
             .encode(x=alt.X("Año:O", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                     y=alt.Y("Meses:Q", title="Meses de caja (hasta 24)", scale=alt.Scale(domain=[0, TOPE])),
                     tooltip=["Año", "Texto"]))
    zona = (alt.Chart(pd.DataFrame({"y0": [0], "y1": [3]})).mark_rect(color=ROJO, opacity=0.12)
            .encode(y="y0:Q", y2="y1:Q"))
    regla = (alt.Chart(pd.DataFrame({"y": [3]})).mark_rule(color=ROJO, strokeDash=[5, 4]).encode(y="y:Q"))
    return zona + regla + linea


def grafico_pesos(pesos):
    df = pd.DataFrame({"Grupo": list(pesos), "Cambio": [v * 100 for v in pesos.values()]})
    df["Efecto"] = ["Sube tu riesgo" if x > 0.5 else "Baja tu riesgo" if x < -0.5 else "Casi no pesa" for x in df["Cambio"]]
    lim = max(5.0, float(df["Cambio"].abs().max()) * 1.2)
    return (alt.Chart(df, height=alt.Step(38)).mark_bar()
            .encode(y=alt.Y("Grupo:N", title=None, sort="-x",
                            axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                    x=alt.X("Cambio:Q", title="Puntos de riesgo (%)", scale=alt.Scale(domain=[-lim, lim])),
                    color=alt.Color("Efecto:N", scale=alt.Scale(domain=["Sube tu riesgo", "Casi no pesa", "Baja tu riesgo"],
                                                              range=[ROJO, "#B8C4D6", VERDE]),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Grupo", alt.Tooltip("Cambio:Q", format="+.1f", title="Puntos")]))


def grafico_plazos(montos, elegido):
    df = pd.DataFrame({"Plazo": [f"{n} meses" for n in montos], "Monto": list(montos.values()),
                       "Elegido": [n == elegido for n in montos]})
    return (alt.Chart(df, height=200).mark_bar()
            .encode(x=alt.X("Plazo:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Monto:Q", title="Monto máximo (S/)"),
                    color=alt.condition(alt.datum.Elegido, alt.value(AZUL), alt.value("#B8C4D6")),
                    tooltip=["Plazo", alt.Tooltip("Monto:Q", format=",.0f")]))


def pantalla_resultado(valores, extras=None, datos=None, clave="x"):
    p = predecir(valores)
    supera = p > UMBRAL
    ancho = min(p, 1.0) * 100
    color = ROJO if supera else VERDE
    titular = ("Por ahora tu caja no alcanza para ofrecerte un crédito" if supera
               else "Tu empresa puede avanzar a la oferta de crédito")
    sub = ("El modelo ve un riesgo alto de que a tu empresa le queden menos de 3 meses de caja el próximo año."
           if supera else "El modelo no ve señales fuertes de que tu caja se quede corta el próximo año.")
    st.markdown(f"""
<div class="veredicto {'no' if supera else 'ok'}">
  <div class="tit">{titular}</div>
  <div class="sub">{sub}</div>
  <div class="barra"><div class="relleno" style="width:{ancho:.1f}%;background:{color}"></div>
    <div class="marca" style="left:{UMBRAL*100:.1f}%"></div></div>
  <div class="leyenda"><span>Riesgo bajo</span><span>Umbral {UMBRAL:.1%}</span><span>Riesgo alto</span></div>
</div>""", unsafe_allow_html=True)
    st.metric(RESULTADO, f"{p:.2%}")
    st.caption(f"Decisión del modelo: **{SI_SUPERA if supera else NO_SUPERA}** "
               f"({'supera' if supera else 'no supera'} el umbral de {UMBRAL:.2%}).")

    # ---- 1. cómo se mueve la caja ----
    st.subheader("1. Cómo se mueve tu caja")
    meses = [valores["meses_caja_m2"], valores["meses_caja_m1"], valores["meses_caja"]]
    if datos is not None:
        etiquetas = [str(a if a else f"Año {j + 1}") for j, a in enumerate(datos["anios"])]
        g1, g2 = st.columns(2)
        g1.markdown("**Qué entra y qué sale de efectivo**")
        g1.altair_chart(grafico_flujos(datos), width="stretch")
        g2.markdown("**Cuántos meses aguanta tu caja**")
        g2.altair_chart(grafico_meses(meses, etiquetas), width="stretch")
    else:
        st.markdown("**Cuántos meses aguanta tu caja**")
        st.altair_chart(grafico_meses(meses, ["Hace 2 años", "Hace 1 año", "Último año"]), width="stretch")
    st.caption("Si la línea baja de 3 meses (zona roja), la caja está en nivel crítico. "
               "La operación positiva es la que sostiene la caja.")

    # ---- 2. cómo se llegó al resultado ----
    st.subheader("2. Cómo llegamos a este resultado")
    st.markdown("""
- **Leímos tus 3 años** de flujo de efectivo y calculamos 16 indicadores (caja, flujo de operación, deudas).
- **Los comparamos** con miles de empresas reales, usando un modelo de machine learning (Random Forest).
- **Estimamos** qué tan probable es que a tu empresa le queden menos de 3 meses de caja el próximo año.
""" if datos is not None else """
- **Tomamos los 16 indicadores** que ingresaste.
- **Los comparamos** con miles de empresas reales, usando un modelo de machine learning (Random Forest).
- **Estimamos** qué tan probable es que a tu empresa le queden menos de 3 meses de caja el próximo año.
""")
    pesos = peso_cache(valores)
    st.markdown("**Qué pesó más en tu resultado**")
    st.altair_chart(grafico_pesos(pesos), width="stretch")
    sube = sorted([(v, k) for k, v in pesos.items() if v > 0.005], reverse=True)
    if sube:
        st.write(f"Lo que más sube tu riesgo: **{sube[0][1]}**"
                 + (f" y **{sube[1][1]}**." if len(sube) > 1 else "."))
    else:
        st.write("Ningún grupo de indicadores sube tu riesgo de forma importante.")
    st.caption("Muestra cuánto cambiaría tu riesgo si ese grupo de indicadores fuera el de una empresa "
               "típica sana. Es una explicación del modelo, no una causa.")
    for icono, texto in senales(valores, extras):
        st.write(f"{icono} {texto}")

    # ---- 3. cuánto crédito ----
    st.subheader("3. ¿Cuánto crédito puedes pedir?")
    cuota = monto = None
    if supera:
        st.write("Por ahora no podemos ofrecerte un monto. Esto te ayudaría a mejorar tu caja:")
        top = [k for _, k in sorted([(v, k) for k, v in pesos.items()], reverse=True)[:2]]
        for k in top:
            st.write(f"- **{k}:** {CONSEJOS[k]}")
        st.caption("Puedes volver a evaluarte cuando tengas un nuevo año de flujo de efectivo.")
    else:
        st.caption(f"Regla de cobertura de deuda (no es machine learning): lo que puedes pagar al año = "
                   f"flujo de operación ÷ {DSCR} − lo que ya pagas de deudas.")
        flujo_def = max(float(extras["flujo_operacion_t"]), 0.0) if extras else 120000.0
        deuda_def = float(extras["servicio_deuda"]) if extras else 0.0
        c1, c2 = st.columns(2)
        flujo = c1.number_input("Flujo de operación anual esperado (S/)", min_value=0.0,
                                value=flujo_def, step=1000.0, key=f"flujo_{clave}")
        deuda = c2.number_input("Lo que pagas al año de deudas (S/)", min_value=0.0,
                                value=deuda_def, step=500.0, key=f"deuda_{clave}")
        c3, c4, c5 = st.columns(3)
        tasa = c3.number_input("Tasa mensual (%)", min_value=0.1, max_value=10.0, value=2.0,
                               step=0.1, key=f"tasa_{clave}")
        plazo = c4.number_input("Plazo (meses)", min_value=1, max_value=60, value=12, step=1,
                                key=f"plazo_{clave}")
        pedido = c5.number_input("Monto que necesitas (S/)", min_value=0.0, value=30000.0,
                                 step=1000.0, key=f"pedido_{clave}")
        cuota, monto = C.monto_maximo(flujo, deuda, tasa, plazo, DSCR)
        if monto <= 0:
            st.info("Tu flujo de operación no alcanza para pagar un préstamo nuevo además de tus deudas actuales.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Cuota mensual máxima", f"S/ {cuota:,.0f}")
            m2.metric("Monto máximo", f"S/ {monto:,.0f}")
            m3.metric("Oferta sugerida", f"S/ {min(pedido, monto):,.0f}")
            if pedido > monto:
                st.caption("Lo que necesitas supera lo que tu flujo puede pagar: se sugiere el máximo.")
            else:
                st.caption("Lo que necesitas está dentro de lo que tu flujo puede pagar.")
            st.markdown("**Cuánto podrías pedir según el plazo**")
            st.altair_chart(grafico_plazos(C.monto_por_plazo(flujo, deuda, tasa, (6, 12, 18, 24, 36), DSCR), None
                                           if plazo not in (6, 12, 18, 24, 36) else plazo), width="stretch")

    with st.expander("Ver los 16 indicadores que se calcularon"):
        tabla = pd.DataFrame({"Indicador": [k.replace("_", " ") for k in valores],
                              "Valor": [round(float(x), 4) for x in valores.values()]})
        st.dataframe(tabla, hide_index=True, width="stretch")
        if extras and extras["rellenados"]:
            st.caption("Se rellenaron con la mediana del entrenamiento (no se podían calcular): "
                       + ", ".join(extras["rellenados"]) + ".")

    # ---- Excel descargable con el resultado ----
    resumen = pd.DataFrame({
        "Dato": ["Probabilidad de caja crítica", "Umbral", "Decisión del modelo"] +
                (["Cuota mensual máxima (S/)", "Monto máximo (S/)"] if monto else []),
        "Valor": [f"{p:.2%}", f"{UMBRAL:.2%}", SI_SUPERA if supera else NO_SUPERA] +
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


def peso_cache(valores):
    return C.peso_por_grupo(valores, predecir)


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
            pantalla_resultado(valores, extras, datos, clave="excel")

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
        pantalla_resultado(valores_m, None, None, clave="manual")

st.caption(AVISO)
