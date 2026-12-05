"""Fase 2 – Exploración visual de clústeres y clasificación de nuevos clientes (AndesRetail)."""
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='AndesRetail – Segmentos de clientes', layout='wide')

# ------------------------------------------------------------------
# Constantes y transformación (idénticas a las del entrenamiento)
# ------------------------------------------------------------------
FEATURES = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD',
            'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
LOG_COLS = ['Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD']


def transform(d: pd.DataFrame) -> pd.DataFrame:
    X = d[FEATURES].astype(float).copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    return X


@st.cache_resource
def cargar_modelo():
    with open('kmeans_final.pkl', 'rb') as f:
        modelo = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('perfiles.pkl', 'rb') as f:
        perfiles = pickle.load(f)
    return modelo, scaler, perfiles


@st.cache_data
def cargar_datos():
    return pd.read_csv('andes_retail_clientes_segmentados.csv')


modelo, scaler, perfiles = cargar_modelo()
df = cargar_datos()
ORDEN = [perfiles[i]['nombre'] for i in sorted(perfiles)]          # orden de los segmentos (id 0..K-1)

st.title('AndesRetail – Segmentación de clientes')
tab1, tab2 = st.tabs(['🔍 Exploración de clústeres', '🧾 Clasificar un cliente nuevo'])

# ------------------------------------------------------------------
# TAB 1: Dispersión interactiva (2D / 3D) con selección dinámica de ejes
# ------------------------------------------------------------------
with tab1:
    st.subheader('Exploración visual de los clústeres')
    c1, c2, c3, c4 = st.columns(4)
    eje_x = c1.selectbox('Eje X', FEATURES, index=FEATURES.index('Recencia_Dias'))
    eje_y = c2.selectbox('Eje Y', FEATURES, index=FEATURES.index('Gasto_Total_USD'))
    eje_z = c3.selectbox('Eje Z (opcional, activa 3D)', ['(ninguno)'] + FEATURES)
    ver = c4.multiselect('Segmentos visibles', ORDEN, default=ORDEN)
    log_y = st.checkbox('Escala logarítmica en el eje Y (solo 2D)', value=False)

    datos = df[df['Segmento'].isin(ver)]
    hover = ['Segmento', 'Pais', 'Categoria_Favorita', 'Canal_Principal']
    if datos.empty:
        st.warning('Selecciona al menos un segmento.')
    elif eje_z == '(ninguno)':
        fig = px.scatter(datos, x=eje_x, y=eje_y, color='Segmento', hover_data=hover,
                         category_orders={'Segmento': ORDEN}, opacity=0.75, log_y=log_y)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig = px.scatter_3d(datos, x=eje_x, y=eje_y, z=eje_z, color='Segmento', hover_data=hover,
                            category_orders={'Segmento': ORDEN}, opacity=0.75)
        fig.update_traces(marker_size=3)
        st.plotly_chart(fig, use_container_width=True)

    st.caption(f'{len(datos):,} clientes mostrados de {len(df):,}.')

# ------------------------------------------------------------------
# TAB 2: Formulario de clasificación de nuevos clientes
# ------------------------------------------------------------------
with tab2:
    st.subheader('Clasificación de un cliente nuevo')
    with st.form('form_cliente'):
        st.caption('País, categoría y canal completan el perfil del cliente, pero no intervienen en la '
                   'predicción: el modelo segmenta solo con las 7 variables de comportamiento de compra.')
        a, b = st.columns(2)
        pais = a.selectbox('País', sorted(df['Pais'].unique()))
        categoria = b.selectbox('Categoría favorita', sorted(df['Categoria_Favorita'].unique()))
        canal = a.selectbox('Canal principal', sorted(df['Canal_Principal'].unique()))
        antiguedad = b.number_input('Antigüedad (meses)', min_value=1, max_value=120, value=12, step=1)
        recencia = a.number_input('Recencia (días desde la última compra)', min_value=0, max_value=1000, value=30, step=1)
        frecuencia = b.number_input('Frecuencia (número de pedidos)', min_value=1, max_value=200, value=5, step=1)
        gasto = a.number_input('Gasto total (USD)', min_value=1.0, max_value=100000.0, value=500.0, step=10.0)
        articulos = b.number_input('Artículos por orden', min_value=1.0, max_value=15.0, value=2.5, step=0.1)
        descuento = a.number_input('Descuento promedio (%)', min_value=0.0, max_value=100.0, value=12.0, step=0.5)
        satisfaccion = b.slider('Puntaje de satisfacción', min_value=1.0, max_value=5.0, value=4.0, step=0.1)
        enviar = st.form_submit_button('Clasificar cliente')

    if enviar:
        if recencia > antiguedad * 31:
            st.error('La recencia no puede ser mayor que el tiempo que el cliente lleva en la plataforma.')
        elif gasto / frecuencia > 2000:
            st.error('El gasto por pedido es demasiado alto (más de 2,000 USD); revisa el gasto o la frecuencia.')
        else:
            nuevo = pd.DataFrame([{
                'Antiguedad_Meses': antiguedad, 'Recencia_Dias': recencia,
                'Frecuencia_Compras': frecuencia, 'Gasto_Total_USD': gasto,
                'Articulos_Por_Orden': articulos, 'Descuento_Promedio_Pct': descuento,
                'Puntaje_Satisfaccion': satisfaccion}])
            X = scaler.transform(transform(nuevo))          # mismo log + Min-Max del entrenamiento
            cluster = int(modelo.predict(X)[0])
            perfil = perfiles[cluster]

            st.success(f"Segmento asignado: **{perfil['nombre']}**")
            st.caption(f'Cliente de {pais} · Categoría favorita: {categoria} · Canal: {canal}')
            st.markdown(f"**Perfil:** {perfil['descripcion']}")
            st.info(f"**Oferta comercial recomendada:** {perfil['oferta']}")

            dist = modelo.transform(X)[0]                    # distancia a cada centroide
            tabla = pd.DataFrame({'Segmento': [perfiles[i]['nombre'] for i in range(len(dist))],
                                  'Distancia al centroide': dist.round(3)}).sort_values('Distancia al centroide')
            st.caption('Cercanía del cliente a cada segmento (menor distancia = más parecido):')
            st.dataframe(tabla, hide_index=True, use_container_width=True)
