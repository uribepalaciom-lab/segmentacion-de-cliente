"""Fase 3 – Tablero ejecutivo AndesRetail (Streamlit)."""
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='AndesRetail – Tablero ejecutivo', page_icon='📊', layout='wide')

# ------------------------------------------------------------------
# Constantes
# ------------------------------------------------------------------
DEC = 4  # decimales con los que se muestran los resultados numéricos
FEATURES = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD',
            'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
ETIQUETAS = {'Antiguedad_Meses': 'Antigüedad', 'Recencia_Dias': 'Recencia',
             'Frecuencia_Compras': 'Frecuencia', 'Gasto_Total_USD': 'Gasto total',
             'Articulos_Por_Orden': 'Artículos/orden', 'Descuento_Promedio_Pct': 'Descuento',
             'Puntaje_Satisfaccion': 'Satisfacción'}
DIMENSIONES = {'País': 'Pais', 'Categoría favorita': 'Categoria_Favorita',
               'Canal principal': 'Canal_Principal'}
PALETA = ['#1F3A5F', '#2E86AB', '#F6AE2D', '#C8553D']


# ------------------------------------------------------------------
# Carga de datos (el nombre del segmento se toma siempre de perfiles.pkl)
# ------------------------------------------------------------------
@st.cache_data
def cargar():
    df = pd.read_csv('andes_retail_clientes_segmentados.csv')
    with open('perfiles.pkl', 'rb') as fh:
        perfiles = pickle.load(fh)
    df['Segmento'] = df['Cluster'].map(lambda c: perfiles[c]['nombre'])
    return df, perfiles


df, perfiles = cargar()
ORDEN = [perfiles[i]['nombre'] for i in sorted(perfiles)]
COLOR = {nombre: PALETA[i % len(PALETA)] for i, nombre in enumerate(ORDEN)}

# ------------------------------------------------------------------
# 1. Panel lateral: filtros globales
# ------------------------------------------------------------------
paises = sorted(df['Pais'].unique())
cats = sorted(df['Categoria_Favorita'].unique())
canales = sorted(df['Canal_Principal'].unique())
G_MIN, G_MAX = float(np.floor(df['Gasto_Total_USD'].min())), float(np.ceil(df['Gasto_Total_USD'].max()))
R_MIN, R_MAX = int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())

DEFAULTS = {'f_seg': list(ORDEN), 'f_pais': list(paises), 'f_cat': list(cats),
            'f_canal': list(canales), 'f_gasto': (G_MIN, G_MAX), 'f_rec': (R_MIN, R_MAX)}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def restablecer():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


sb = st.sidebar
sb.header('Filtros globales')
sb.multiselect('Segmento / Clúster', ORDEN, key='f_seg')
sb.multiselect('País', paises, key='f_pais')
sb.multiselect('Categoría favorita', cats, key='f_cat')
sb.multiselect('Canal principal', canales, key='f_canal')
sb.slider('Gasto total (USD)', min_value=G_MIN, max_value=G_MAX, step=1.0, key='f_gasto')
sb.slider('Recencia (días)', min_value=R_MIN, max_value=R_MAX, step=1, key='f_rec')
sb.button('↺ Restablecer filtros', on_click=restablecer)

g_lo, g_hi = st.session_state['f_gasto']
r_lo, r_hi = st.session_state['f_rec']
f = df[df['Segmento'].isin(st.session_state['f_seg'])
       & df['Pais'].isin(st.session_state['f_pais'])
       & df['Categoria_Favorita'].isin(st.session_state['f_cat'])
       & df['Canal_Principal'].isin(st.session_state['f_canal'])
       & df['Gasto_Total_USD'].between(g_lo, g_hi)
       & df['Recencia_Dias'].between(r_lo, r_hi)]

sb.divider()
sb.caption(f'{len(f):,} de {len(df):,} clientes cumplen los filtros.')
sb.download_button('⬇️ Descargar CSV filtrado', f.to_csv(index=False).encode('utf-8-sig'),
                   file_name='clientes_filtrados.csv', mime='text/csv')

# ------------------------------------------------------------------
# Cuerpo
# ------------------------------------------------------------------
st.title('AndesRetail · Tablero ejecutivo de segmentación')
st.caption('Segmentación K-means de la cartera de clientes: valor, actividad reciente y satisfacción.')

if f.empty:
    st.warning('No hay clientes con los filtros seleccionados. Ajusta los filtros o pulsa "Restablecer filtros".')
    st.stop()

tab1, tab2, tab3 = st.tabs(['📊 Resumen ejecutivo y KPIs', '🧩 Perfiles y ofertas', '📋 Detalle de clientes'])

# ------------------------------------------------------------------
# TAB 1: KPIs, tabla comparativa y composición
# ------------------------------------------------------------------
with tab1:
    # --- Tarjetas de métricas (con la diferencia frente a la base completa) ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Clientes seleccionados', f'{len(f):,}',
              delta=f'{len(f) / len(df) * 100:.{DEC}f} % de la base', delta_color='off')
    gp, gb = f['Gasto_Total_USD'].mean(), df['Gasto_Total_USD'].mean()
    k2.metric('Gasto promedio (USD)', f'{gp:,.{DEC}f}', delta=f'{gp - gb:+,.{DEC}f} vs. base total')
    rp, rb = f['Recencia_Dias'].mean(), df['Recencia_Dias'].mean()
    k3.metric('Recencia media (días)', f'{rp:.{DEC}f}', delta=f'{rp - rb:+.{DEC}f} vs. base total',
              delta_color='inverse')
    sp, sbase = f['Puntaje_Satisfaccion'].mean(), df['Puntaje_Satisfaccion'].mean()
    k4.metric('Satisfacción promedio', f'{sp:.{DEC}f} / 5', delta=f'{sp - sbase:+.{DEC}f} vs. base total')

    k5, k6, k7, k8 = st.columns(4)
    k5.metric('Gasto total (USD)', f"{f['Gasto_Total_USD'].sum():,.{DEC}f}")
    k6.metric('Frecuencia media (pedidos)', f"{f['Frecuencia_Compras'].mean():.{DEC}f}")
    k7.metric('Antigüedad media (meses)', f"{f['Antiguedad_Meses'].mean():.{DEC}f}")
    k8.metric('Clientes satisfechos (≥ 4)', f"{(f['Puntaje_Satisfaccion'] >= 4).mean() * 100:.{DEC}f} %")

    # --- Tabla comparativa por clúster (con descripción y oferta) ---
    st.subheader('Comparativo por clúster')
    t = (f.groupby('Cluster')
          .agg(Clientes=('Cluster', 'size'),
               Gasto_total=('Gasto_Total_USD', 'sum'),
               Gasto_prom=('Gasto_Total_USD', 'mean'),
               Recencia=('Recencia_Dias', 'mean'),
               Frecuencia=('Frecuencia_Compras', 'mean'),
               Satisfaccion=('Puntaje_Satisfaccion', 'mean'))
          .reset_index())
    t['pct_clientes'] = t['Clientes'] / len(f) * 100
    t['pct_gasto'] = t['Gasto_total'] / t['Gasto_total'].sum() * 100
    t['Segmento'] = t['Cluster'].map(lambda c: perfiles[c]['nombre'])
    t['Descripción del perfil'] = t['Cluster'].map(lambda c: perfiles[c]['descripcion'])
    t['Oferta comercial recomendada'] = t['Cluster'].map(lambda c: perfiles[c]['oferta'])

    vista = t.rename(columns={'Cluster': 'Clúster', 'Gasto_prom': 'Gasto prom. (USD)',
                              'Recencia': 'Recencia prom. (días)', 'Frecuencia': 'Frecuencia prom.',
                              'Satisfaccion': 'Satisfacción prom.', 'pct_clientes': '% clientes',
                              'pct_gasto': '% del gasto'})
    vista = vista[['Clúster', 'Segmento', 'Clientes', '% clientes', '% del gasto', 'Gasto prom. (USD)',
                   'Recencia prom. (días)', 'Frecuencia prom.', 'Satisfacción prom.',
                   'Descripción del perfil', 'Oferta comercial recomendada']].round(DEC)
    st.table(vista.set_index('Clúster'))   # st.table ajusta el texto largo: se lee completo

    # --- Composición y concentración del valor ---
    st.subheader('Composición de los segmentos')
    c_izq, c_der = st.columns([3, 2])

    with c_izq:
        ver = st.radio('Ver por', list(DIMENSIONES), horizontal=True)
        en_pct = st.checkbox('Mostrar como % dentro de cada categoría', value=False)
        col = DIMENSIONES[ver]
        comp = f.groupby([col, 'Segmento']).size().reset_index(name='Clientes')
        if en_pct:
            comp['Clientes'] = comp['Clientes'] / comp.groupby(col)['Clientes'].transform('sum') * 100
        fig = px.bar(comp, x=col, y='Clientes', color='Segmento', barmode='stack',
                     color_discrete_map=COLOR, category_orders={'Segmento': ORDEN},
                     labels={col: ver, 'Clientes': '% de clientes' if en_pct else 'Clientes'})
        fig.update_layout(legend_title_text='', margin=dict(t=30, b=10))
        st.plotly_chart(fig)

    with c_der:
        st.markdown('**Concentración del valor: % de clientes vs. % del gasto**')
        conc = t[['Segmento', 'pct_clientes', 'pct_gasto']].melt(
            id_vars='Segmento', var_name='Indicador', value_name='Porcentaje')
        conc['Indicador'] = conc['Indicador'].map({'pct_clientes': '% de clientes', 'pct_gasto': '% del gasto'})
        fig2 = px.bar(conc, x='Porcentaje', y='Segmento', color='Indicador', barmode='group',
                      orientation='h', category_orders={'Segmento': ORDEN[::-1]},
                      color_discrete_sequence=['#9AA5B1', '#1F3A5F'])
        fig2.update_layout(legend_title_text='', margin=dict(t=30, b=10), yaxis_title='')
        st.plotly_chart(fig2)

# ------------------------------------------------------------------
# TAB 2: Perfiles y ofertas (apoyo para la sustentación)
# ------------------------------------------------------------------
with tab2:
    st.subheader('Perfil de cada segmento y oferta comercial')
    for pos, cid in enumerate(sorted(perfiles)):
        p = perfiles[cid]
        g = f[f['Cluster'] == cid]
        with st.expander(f"{p['nombre']} · {len(g):,} clientes", expanded=(pos == 0)):
            if g.empty:
                st.caption('Sin clientes con los filtros actuales.')
                continue
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Gasto promedio (USD)', f"{g['Gasto_Total_USD'].mean():,.{DEC}f}")
            m2.metric('Recencia media (días)', f"{g['Recencia_Dias'].mean():.{DEC}f}")
            m3.metric('Frecuencia media', f"{g['Frecuencia_Compras'].mean():.{DEC}f}")
            m4.metric('Satisfacción', f"{g['Puntaje_Satisfaccion'].mean():.{DEC}f} / 5")
            st.markdown('**Perfil de comportamiento**')
            st.write(p['descripcion'])
            st.info(f"**Oferta comercial recomendada:** {p['oferta']}")

    st.subheader('Perfil relativo de los segmentos')
    st.caption('Promedio de cada variable reescalado entre segmentos: 0 = el valor más bajo, 1 = el más alto.')
    medias = f.groupby('Segmento')[FEATURES].mean()
    medias = medias.reindex([n for n in ORDEN if n in medias.index])
    rango = (medias.max() - medias.min()).replace(0, 1)
    rel = ((medias - medias.min()) / rango).rename(columns=ETIQUETAS)
    fig3 = px.imshow(rel, color_continuous_scale='Blues', aspect='auto', text_auto=f'.{DEC}f', zmin=0, zmax=1)
    fig3.update_layout(coloraxis_showscale=False, xaxis_title='', yaxis_title='', margin=dict(t=20, b=10))
    st.plotly_chart(fig3)

# ------------------------------------------------------------------
# TAB 3: Detalle
# ------------------------------------------------------------------
with tab3:
    st.caption(f'{len(f):,} clientes según los filtros actuales. Puedes descargarlos desde el panel lateral.')
    st.dataframe(f, hide_index=True)
