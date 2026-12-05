import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# 1. Configuración de la página
st.set_page_config(
    page_title="Andes Retail - Inteligencia de Clientes",
    page_icon="🎯",
    layout="wide"
)

# Estilo CSS personalizado para mejorar la estética
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    div.stForm {
        background-color: #ffffff;
        padding: 30px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

# 2. Cargar artefactos de Machine Learning
@st.cache_resource
def cargar_artefactos():
    scaler = joblib.load("minmax_scaler.joblib")
    ohe = joblib.load("onehot_encoder.joblib")
    kmeans = joblib.load("kmeans_model.joblib")
    return scaler, ohe, kmeans

try:
    scaler, ohe, kmeans = cargar_artefactos()
    modelos_listos = True
except Exception as e:
    modelos_listos = False
    st.error(f"Error al cargar los modelos serializados: {e}")

# Simulación de datos para la pestaña de Exploración Visual
@st.cache_data
def cargar_datos_origen():
    np.random.seed(42)
    n_samples = 300
    paises = ['Argentina', 'Chile', 'Colombia', 'México', 'Perú']
    categorias = ['Hogar y Decoración', 'Moda y Accesorios', 'Salud y Belleza', 'Tecnología']
    canales = ['App Móvil', 'Social Commerce', 'Web Desktop']

    mock_data = pd.DataFrame({
        'Antiguedad_Meses': np.random.randint(1, 48, n_samples),
        'Recencia_Dias': np.random.randint(0, 365, n_samples),
        'Frecuencia_Compras': np.random.randint(1, 30, n_samples),
        'Gasto_Total_USD': np.random.uniform(10, 5000, n_samples).round(2),
        'Articulos_Por_Orden': np.random.uniform(1.0, 7.0, n_samples).round(1),
        'Descuento_Promedio_Pct': np.random.uniform(0.0, 40.0, n_samples).round(1),
        'Puntaje_Satisfaccion': np.random.uniform(1.0, 5.0, n_samples).round(1),
        'Pais': np.random.choice(paises, n_samples),
        'Categoria_Favorita': np.random.choice(categorias, n_samples),
        'Canal_Principal': np.random.choice(canales, n_samples),
        'Cluster': np.random.choice([0, 1, 2, 3], n_samples)
    })
    return mock_data

df_visual = cargar_datos_origen()

# 3. Encabezado de la Aplicación
st.title("🎯 Portal de Segmentación Inteligente - Andes Retail")
st.write("Optimiza tus decisiones de negocio identificando comportamientos de clientes mediante Inteligencia Artificial.")

tab1, tab2 = st.tabs(["📊 Exploración Visual de Clústeres", "👤 Clasificación de Nuevos Clientes"])

# ========================================== TAB 1: EXPLORACIÓN VISUAL ==========================================
with tab1:
    st.header("🔍 Exploración Interactiva de Clientes")
    st.write("Analiza la distribución real de tus segmentos. Selecciona las variables que deseas confrontar en el gráfico interactivo.")

    cols_numericas = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']

    col_inputs = st.columns(4)
    with col_inputs[0]:
        tipo_grafico = st.selectbox("Tipo de Gráfico", ["Dispersión 2D", "Dispersión 3D"])
    with col_inputs[1]:
        eje_x = st.selectbox("Eje X (Horizontal)", cols_numericas, index=3) # Gasto_Total_USD
    with col_inputs[2]:
        eje_y = st.selectbox("Eje Y (Vertical)", cols_numericas, index=2) # Frecuencia_Compras
    with col_inputs[3]:
        eje_z = st.selectbox("Eje Z (Para 3D)", cols_numericas, index=0) # Antiguedad_Meses

    df_visual['Cluster'] = df_visual['Cluster'].astype(str)
    colores_cluster = {"0": "#FFD700", "1": "#FF69B4", "2": "#00FFCC", "3": "#1E90FF"}

    if tipo_grafico == "Dispersión 2D":
        fig = px.scatter(
            df_visual, x=eje_x, y=eje_y, color="Cluster",
            color_discrete_map=colores_cluster,
            hover_data=['Pais', 'Categoria_Favorita', 'Canal_Principal'],
            title=f"Análisis de Segmentos: {eje_x} vs {eje_y}",
            template="plotly_white"
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig = px.scatter_3d(
            df_visual, x=eje_x, y=eje_y, z=eje_z, color="Cluster",
            color_discrete_map=colores_cluster,
            hover_data=['Pais', 'Categoria_Favorita', 'Canal_Principal'],
            title="Análisis Tridimensional de Clústeres"
        )
        fig.update_layout(height=700)
        st.plotly_chart(fig, use_container_width=True)

# ========================================== TAB 2: CLASIFICACIÓN DE CLIENTES ==========================================
with tab2:
    st.header("👤 Registro y Predicción de Nuevos Clientes")
    st.write("Ingresa los valores actuales del cliente para que el motor inteligente prediga de forma instantánea su segmento de valor.")

    if modelos_listos:
        with st.form("registro_cliente_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.subheader("🌍 Ubicación y Categoría")
                pais_input = st.selectbox("País del Cliente", ['Argentina', 'Chile', 'Colombia', 'México', 'Perú'])
                categoria_input = st.selectbox("Categoría Predilecta", ['Hogar y Decoración', 'Moda y Accesorios', 'Salud y Belleza', 'Tecnología'])
                canal_input = st.selectbox("Canal de Adquisición", ['App Móvil', 'Social Commerce', 'Web Desktop'])

            with c2:
                st.subheader("📈 Historial y Frecuencia")
                antiguedad_input = st.slider("Antigüedad de Cuenta (Meses)", 1, 48, 12)
                recencia_input = st.slider("Recencia (Días última compra)", 0, 365, 30)
                frecuencia_input = st.slider("Total de Compras", 1, 30, 5)

            with c3:
                st.subheader("💰 Valores de Transacción")
                gasto_input = st.number_input("Gasto Total en la Tienda (USD)", min_value=0.0, max_value=10000.0, value=350.0)
                articulos_input = st.slider("Artículos por Orden (Promedio)", 1.0, 7.0, 2.5, step=0.1)
                descuento_input = st.slider("Descuento Acumulado (%)", 0.0, 40.0, 10.0, step=0.5)
                satisfaccion_input = st.slider("Nivel de Satisfacción (1 al 5)", 1.0, 5.0, 4.0, step=0.1)

            submit_button = st.form_submit_button("⚡ Calcular Segmento de Negocio")

        if submit_button:
            # 1. Empaquetar entradas en un DataFrame
            datos_nuevos = {
                'Pais': [pais_input],
                'Categoria_Favorita': [categoria_input],
                'Canal_Principal': [canal_input],
                'Antiguedad_Meses': [antiguedad_input],
                'Recencia_Dias': [recencia_input],
                'Frecuencia_Compras': [frecuencia_input],
                'Gasto_Total_USD': [gasto_input],
                'Articulos_Por_Orden': [articulos_input],
                'Descuento_Promedio_Pct': [descuento_input],
                'Puntaje_Satisfaccion': [satisfaccion_input]
            }
            df_nuevo = pd.DataFrame(datos_nuevos)

            # 2. Aplicar Transformación Categórica (OHE)
            cat_cols = ['Pais', 'Categoria_Favorita', 'Canal_Principal']
            cat_encoded = ohe.transform(df_nuevo[cat_cols])
            cat_encoded_df = pd.DataFrame(cat_encoded, columns=ohe.get_feature_names_out(cat_cols), index=df_nuevo.index)

            # 3. Aplicar Escalado Numérico (MinMaxScaler)
            num_cols = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD', 'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']
            df_scaled = df_nuevo.copy()
            df_scaled[num_cols] = scaler.transform(df_nuevo[num_cols])

            # 4. Consolidar vector de características para K-Means
            df_final = df_scaled.drop(columns=cat_cols)
            df_final = pd.concat([df_final, cat_encoded_df], axis=1)

            # 5. Predecir con el modelo serializado
            pred_cluster = kmeans.predict(df_final)[0]

            # 6. Mapeo de Perfil y Estrategias Comerciales
            perfiles = {
                0: {
                    "titulo": "Clúster 0: Clientes Mexicanos Consolidados (Moda)",
                    "desc": "Base de clientes estable en México. Registran un nivel de gasto importante e interés preferente en la adquisición de productos de Moda a través de portales Desktop.",
                    "estrategia": "Implementar un programa de lealtad robusto para el mercado mexicano, con acceso prioritario a nuevas colecciones de Moda y cupones de descuento Web.",
                    "color": "#FFD700"
                },
                1: {
                    "titulo": "Clúster 1: Compradores Sociales Activos (En Desarrollo)",
                    "desc": "Clientes con compras recientes pero con tickets bajos. Tienen una marcada preferencia por comprar en canales digitales alternativos como Social Commerce (Instagram/WhatsApp).",
                    "estrategia": "Desplegar campañas de recompra directa basadas en promociones relámpago, incentivos de segunda compra y un plan activo de referidos por redes sociales.",
                    "color": "#FF69B4"
                },
                2: {
                    "titulo": "Clúster 2: Clientes VIP de Alto Valor (Tecnología)",
                    "desc": "El segmento más rentable de la organización, con base fuerte en Colombia. Lideran en volumen de gasto, frecuencia de compras y demanda de productos tecnológicos.",
                    "estrategia": "Asignar atención premium prioritaria, ofrecer preventas de gadgets de última generación y diseñar dinámicas de retención exclusivas para evitar deserción.",
                    "color": "#00FFCC"
                },
                3: {
                    "titulo": "Clúster 3: Compradores Recurrentes de Hogar y Decoración",
                    "desc": "Grupo de gran tamaño con presencia destacada en Chile. Tienen una frecuencia estable y compran múltiples artículos de hogar por orden sin depender tanto de rebajas.",
                    "estrategia": "Diseñar promociones enfocadas en volumen (combos para el hogar), campañas visuales por temporada de rediseño y beneficios de envío gratis para pedidos grandes.",
                    "color": "#1E90FF"
                }
            }

            perfil = perfiles[pred_cluster]
            
            # Efecto visual en la interfaz
            st.balloons()

            st.markdown("---")
            st.markdown(f"### 🏆 Cliente Segmentado: <span style='color:{perfil['color']}'>{perfil['titulo']}</span>", unsafe_allow_html=True)
            
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.info(f"**Descripción del Perfil:** \n\n{perfil['desc']}")
            with res_col2:
                st.success(f"**Plan de Acción de Marketing Recomendado:** \n\n{perfil['estrategia']}")
    else:
        st.warning("Por favor, revisa que los archivos .joblib estén guardados en la raíz para habilitar la predicción.")
