import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os

# Configuración de la página
st.set_page_config(
    page_title="Hierarchical Forecast Analytics | Backtesting",
    page_icon="📈",
    layout="wide"
)

# --- FUNCIÓN AUXILIAR DE COLOR ---
def hex_to_rgba(hex_color, opacity=0.35):
    """Convierte un color Hex a RGBA para las sombras de los intervalos"""
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{opacity})"

# --- CARGA DE DATOS ---
@st.cache_data
def load_all_data(file_path):
    if not os.path.exists(file_path):
        return None
    try:
        data = pd.read_excel(file_path, sheet_name=None)
        # Estandarizar fechas y tipos numéricos
        for name in data.keys():
            df = data[name]
            if 'ds' in df.columns:
                df['ds'] = pd.to_datetime(df['ds'])
            if 'nivel' in df.columns:
                df['nivel'] = pd.to_numeric(df['nivel'], errors='coerce')
            if 'value' in df.columns:
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
            data[name] = df
        return data
    except Exception as e:
        st.error(f"Error cargando Excel: {e}")
        return None

# Definición de ruta
base_path = os.path.dirname(os.path.abspath(__file__))
excel_path = os.path.join(os.path.dirname(base_path), "src", "output.xlsx")
if not os.path.exists(excel_path):
    excel_path = os.path.join(base_path, "output.xlsx") # Fallback local

sheets = load_all_data(excel_path)

if sheets:
    df_out = sheets['out_sample']
    df_in = sheets['in_sample']
    df_inter = sheets['intervalos_reconciliador']
    df_err_p = sheets['errores_puntual']
    df_err_i = sheets['errores_intervalo']

    # Crear "full_name" en df_inter para cruzar fácil con el filtro
    df_inter['reconciler'] = df_inter['reconciler'].fillna('base')
    df_inter['full_name'] = df_inter.apply(
        lambda x: f"{x['modelo']}/{x['reconciler']}" if x['reconciler'] != 'base' else x['modelo'], axis=1
    )

    # --- SIDEBAR ---
    st.sidebar.header("🔍 Filtros de Selección")
    
    # 1. Nodo
    all_nodes = sorted(df_out['unique_id'].unique())
    selected_node = st.sidebar.selectbox("Nodo de la Jerarquía", all_nodes)

    st.sidebar.divider()

    # 2. Horizonte (Backtesting)
    if 'horizonte' in df_out.columns:
        horizons = sorted(df_out['horizonte'].unique().tolist())
        selected_horizons = st.sidebar.multiselect("Horizonte de Forecast (h)", horizons, default=[horizons[-1]])
    else:
        selected_horizons = [1] # Fallback por si no existe
        df_out['horizonte'] = 1; df_in['horizonte'] = 1; df_inter['horizonte'] = 1
        df_err_p['horizonte'] = 1; df_err_i['horizonte'] = 1

    # 3. Modelos Puros (Filtramos variables de intervalo de las columnas)
    exclude_cols = ['unique_id', 'ds', 'y', 'horizonte']
    clean_models =[c for c in df_out.columns if c not in exclude_cols and "-lo-" not in c and "-hi-" not in c]
    selected_models = st.sidebar.multiselect("Modelos / Reconciliadores", clean_models, default=clean_models[:1])

    # 4. Configuración de Intervalos
    methods = sorted(df_inter['intervalo'].dropna().unique().tolist())
    selected_method = st.sidebar.selectbox("Método de Intervalo", methods)

    levels = sorted(df_inter['nivel'].dropna().unique().tolist())
    selected_level = st.sidebar.selectbox("Nivel de Confianza (α)", levels)

    # --- PROCESAMIENTO DE SERIES ---
    # Línea Histórica Única (Uniendo in y out y quitando duplicados de fechas)
    real_data = pd.concat([
        df_in[df_in['unique_id'] == selected_node][['ds', 'y']],
        df_out[df_out['unique_id'] == selected_node][['ds', 'y']]
    ]).drop_duplicates(subset=['ds']).dropna(subset=['y']).sort_values('ds')

    # --- DASHBOARD ---
    st.title(f"📈 Análisis Backtesting: {selected_node}")
    
    tab1, tab2 = st.tabs(["📊 Series Temporales", "📉 Análisis de Errores"])

    with tab1:
        col_chart, col_metrics = st.columns([3, 1])

        with col_chart:
            fig = go.Figure()

            # 1. LÍNEA REAL COMPLETA
            fig.add_trace(go.Scatter(
                x=real_data['ds'], y=real_data['y'],
                name="Real (Histórico + Test)", 
                mode="lines+markers",
                line=dict(color="#212529", width=2.5),
                marker=dict(symbol="circle", size=4)
            ))

            # Paleta de colores para las combinaciones (h, modelo)
            hex_colors =['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22']
            color_idx = 0
            
            for h in selected_horizons:
                node_out_h = df_out[(df_out['unique_id'] == selected_node) & (df_out['horizonte'] == h)].sort_values('ds')
                node_in_h = df_in[(df_in['unique_id'] == selected_node) & (df_in['horizonte'] == h)].sort_values('ds')
                
                # In-Sample Fit (Mostramos solo el primero para no sobrecargar si hay varios h)
                if not node_in_h.empty and len(selected_models) > 0:
                    base_m = selected_models[0].split('/')[0]
                    if base_m in node_in_h.columns:
                        fig.add_trace(go.Scatter(
                            x=node_in_h['ds'], y=node_in_h[base_m],
                            name=f"Fit {base_m} (h={h})", 
                            mode="lines",
                            line=dict(dash="dot", width=1.5),
                            opacity=0.4
                        ))
                
                for model_name in selected_models:
                    color = hex_colors[color_idx % len(hex_colors)]
                    color_idx += 1
                    
                    # --- Sombra de Intervalo de Confianza ---
                    if selected_level is not None:
                        mask = (
                            (df_inter['unique_id'] == selected_node) &
                            (df_inter['horizonte'] == h) &
                            (df_inter['full_name'] == model_name) &
                            (df_inter['intervalo'] == selected_method) &
                            (df_inter['nivel'] == float(selected_level)) 
                        )
                        node_inter = df_inter[mask]

                        if not node_inter.empty:
                            lo_data = node_inter[node_inter['bound'] == 'lo'].sort_values('ds')
                            hi_data = node_inter[node_inter['bound'] == 'hi'].sort_values('ds')
                            
                            if not lo_data.empty and not hi_data.empty:
                                fig.add_trace(go.Scatter(
                                    x=pd.concat([hi_data['ds'], lo_data['ds'][::-1]]),
                                    y=pd.concat([hi_data['value'], lo_data['value'][::-1]]),
                                    fill='toself',
                                    fillcolor=hex_to_rgba(color, 0.30),
                                    line=dict(color='rgba(255,255,255,0)'),
                                    name=f"IC {model_name} (h={h})",
                                    showlegend=True
                                ))

                    # --- Línea de Forecast Puntual ---
                    if model_name in node_out_h.columns:
                        fig.add_trace(go.Scatter(
                            x=node_out_h['ds'], y=node_out_h[model_name],
                            name=f"FCST {model_name} (h={h})",
                            mode="lines+markers",
                            line=dict(color=color, width=2.5, dash="dash"),
                            marker=dict(symbol="square", size=6)
                        ))

            fig.update_layout(
                hovermode="x unified",
                xaxis=dict(title="Fecha", gridcolor="#f0f0f0"),
                yaxis=dict(title="Unidades", gridcolor="#f0f0f0"),
                legend=dict(orientation="h", y=-0.2),
                height=650,
                plot_bgcolor="white",
                margin=dict(l=20, r=20, t=30, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_metrics:
            st.subheader("🎯 Resumen")
            
            # --- Métricas Puntuales ---
            st.markdown("**Error Puntual (Out-Sample)**")
            m_p = df_err_p[
                (df_err_p['unique_id'] == selected_node) & 
                (df_err_p['tipo'] == 'out_sample') &
                (df_err_p['horizonte'].isin(selected_horizons))
            ].copy()
            
            if not m_p.empty:
                m_p['full_name'] = m_p.apply(lambda x: f"{x['modelo']}/{x['reconciler']}" if x['reconciler'] != 'base' else x['modelo'], axis=1)
                m_p = m_p[m_p['full_name'].isin(selected_models)]
                
                if not m_p.empty:
                    st.dataframe(
                        m_p[['horizonte', 'reconciler', 'error_tipo', 'valor']].style.format({"valor": "{:.3f}"}), 
                        hide_index=True, use_container_width=True
                    )
                else:
                    st.caption("No hay métricas para los modelos seleccionados.")

            # --- Métricas de Intervalo (+ CRPS) ---
            st.markdown(f"**Métricas Probabilísticas**")
            st.caption(f"({selected_method} @ {selected_level})")
            
            if selected_level is not None:
                m_i = df_err_i[
                    (df_err_i['unique_id'] == selected_node) & 
                    (df_err_i['intervalo'] == selected_method) & 
                    (df_err_i['nivel'] == float(selected_level)) &
                    (df_err_i['horizonte'].isin(selected_horizons))
                ].copy()
                
                short_names = [m.split('/')[-1] if '/' in m else 'base' for m in selected_models]
                m_i = m_i[m_i['reconciler'].isin(short_names)]
                
                if not m_i.empty:
                    # Mostrar las columnas incluyendo CRPS y Horizonte
                    cols_to_show =['horizonte', 'reconciler', 'winkler', 'coverage']
                    if 'crps' in m_i.columns:
                        cols_to_show.insert(2, 'crps')
                        
                    format_dict = {"winkler": "{:.1f}", "coverage": "{:.1%}"}
                    if 'crps' in m_i.columns:
                        format_dict["crps"] = "{:.3f}"
                        
                    st.dataframe(
                        m_i[cols_to_show].style.format(format_dict), 
                        hide_index=True, use_container_width=True
                    )
                else:
                    st.caption("No hay datos probabilísticos para estos parámetros.")

    with tab2:
        st.subheader("📊 Comparativa de Errores por Horizonte")
        
        col_type, col_metric = st.columns(2)
        with col_type:
            tipo_metrica = st.radio("Familia de Métricas",["Puntual (Out-Sample)", "Probabilística (Intervalos)"])
            
        with col_metric:
            if "Puntual" in tipo_metrica:
                metric_choice = st.selectbox("Métrica Específica", df_err_p['error_tipo'].unique())
                comp_df = df_err_p[
                    (df_err_p['unique_id'] == selected_node) & 
                    (df_err_p['error_tipo'] == metric_choice) &
                    (df_err_p['tipo'] == 'out_sample') &
                    (df_err_p['horizonte'].isin(selected_horizons))
                ]
                y_val = 'valor'
            else:
                available_prob_metrics = ["winkler", "coverage"]
                if 'crps' in df_err_i.columns:
                    available_prob_metrics.insert(0, "crps")
                metric_choice = st.selectbox("Métrica Específica", available_prob_metrics)
                
                comp_df = df_err_i[
                    (df_err_i['unique_id'] == selected_node) & 
                    (df_err_i['intervalo'] == selected_method) &
                    (df_err_i['nivel'] == float(selected_level)) &
                    (df_err_i['horizonte'].isin(selected_horizons))
                ]
                y_val = metric_choice

        if not comp_df.empty:
            fig_bar = go.Figure()
            
            # Agrupar barras por horizonte h
            for h in selected_horizons:
                c_df = comp_df[comp_df['horizonte'] == h]
                if not c_df.empty:
                    text_vals = (c_df[y_val]*100).round(1).astype(str) + '%' if metric_choice == 'coverage' else c_df[y_val].round(3)
                    
                    fig_bar.add_trace(go.Bar(
                        x=c_df['reconciler'], 
                        y=c_df[y_val], 
                        name=f"Horizonte (h={h})",
                        text=text_vals,
                        textposition='auto'
                    ))

            fig_bar.update_layout(
                barmode='group',
                template="plotly_white", 
                height=500, 
                title=f"Rendimiento según: {metric_choice.upper()}"
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Sin datos para graficar con la configuración actual.")

else:
    st.error("❌ No se pudo cargar el archivo Excel. Verifica la ruta.")