import os
import time
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# Configuração da página
st.set_page_config(
    page_title="BioAge AI — Predição de Idade Biológica Funcional",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Caminhos dos artefatos
MODEL_PATH = os.path.join("models", "rf_bioage_pipeline_v1.joblib")
DATA_PATH = os.path.join("data", "nhanes_cleaned.csv")


@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH):
        return None, None
    bundle = joblib.load(MODEL_PATH)
    df_ref = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else None
    return bundle, df_ref


bundle, df_ref = load_artifacts()

# ==================== BARRA LATERAL (ENTRADA DOS 9 BIOMARCADORES) ====================
st.sidebar.title("Painel de Exames (9 Biomarcadores)")
if bundle is not None:
    st.sidebar.success(f"Modelo Campeão: {bundle.get('model_name', 'Random Forest')} (R² = 0,86)")
else:
    st.sidebar.error("Modelo não encontrado! Rode 'python src/train_models_sprint2.py' antes.")

with st.sidebar.form("form_biomarcadores"):
    idade_cron = st.number_input("Idade Cronológica (anos):", min_value=20.0, max_value=84.0, value=46.0, step=1.0)
    glicose = st.number_input("Glicemia de Jejum (mg/dL):", min_value=50.0, max_value=450.0, value=88.0, step=1.0)
    pcr = st.number_input("Proteína C-Reativa - PCR (mg/dL):", min_value=0.01, max_value=15.0, value=0.09, step=0.01, format="%.2f")
    albumina = st.number_input("Albumina Sérica (g/dL):", min_value=2.0, max_value=6.0, value=4.60, step=0.05, format="%.2f")
    creatinina = st.number_input("Creatinina Sérica (mg/dL):", min_value=0.2, max_value=8.0, value=0.85, step=0.05, format="%.2f")
    fosfatase = st.number_input("Fosfatase Alcalina (U/L):", min_value=15.0, max_value=400.0, value=58.0, step=1.0)
    leucocitos = st.number_input("Leucócitos Totais (10³/µL):", min_value=1.5, max_value=30.0, value=5.90, step=0.1, format="%.2f")
    linfocitos = st.number_input("Percentual de Linfócitos (%):", min_value=5.0, max_value=70.0, value=34.0, step=0.5, format="%.1f")
    vcm = st.number_input("Volume Corpuscular Médio - VCM (fL):", min_value=55.0, max_value=120.0, value=88.5, step=0.5, format="%.1f")
    rdw = st.number_input("Amplitude Eritrocitária - RDW (%):", min_value=9.0, max_value=30.0, value=12.1, step=0.1, format="%.1f")

    calcular_btn = st.form_submit_button("Calcular Idade Biológica & SHAP", type="primary", use_container_width=True)

# ==================== ÁREA PRINCIPAL (SINGLE PATIENT VIEW) ====================
st.title("Single Patient View — Triagem de Senescência Funcional")
st.caption("Inferência em Tempo Real via Random Forest Pipeline + Explicabilidade SHAP (CDC/NHANES 2017–2018)")

# Trava Ética de Governança Clínica (Requisito 3.3 / RF07)
st.warning(
    "**AVISO ÉTICO E DE GOVERNANÇA CLÍNICA (RF07):** Esta aplicação realiza triagem estatística preventiva baseada "
    "nos microdados populacionais do CDC/NHANES. **Não constitui diagnóstico médico, laudo clínico ou prescrição terapêutica.** "
    "A interpretação clínica deve ser realizada exclusivamente por profissional de saúde habilitado."
)

if bundle is None:
    st.stop()

# Montar DataFrame de entrada na ordem exata das features do treinamento
input_dict = {
    "glicose_mg_dl": glicose,
    "pcr_mg_dl": pcr,
    "albumina_g_dl": albumina,
    "creatinina_mg_dl": creatinina,
    "fosfatase_alc_u_l": fosfatase,
    "leucocitos_mil_ul": leucocitos,
    "linfocitos_pct": linfocitos,
    "vcm_fl": vcm,
    "rdw_pct": rdw,
}
feature_names = bundle["feature_names"]
X_patient = pd.DataFrame([[input_dict[col] for col in feature_names]], columns=feature_names)

# Executar predição e explicabilidade SHAP medindo latência real
t0 = time.perf_counter()
pipeline = bundle["pipeline"]
idade_predita = float(pipeline.predict(X_patient)[0])
delta_idade = idade_predita - idade_cron

X_trans = pipeline[:-1].transform(X_patient)
regressor = pipeline.named_steps["regressor"]

if HAS_SHAP:
    explainer = shap.TreeExplainer(regressor)
    shap_vals = explainer.shap_values(X_trans)[0]
    base_value = float(np.atleast_1d(explainer.expected_value)[0])
else:
    # Fallback proporcional caso shap não esteja instalado
    importances = regressor.feature_importances_
    shap_vals = (importances / importances.sum()) * (idade_predita - 48.22)
    base_value = 48.22

latencia_ms = (time.perf_counter() - t0) * 1000.0

# ==================== KPI CARDS (REQUISITO 3.1) ====================
col1, col2, col3, col4 = st.columns(4)
mae_ref = 4.59

with col1:
    st.metric(label="Idade Cronológica Civil", value=f"{idade_cron:.1f} anos", delta="Linha de base informada", delta_color="off")

with col2:
    st.metric(
        label="Idade Biológica Estimada",
        value=f"{idade_predita:.1f} anos",
        delta=f"IC (±MAE): [{idade_predita - mae_ref:.1f} – {idade_predita + mae_ref:.1f}]",
        delta_color="off",
    )

with col3:
    status_delta = "Senescência Desacelerada" if delta_idade < -1.0 else ("Senescência Acelerada" if delta_idade > 1.0 else "Alinhada à Idade Civil")
    st.metric(
        label="Desvio Residual (ΔIdade)",
        value=f"{delta_idade:+.1f} anos",
        delta=status_delta,
        delta_color="inverse",
    )

with col4:
    st.metric(
        label="Latência (Predição + SHAP)",
        value=f"{latencia_ms:.1f} ms",
        delta="Meta SMART (< 2.000 ms)",
        delta_color="normal",
    )

st.divider()

# ==================== GRÁFICOS INTERATIVOS PLOTLY & SHAP (REQUISITO 3.2) ====================
label_map = {
    "glicose_mg_dl": "Glicemia",
    "pcr_mg_dl": "PCR",
    "albumina_g_dl": "Albumina",
    "creatinina_mg_dl": "Creatinina",
    "fosfatase_alc_u_l": "Fosf. Alcalina",
    "leucocitos_mil_ul": "Leucócitos",
    "linfocitos_pct": "Linfócitos (%)",
    "vcm_fl": "VCM",
    "rdw_pct": "RDW",
}
readable_labels = [label_map.get(c, c) for c in feature_names]

g_col1, g_col2 = st.columns(2)

# Gráfico 1: Perfil Comparativo vs Coorte NHANES (Z-score)
with g_col1:
    st.subheader("Perfil Comparativo vs. Coorte NHANES (Plotly)")
    if df_ref is not None:
        medians = df_ref[feature_names].median()
        stds = df_ref[feature_names].std().replace(0, 1)
        z_scores = ((X_patient.iloc[0] - medians) / stds).values
    else:
        z_scores = X_trans[0]

    # Para albumina e linfócitos, valores maiores costumam ser protetores; para os demais, valores menores são melhores
    colors_z = []
    for col, z in zip(feature_names, z_scores):
        if col in ("albumina_g_dl", "linfocitos_pct"):
            colors_z.append("#10B981" if z >= 0 else "#EF4444")
        else:
            colors_z.append("#10B981" if z <= 0 else "#EF4444")

    fig_z = go.Figure(
        go.Bar(
            x=z_scores,
            y=readable_labels,
            orientation="h",
            marker_color=colors_z,
            text=[f"{z:+.2f}σ" for z in z_scores],
            textposition="outside",
        )
    )
    fig_z.update_layout(
        xaxis_title="Desvio Padronizado (z-score frente à mediana NHANES)",
        yaxis=dict(autorange="reversed"),
        height=390,
        margin=dict(l=10, r=35, t=20, b=40),
    )
    fig_z.add_vline(x=0, line_dash="dash", line_color="#64748B")
    st.plotly_chart(fig_z, use_container_width=True)

# Gráfico 2: Decomposição Individual SHAP (Contribuição em Anos)
with g_col2:
    st.subheader("Decomposição Individual SHAP (Impacto em Anos)")
    order_idx = np.argsort(np.abs(shap_vals))
    sorted_labels = [readable_labels[i] for i in order_idx]
    sorted_shap = shap_vals[order_idx]
    colors_shap = ["#2563EB" if v < 0 else "#F43F5E" for v in sorted_shap]

    fig_shap = go.Figure(
        go.Bar(
            x=sorted_shap,
            y=sorted_labels,
            orientation="h",
            marker_color=colors_shap,
            text=[f"{v:+.2f} anos" for v in sorted_shap],
            textposition="outside",
        )
    )
    fig_shap.update_layout(
        xaxis_title=f"Contribuição em Anos (Base: {base_value:.1f} → Predita: {idade_predita:.1f} anos)",
        height=390,
        margin=dict(l=10, r=45, t=20, b=40),
    )
    fig_shap.add_vline(x=0, line_color="#64748B")
    st.plotly_chart(fig_shap, use_container_width=True)

# Tabela recolhível com a coorte de referência (Ajuste de rota da Sprint 3)
if df_ref is not None:
    with st.expander("Visualizar Base Saneada de Referência (CDC/NHANES 2017–2018 | N = 6.420)"):
        st.dataframe(df_ref.head(100), use_container_width=True)
