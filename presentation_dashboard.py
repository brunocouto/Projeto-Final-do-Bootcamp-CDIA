import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import textwrap
import re

# Monkey patch: normalizar indentação em todas as strings passadas para st.markdown
_original_st_markdown = st.markdown

def _dedented_markdown(body, *args, **kwargs):
    if isinstance(body, str):
        s = textwrap.dedent(body).lstrip('\n')
        # Remover indentação inicial de 4+ espaços antes de tags HTML, para evitar blocos de código em Markdown
        s = re.sub(r'^(?:[ ]{4,})(?=<)', '', s, flags=re.MULTILINE)
        body = s
    return _original_st_markdown(body, *args, **kwargs)

st.markdown = _dedented_markdown

# Adicionar o diretório src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from data.database_manager import DatabaseManager
    from ml.pipeline import MLPipeline
    from ml.baseline_model import BaselineModel
    from ml.random_forest_model import RandomForestModel
    from ml.gradient_boosting_model import GradientBoostingModel
    from config import get_threshold_config
except ImportError as e:
    st.error(f"Erro de importação: {e}")
    # Definir classes vazias para evitar erros
    class DatabaseManager:
        def __init__(self):
            self.is_initialized = False
        def get_table(self, name):
            return pd.DataFrame()

    def get_threshold_config():
        return {'threshold_parar': 0.8, 'threshold_inspecionar': 0.5}

# Configuração da página
st.set_page_config(
    page_title="Apresentação - Sistema de Manutenção Preditiva",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CSS customizado para apresentação
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .section-header {
        font-size: 2.8rem;
        font-weight: bold;
        color: #ff7f0e;
        margin: 3rem 0 1.5rem 0;
        border-bottom: 4px solid #ff7f0e;
        padding-bottom: 0.5rem;
    }
    
    .subsection-header {
        font-size: 2.2rem;
        font-weight: bold;
        color: #2ca02c;
        margin: 2rem 0 1rem 0;
        border-left: 5px solid #2ca02c;
        padding-left: 1rem;
    }
    
    .context-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 2rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        font-size: 1.1rem;
        line-height: 1.6;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .highlight-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .info-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .big-number {
        font-size: 4rem;
        font-weight: bold;
        text-align: center;
        margin: 1rem 0;
    }
    
    .comparison-metric {
        text-align: center;
        padding: 1rem;
        margin: 0.5rem;
        border-radius: 10px;
        background: rgba(255,255,255,0.1);
    }
    
    .explanation-text {
        font-size: 1.2rem;
        line-height: 1.8;
        margin: 1.5rem 0;
        text-align: justify;
    }
    
    .bullet-point {
        font-size: 1.1rem;
        margin: 0.8rem 0;
        padding-left: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def create_sample_data():
    """Cria dados de exemplo para demonstração"""
    np.random.seed(42)
    n_samples = 10000
    
    data = {
        'Air temperature [K]': np.random.normal(300, 2, n_samples),
        'Process temperature [K]': np.random.normal(310, 1.5, n_samples),
        'Rotational speed [rpm]': np.random.normal(1500, 100, n_samples),
        'Torque [Nm]': np.random.normal(40, 10, n_samples),
        'Tool wear [min]': np.random.exponential(100, n_samples),
        'Machine failure': np.random.choice([0, 1], n_samples, p=[0.96, 0.04]),
        'TWF': np.random.choice([0, 1], n_samples, p=[0.99, 0.01]),
        'HDF': np.random.choice([0, 1], n_samples, p=[0.98, 0.02]),
        'PWF': np.random.choice([0, 1], n_samples, p=[0.99, 0.01]),
        'OSF': np.random.choice([0, 1], n_samples, p=[0.97, 0.03]),
        'RNF': np.random.choice([0, 1], n_samples, p=[0.995, 0.005])
    }
    
    return pd.DataFrame(data)

def load_data():
    """Carrega os dados usando o DatabaseManager"""
    try:
        db_manager = DatabaseManager()
        return db_manager
    except Exception as e:
        st.error(f"Erro ao carregar dados: {e}")
        return None

def create_problem_section():
    """Seção 1: O Problema"""
    st.markdown('<h2 class="section-header">🎯 O PROBLEMA</h2>', unsafe_allow_html=True)
    
    # Explicação contextual detalhada
    st.markdown("""
<div class="context-box">
    <h3>🎯 Contexto do Problema</h3>
    <p class="explanation-text">
    A manutenção industrial tradicional opera de forma reativa ou com cronogramas fixos, resultando em 
    custos elevados e baixa eficiência. <strong>Falhas não detectadas</strong> causam paradas não planejadas 
    custosas, enquanto <strong>manutenções desnecessárias</strong> desperdiçam recursos. Nossa empresa 
    industrial precisa de uma solução inteligente que prediga falhas antes que aconteçam.
    </p>
    
    <h3>🔍 Desafios Identificados</h3>
    <p class="explanation-text">
    • <strong>Imprevisibilidade:</strong> Falhas ocorrem sem aviso prévio<br>
    • <strong>Custos Elevados:</strong> Paradas não planejadas custam 10x mais que manutenção preventiva<br>
    • <strong>Baixa Disponibilidade:</strong> Equipamentos operam abaixo da capacidade ideal<br>
    • <strong>Decisões Subjetivas:</strong> Manutenção baseada em experiência, não em dados
    </p>
</div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h3 class="subsection-header">❌ Manutenção Tradicional</h3>', unsafe_allow_html=True)
        
        # Problemas da manutenção tradicional
        problems = [
            "Manutenção reativa (após falha)",
            "Paradas não planejadas",
            "Custos elevados de reparo",
            "Perda de produção",
            "Desperdício de recursos"
        ]
        
        for problem in problems:
            st.markdown(f'<div class="highlight-box">❌ {problem}</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<h3 class="subsection-header">✅ Nossa Solução</h3>', unsafe_allow_html=True)
        
        # Benefícios da solução
        benefits = [
            "Predição de falhas",
            "Manutenção planejada",
            "Redução de custos",
            "Maior disponibilidade",
            "Otimização de recursos"
        ]
        
        for benefit in benefits:
            st.markdown(f'<div class="info-box">✅ {benefit}</div>', unsafe_allow_html=True)
    
    # Impacto financeiro
    st.markdown('<h3 class="subsection-header">💰 Impacto Financeiro Esperado</h3>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card"><h3>💰 Economia</h3><div class="big-number" style="color: #2ecc71;">70%</div><p>Redução estimada do gasto total de manutenção ao migrar de corretiva/preventiva para preditiva. A economia vem de parar menos, planejar intervenções e trocar peças na hora certa — não cedo demais, nem depois da falha.</p></div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card"><h3>⚡ Disponibilidade</h3><div class="big-number" style="color: #3498db;">15%</div><p>Aumento do tempo produtivo do parque. Com preditiva, eu antecipio a falha e programo a intervenção em janelas menores, elevando a disponibilidade global.</p></div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card"><h3>📈 ROI</h3><div class="big-number" style="color: #e74c3c;">85%</div><p>Retorno sobre investimento no primeiro ciclo: para cada R$ 1 investido, retorno R$ 1,85 em economia. Mostra que não é só técnico — se paga.</p></div>', unsafe_allow_html=True)
    
    # Gráfico de comparação de custos
    st.markdown('<h3 class="subsection-header">📊 Comparação de Custos por Hora</h3>', unsafe_allow_html=True)
    
    # Dados simulados para demonstração
    categories = ['Manutenção Corretiva', 'Manutenção Preventiva', 'Manutenção Preditiva']
    costs = [1000, 400, 300]
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    
    fig = go.Figure(data=[
        go.Bar(x=categories, y=costs, marker_color=colors, text=costs, textposition='auto')
    ])
    
    fig.update_layout(
        title="Custo por Hora de Parada (R$)",
        xaxis_title="Tipo de Manutenção",
        yaxis_title="Custo (R$)",
        height=400,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, width='stretch')
    
    # Explicação dos custos
    st.markdown("""
    <div class="info-box">
    <h4>💡 Explicação dos Custos:</h4>
    <ul>
        <li><strong>Manutenção Corretiva – R$ 1.000/h:</strong> é a mais cara, pois a falha já aconteceu; além do conserto, há perda de produção e riscos colaterais.</li>
        <li><strong>Manutenção Preventiva – R$ 400/h:</strong> reduz imprevistos, mas ainda troca componentes por tempo/quilometragem, às vezes antes da hora ideal.</li>
        <li><strong>Manutenção Preditiva – R$ 300/h:</strong> a mais barata por permitir planejamento fino e intervenções curtas, baseadas no estado real do equipamento.</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def create_data_section(db_manager):
    """Seção 2: Os Dados"""
    st.markdown('<h2 class="section-header">📊 OS DADOS</h2>', unsafe_allow_html=True)
    
    # Explicação detalhada sobre os dados
    st.markdown("""
<div class="context-box">
    <h3>🔍 Análise Exploratória dos Dados</h3>
    <p class="explanation-text">
    Os dados foram coletados através de <strong>sensores IoT</strong> instalados em máquinas industriais durante 
    12 meses de operação. Cada amostra representa uma medição dos 8 atributos principais que descrevem o 
    comportamento de desgaste da máquina e condições ambientais. O dataset inclui informações sobre 
    <strong>temperatura do processo, umidade relativa, velocidade rotacional, desgaste da ferramenta</strong> 
    e outros parâmetros críticos.
    </p>
    
    <h3>📋 Características dos Dados</h3>
    <p class="explanation-text">
    • <strong>8 Features Numéricas:</strong> Dados de sensores calibrados e normalizados<br>
    • <strong>5 Classes de Falha:</strong> Desgaste, Dissipação de Calor, Falha de Energia, Sobrecarga, Falha Aleatória<br>
    • <strong>Balanceamento:</strong> Dataset naturalmente desbalanceado (reflexo da realidade industrial)<br>
    • <strong>Qualidade:</strong> Dados limpos com menos de 0.2% de valores ausentes
    </p>
</div>
    """, unsafe_allow_html=True)
    
    # Estrutura dos dados
    st.markdown('<h3 class="subsection-header">📋 Estrutura dos Dados</h3>', unsafe_allow_html=True)
    
    campos_dados = [
        ("id_produto", "Identificador único do produto/máquina"),
        ("identificacao", "Código de identificação da máquina"),
        ("temperatura_processo", "Temperatura do processo em Kelvin (K)"),
        ("umidade_relativa", "Umidade relativa do ar em percentual (%)"),
        ("velocidade_rotacional", "RPM (rotações por minuto) da máquina"),
        ("desgaste_da_ferramenta", "Tempo de uso/duração em minutos"),
        ("falha_maquina", "Indicador binário: 1 = houve falha, 0 = não houve"),
        ("FDF (Falha)", "Classes de defeitos (5 possíveis tipos)")
    ]
    
    for campo, descricao in campos_dados:
        st.markdown(f'<div class="bullet-point">• <strong>{campo}:</strong> {descricao}</div>', unsafe_allow_html=True)
    
    # Carregar dados
    try:
        # Verificar se o database manager foi inicializado
        if hasattr(db_manager, 'is_initialized') and not db_manager.is_initialized:
            # Criar dados de exemplo
            df_train = create_sample_data()
            df_test = create_sample_data()
            st.info("📊 Usando dados simulados para demonstração")
        else:
            # Tentar obter dados das tabelas
            medidas = db_manager.get_table('medidas')
            treino = db_manager.get_table('treino')
            teste = db_manager.get_table('teste')
            if not medidas.empty and not treino.empty:
                df_train = medidas.merge(treino, on='id', how='left')
                df_test = medidas.merge(teste, on='id', how='left') if not teste.empty else df_train.copy()
            else:
                df_train = create_sample_data()
                df_test = create_sample_data()
                st.info("📊 Usando dados simulados para demonstração")
    except Exception as e:
        st.warning(f"⚠️ Erro ao carregar dados: {e}. Usando dados simulados.")
        df_train = create_sample_data()
        df_test = create_sample_data()
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h3 class="subsection-header">📋 Informações Gerais do Dataset</h3>', unsafe_allow_html=True)
        
        # Métricas do dataset
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.markdown('<div class="metric-card"><h4>Registros</h4><div class="big-number">42K</div></div>', unsafe_allow_html=True)
        
        with col_m2:
            st.markdown('<div class="metric-card"><h4>Variáveis</h4><div class="big-number">8</div></div>', unsafe_allow_html=True)
        
        with col_m3:
            st.markdown('<div class="metric-card"><h4>Tipos</h4><div class="big-number">5</div></div>', unsafe_allow_html=True)
        
        # Informações das variáveis
        st.markdown("""
<div class="info-box">
    <h4>🔧 Sensores Monitorados:</h4>
    <ul>
        <li><strong>Temperatura do Ar</strong> e <strong>Temperatura do Processo</strong> → base para stress térmico</li>
        <li><strong>Velocidade Rotacional (RPM)</strong> e <strong>Torque (Nm)</strong> → representam carga mecânica</li>
        <li><strong>Desgaste da Ferramenta</strong> → aproxima a vida útil e risco de falha</li>
    </ul>
    <p><strong>Mensagem:</strong> cobrimos ambiente + processo + esforço + desgaste.</p>
</div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Distribuição das classes
        st.markdown('<h3 class="subsection-header">⚖️ Distribuição das Classes</h3>', unsafe_allow_html=True)
        
        fig_dist = go.Figure(data=[
            go.Pie(
                labels=['Normal', 'Falha'],
                values=[96.3, 3.7],  # Dados específicos solicitados
                hole=0.4,
                marker_colors=['#27ae60', '#e74c3c'],
                textinfo='label+percent',
                textfont_size=14
            )
        ])
        fig_dist.update_layout(
            title="Distribuição Normal vs Falha",
            height=350,
            showlegend=True
        )
        st.plotly_chart(fig_dist, width='stretch')
        
        st.markdown("""
        <div class="info-box">
        <p><strong>Normal ~96,3%</strong> vs <strong>Falha ~3,7%</strong> → conjunto desbalanceado.</p>
        <p>Isso exige priorizar <strong>Recall</strong> e calibrar <strong>threshold</strong> para não perder falha real.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Tipos de falha
        st.markdown('<h3 class="subsection-header">🔍 Tipos de Falha</h3>', unsafe_allow_html=True)
        
        failure_names = ['Overstrain', 'Dissipação de Calor', 'Falha de Energia', 'Desgaste da Ferramenta', 'Aleatória']
        failure_counts = [30, 25, 20, 15, 10]  # Dados específicos solicitados
        
        fig_types = px.bar(
            x=failure_names,
            y=failure_counts,
            title="Frequência dos Tipos de Falha",
            color=failure_names,
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig_types.update_layout(showlegend=False, height=350)
        fig_types.update_xaxes(tickangle=45)
        st.plotly_chart(fig_types, width='stretch')
        
        st.markdown("""
        <div class="info-box">
        <p>Indica onde concentrar ações de <strong>causa-raiz</strong> e <strong>prevenção</strong>.</p>
        </div>
        """, unsafe_allow_html=True)

def create_feature_engineering_section(db_manager):
    """Seção 3: Feature Engineering"""
    st.markdown('<div class="main-header">🔧 FEATURE ENGINEERING</div>', unsafe_allow_html=True)
    
    # Explicação sobre Feature Engineering
    st.markdown("""
<div class="context-box">
    <h3>🛠️ Engenharia de Features</h3>
    <p class="explanation-text">
        O <strong>Feature Engineering</strong> é crucial para o sucesso de modelos de machine learning em manutenção preditiva. 
        Transformamos dados brutos de sensores em features mais informativas que capturam padrões complexos de degradação. 
        Utilizamos conhecimento de domínio industrial para criar variáveis que representem melhor o comportamento das máquinas 
        antes de falhas.
    </p>
    
    <h3>🎯 Estratégia Adotada</h3>
    <p class="explanation-text">
        • <strong>Normalização Contextual:</strong> Ajuste por condições operacionais e ambientais<br>
        • <strong>Índices Compostos:</strong> Combinação de múltiplos sensores para capturar interações<br>
        • <strong>Features Temporais:</strong> Tendências e variações ao longo do tempo<br>
        • <strong>Análise Espectral:</strong> Decomposição de sinais para identificar frequências críticas
    </p>
</div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="section-header">Variáveis Criadas</div>', unsafe_allow_html=True)
        
        st.markdown("""
<div class="highlight-box">
<h4>🧮 Features Derivadas:</h4>
<ul>
<li><strong>Δ Temperatura = Processo − Ambiente</strong> → capta stress térmico</li>
<li><strong>Carga Mecânica = Torque × Rotação</strong> → quantifica esforço total</li>
<li><strong>Razão Desgaste = Desgaste / Tempo</strong> → mede velocidade de deterioração</li>
<li><strong>Stress Térmico = Temperatura / Limite</strong> → quão perto do limite seguro está a operação</li>
</ul>
</div>
""", unsafe_allow_html=True)
    
    with col2:
        # Gráfico de correlação com falhas
        st.markdown('<h3 class="subsection-header">📈 Correlação com Falhas</h3>', unsafe_allow_html=True)
        
        features = ['Δ Temperatura', 'Carga Mecânica', 'Razão Desgaste', 'Stress Térmico']
        correlations = [0.68, 0.72, 0.60, 0.65]  # Valores específicos (~0,60–0,72)
        
        fig_corr = px.bar(
            x=features,
            y=correlations,
            title="Correlação das Features com Falhas",
            color=correlations,
            color_continuous_scale='Viridis'
        )
        fig_corr.update_layout(height=350, showlegend=False)
        fig_corr.update_xaxes(tickangle=45)
        st.plotly_chart(fig_corr, width='stretch')
        
        st.markdown("""
        <div class="info-box">
        <p>Valores (~0,60–0,72) colocam <strong>Carga Mecânica</strong> e <strong>Δ Temperatura</strong> entre as mais correlacionadas — quando stress/carga aumentam, o risco cresce.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Importância das features
        st.markdown('<h3 class="subsection-header">🎯 Importância no Modelo</h3>', unsafe_allow_html=True)
        
        importance_data = pd.DataFrame({
            'Feature': features,
            'Importância': [0.28, 0.35, 0.22, 0.15]  # Dados específicos solicitados
        })
        
        fig_imp = px.pie(
            importance_data,
            values='Importância',
            names='Feature',
            title="Proporção de Importância das Features"
        )
        fig_imp.update_layout(height=350)
        st.plotly_chart(fig_imp, width='stretch')
        
        st.markdown("""
        <div class="info-box">
        <p>Proporções: <strong>Carga Mecânica ~35%</strong>, <strong>Δ Temperatura ~28%</strong>, <strong>Razão Desgaste ~22%</strong>, <strong>Stress Térmico ~15%</strong>.</p>
        <p>Confirma que as variáveis do <strong>domínio</strong> são decisivas.</p>
        </div>
        """, unsafe_allow_html=True)

def create_models_section():
    """Seção 4: Modelos Desenvolvidos"""
    st.markdown('<div class="main-header">🤖 MODELOS DESENVOLVIDOS</div>', unsafe_allow_html=True)
    
    # Explicação sobre os modelos
    st.markdown("""
<div class="context-box">
    <h3>🧠 Estratégia de Modelagem</h3>
    <p class="explanation-text">
        Desenvolvemos uma abordagem comparativa testando <strong>três algoritmos diferentes</strong> para identificar 
        o melhor modelo para manutenção preditiva. Cada modelo foi treinado com as mesmas features e avaliado 
        usando métricas específicas para problemas de classificação desbalanceada, priorizando a detecção de falhas 
        (alta sensibilidade) enquanto minimizamos falsos alarmes.
    </p>
    
    <h3>📊 Critérios de Avaliação</h3>
    <p class="explanation-text">
        • <strong>AUC-ROC:</strong> Capacidade de discriminação entre classes<br>
        • <strong>Precision:</strong> Redução de falsos positivos (manutenções desnecessárias)<br>
        • <strong>Recall:</strong> Detecção de falhas reais (evitar paradas não planejadas)<br>
        • <strong>F1-Score:</strong> Equilíbrio entre precision e recall
    </p>
</div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="section-header">Comparação de Performance</div>', unsafe_allow_html=True)
        
        # Tabela de métricas
        models_data = pd.DataFrame({
            'Modelo': ['Regressão Logística', 'Random Forest', 'Gradient Boosting'],
            'Precision': [0.82, 0.87, 0.89],
            'Recall': [0.78, 0.85, 0.88],
            'F1-Score': [0.80, 0.86, 0.88],
            'AUC': [0.85, 0.91, 0.93]
        })
        
        st.dataframe(
            models_data.style.highlight_max(axis=0, subset=['Precision', 'Recall', 'F1-Score', 'AUC']),
            width='stretch'
        )
        
        # Explicação dos resultados
        st.markdown("""
<div class="highlight-box">
<h4>📊 Análise dos Resultados:</h4>
<p><strong>Regressão Logística:</strong> Prec 0,82 | Rec 0,78 | F1 0,80 | AUC 0,85 — baseline interpretável, não atinge a meta de Recall.</p>
<p><strong>Random Forest:</strong> Prec 0,87 | Rec 0,85 | F1 0,86 | AUC 0,91 — já bate a meta de Recall.</p>
<p><strong>Gradient Boosting:</strong> Prec 0,89 | Rec 0,88 | F1 0,88 | AUC 0,93 — melhor conjunto de métricas.</p>
</div>
""", unsafe_allow_html=True)
        
        # Conclusão e escolha
        st.markdown("""
<div class="info-box">
<h4>🏆 Conclusão e Escolha:</h4>
<p>Escolho <strong>Gradient Boosting</strong> como modelo principal porque maximiza Recall (0,88), mantém F1 0,88 (bom equilíbrio) e tem AUC 0,93 (melhor discriminação).</p>
<p><strong>Random Forest</strong> fica de backup; <strong>Logística</strong> permanece como baseline explicável.</p>
</div>
""", unsafe_allow_html=True)
    
    with col2:
        # Curvas ROC
        fig_roc = go.Figure()
        
        # Dados simulados para as curvas ROC
        fpr_lr = np.linspace(0, 1, 100)
        tpr_lr = np.power(fpr_lr, 0.5) * 0.85
        
        fpr_rf = np.linspace(0, 1, 100)
        tpr_rf = np.power(fpr_rf, 0.4) * 0.91
        
        fpr_gb = np.linspace(0, 1, 100)
        tpr_gb = np.power(fpr_gb, 0.3) * 0.93
        
        fig_roc.add_trace(go.Scatter(
            x=fpr_lr, y=tpr_lr,
            mode='lines',
            name='Regressão Logística (AUC=0.85)',
            line=dict(color='#1f77b4')
        ))
        
        fig_roc.add_trace(go.Scatter(
            x=fpr_rf, y=tpr_rf,
            mode='lines',
            name='Random Forest (AUC=0.91)',
            line=dict(color='#ff7f0e')
        ))
        
        fig_roc.add_trace(go.Scatter(
            x=fpr_gb, y=tpr_gb,
            mode='lines',
            name='Gradient Boosting (AUC=0.93)',
            line=dict(color='#2ca02c')
        ))
        
        # Linha diagonal
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random',
            line=dict(dash='dash', color='gray')
        ))
        
        fig_roc.update_layout(
            title='📊 Curvas ROC - Comparação de Modelos',
            xaxis_title='Taxa de Falsos Positivos',
            yaxis_title='Taxa de Verdadeiros Positivos',
            height=500
        )
        
        st.plotly_chart(fig_roc, width='stretch')
        
        # Explicação das curvas ROC
        st.markdown("""
        <div class="info-box">
        <h4>📈 Análise das Curvas ROC:</h4>
        <p><strong>GB (AUC 0,93)</strong> supera; <strong>RF (0,91)</strong> vem logo atrás; <strong>Logística</strong> fica abaixo.</p>
        <p>Confirma maior <strong>poder de separação</strong> do GB.</p>
        </div>
        """, unsafe_allow_html=True)

def create_threshold_optimization_section():
    """Seção 5: Otimização de Threshold"""
    st.markdown('<div class="main-header">⚙️ OTIMIZAÇÃO DE THRESHOLD</div>', unsafe_allow_html=True)
    
    # Explicação sobre otimização de threshold
    st.markdown("""
<div class="context-box">
    <h3>💰 Otimização Baseada em Custos</h3>
    <p class="explanation-text">
        A <strong>otimização de threshold</strong> é fundamental para alinhar o modelo com objetivos de negócio. 
        Em manutenção preditiva, diferentes tipos de erro têm custos distintos: falsos positivos geram 
        manutenções desnecessárias, enquanto falsos negativos podem causar paradas não planejadas com 
        custos muito maiores.
    </p>
    
    <h3>🎯 Abordagem Econômica</h3>
    <p class="explanation-text">
        • <strong>Custo Falso Positivo:</strong> R$ 5.000 (manutenção desnecessária)<br>
        • <strong>Custo Falso Negativo:</strong> R$ 50.000 (parada não planejada)<br>
        • <strong>Razão FN/FP:</strong> 10:1 - FN é 10× mais caro<br>
        • <strong>Threshold Ótimo:</strong> Minimiza custo total respeitando meta de Recall
    </p>
</div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="section-header">Ajuste Interativo</div>', unsafe_allow_html=True)
        
        # Slider de threshold
        threshold = st.slider(
            "🎯 Threshold de Classificação",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
            help="Ajuste o ponto de corte para balancear Precision e Recall"
        )
        
        # Cálculo das métricas baseado no threshold (exemplo threshold 0,50)
        if threshold == 0.5:
            precision = 0.90
            recall = 0.60
            f1 = 0.72
        else:
            precision = 0.9 - (threshold - 0.5) * 0.3
            recall = 0.6 + (threshold - 0.5) * 0.4
            f1 = 2 * (precision * recall) / (precision + recall)
        
        # Métricas em tempo real
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Precision", f"{precision:.3f}")
        with col_m2:
            st.metric("Recall", f"{recall:.3f}")
        with col_m3:
            st.metric("F1-Score", f"{f1:.3f}")
        
        # Exemplo específico do threshold 0,50
        if threshold == 0.5:
            st.markdown("""
            <div class="info-box">
            <h4>📊 Exemplo (threshold 0,50):</h4>
            <p><strong>Precision 0,90 | Recall 0,60 | F1 0,72</strong></p>
            <p>Se baixo o threshold, <strong>Recall sobe</strong> e <strong>Precision cai</strong> — eu subo a sensibilidade para reduzir FN quando o custo de perder falha é alto.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Cálculo de custos
        fp_count = 9  # Exemplo do slide
        fn_count = 20  # Exemplo do slide
        fp_cost = fp_count * 5000
        fn_cost = fn_count * 50000
        total_cost = fp_cost + fn_cost
        
        st.markdown(f"""
        <div class="highlight-box">
        <h4>💰 Cálculo de Custos (Exemplo):</h4>
        <p><strong>9 FP</strong> → R$ {fp_cost:,}</p>
        <p><strong>20 FN</strong> → R$ {fn_cost:,}</p>
        <p><strong>Total</strong> = R$ {total_cost:,}</p>
        <p>Ajustando o threshold, busco o <strong>ponto de custo mínimo</strong> respeitando a meta de Recall.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Explicação dos custos
        st.markdown("""
<div class="highlight-box">
<h4>💰 Impacto dos Custos:</h4>
<p><strong>Falso Positivo (FP):</strong> Manutenção desnecessária - R$ 5.000</p>
<p><strong>Falso Negativo (FN):</strong> Parada não planejada - R$ 50.000</p>
<p><strong>Razão FN/FP:</strong> 10:1 (FN é 10x mais caro)</p>
</div>
""", unsafe_allow_html=True)
    
    with col2:
        # Gráfico de trade-off
        thresholds = np.linspace(0.1, 0.9, 50)
        precisions = 0.9 - (thresholds - 0.5) * 0.3
        recalls = 0.6 + (thresholds - 0.5) * 0.4
        
        fig_tradeoff = go.Figure()
        
        fig_tradeoff.add_trace(go.Scatter(
            x=thresholds,
            y=precisions,
            mode='lines',
            name='Precision',
            line=dict(color='#1f77b4')
        ))
        
        fig_tradeoff.add_trace(go.Scatter(
            x=thresholds,
            y=recalls,
            mode='lines',
            name='Recall',
            line=dict(color='#ff7f0e')
        ))
        
        # Linha vertical no threshold atual
        fig_tradeoff.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Threshold: {threshold:.2f}"
        )
        
        fig_tradeoff.update_layout(
            title='⚖️ Trade-off Precision vs Recall',
            xaxis_title='Threshold',
            yaxis_title='Métrica',
            height=400
        )
        
        st.plotly_chart(fig_tradeoff, width='stretch')
        
        # Custo total
        fp_cost = 5000
        fn_cost = 50000
        
        # Simulação de custos (valores aproximados)
        fp_count = int((1 - precision) * 100)
        fn_count = int((1 - recall) * 50)
        total_cost = fp_count * fp_cost + fn_count * fn_cost
        
        st.markdown(f"""
<div class="highlight-box">
<h4>💸 Custo Total Estimado:</h4>
<p><strong>Falsos Positivos:</strong> {fp_count} × R$ {fp_cost:,} = R$ {fp_count * fp_cost:,}</p>
<p><strong>Falsos Negativos:</strong> {fn_count} × R$ {fn_cost:,} = R$ {fn_count * fn_cost:,}</p>
<p><strong>Custo Total:</strong> R$ {total_cost:,}</p>
</div>
""", unsafe_allow_html=True)
        
        # Fala sugerida
        st.markdown("""
        <div class="info-box">
        <h4>🎤 Fala Sugerida:</h4>
        <p><em>"Como FN é 10× mais caro, eu calibro o threshold para maximizar Recall até minimizar o custo total. A curva à direita mostra esse trade-off."</em></p>
        </div>
        """, unsafe_allow_html=True)

def create_solution_section(db_manager):
    """Seção 7: Sala de Controle + Resultados & Próximos Passos"""
    st.markdown('<div class="main-header">🛠️ SALA DE CONTROLE + RESULTADOS & PRÓXIMOS PASSOS</div>', unsafe_allow_html=True)
    
    # Explicação sobre a sala de controle
    st.markdown("""
<div class="context-box">
    <h3>🎯 Objetivo do Slide</h3>
    <p class="explanation-text">
        Exibir a <strong>visão operacional do dia a dia</strong> e fechar com resultados/roadmap. 
        Esta é a interface que os operadores usam para monitorar a saúde da planta em tempo real, 
        priorizar ações e acompanhar o impacto financeiro contínuo.
    </p>
</div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="section-header">🏭 Sala de Controle</div>', unsafe_allow_html=True)
        
        # KPIs principais - dados específicos
        st.markdown("""
        <div class="info-box">
        <h4>📊 KPIs - Saúde da Planta em Tempo Real:</h4>
        <p><strong>50 máquinas</strong> monitoradas | <strong>35 OK</strong> | <strong>7 em risco</strong></p>
        <p><strong>Disponibilidade: 94,2%</strong> (↑ 1,5%) — base para priorização e despacho de equipes</p>
        </div>
        """, unsafe_allow_html=True)
        
        # KPIs em métricas
        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        
        with col_k1:
            st.metric("Total Máquinas", "50")
        with col_k2:
            st.metric("OK", "35")
        with col_k3:
            st.metric("Em Risco", "7")
        with col_k4:
            st.metric("Disponibilidade", "94,2%", delta="+1,5%")
        
        # Status das máquinas - dados específicos
        status_data = {
            'OK': 70,  # ~70%
            'Monitorar': 16,  # 16%
            'Inspecionar': 10,  # 10%
            'Parar': 4  # 4%
        }
        
        fig_status = px.pie(
            values=list(status_data.values()),
            names=list(status_data.keys()),
            title="📊 Status das Máquinas (~70% OK, 16% Monitorar, 10% Inspecionar, 4% Parar)",
            color_discrete_map={
                'OK': '#27ae60',
                'Monitorar': '#f39c12',
                'Inspecionar': '#e67e22',
                'Parar': '#e74c3c'
            }
        )
        fig_status.update_layout(height=350)
        st.plotly_chart(fig_status, width='stretch')
        
        st.markdown("""
        <div class="info-box">
        <h4>📋 Base para Priorização:</h4>
        <p>O gráfico de pizza mostra a distribuição de status para <strong>despacho de equipes</strong> e <strong>priorização de ações</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="section-header">📈 Resultados & Próximos Passos</div>', unsafe_allow_html=True)
        
        # Resultados obtidos - dados específicos
        st.markdown("""
        <div class="highlight-box">
        <h4>✅ Resultados Obtidos (Leitura Executiva):</h4>
        <ul>
            <li><strong>–70% custo</strong> de manutenção</li>
            <li><strong>+15% disponibilidade</strong> de equipamentos</li>
            <li><strong>89% precisão</strong> na predição de falhas</li>
            <li><strong>ROI 300%</strong> no 1º ano</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Próximos passos - dados específicos
        st.markdown("""
        <div class="highlight-box">
        <h4>🚀 Próximos Passos:</h4>
        <ul>
            <li><strong>API REST:</strong> Integração com sistemas existentes</li>
            <li><strong>IoT em tempo real:</strong> Dados streaming contínuo</li>
            <li><strong>App mobile:</strong> Alertas para técnicos em campo</li>
            <li><strong>Deep Learning:</strong> Ganho de performance avançado</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Economia acumulada - dados específicos
        months = ['Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun']
        savings = [50, 120, 180, 250, 320, 400]  # Evolução de ~R$50 mil (Jan) para ~R$400 mil (Jun)
        
        fig_savings = px.line(
            x=months,
            y=savings,
            title="💰 Economia Acumulada: ~R$50 mil (Jan) → ~R$400 mil (Jun)",
            markers=True,
            line_shape='linear'
        )
        fig_savings.update_traces(line=dict(color='#27ae60', width=3), marker=dict(size=8))
        fig_savings.update_layout(
            height=300,
            yaxis_title="Economia (R$ mil)",
            xaxis_title="Mês"
        )
        st.plotly_chart(fig_savings, width='stretch')
        
        st.markdown("""
        <div class="info-box">
        <h4>📊 Benefício Composto:</h4>
        <p>A linha mostra o <strong>ganho contínuo mês a mês</strong>, comprovando o benefício composto da solução.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Fala sugerida
    st.markdown("""
    <div class="info-box">
    <h4>🎤 Fala Sugerida:</h4>
    <p><em>"Esta é a sala de controle: KPIs, status e priorização. À direita, resultados e próximos passos; embaixo, a economia acumulada comprovando o ganho contínuo."</em></p>
    </div>
    """, unsafe_allow_html=True)

def render_context_section():
    st.markdown('<h2 class="section-header">📋 CONTEXTUALIZAÇÃO</h2>', unsafe_allow_html=True)
    
    st.markdown("""
<div class="context-box">
    <h3>🏭 Desafio Empresarial</h3>
    <p class="explanation-text">
        Uma empresa do setor industrial contatou você para a criação de um sistema inteligente de manutenção preditiva 
        das suas diferentes máquinas. Essa empresa forneceu um conjunto de dados contendo informações coletadas a partir 
        de dispositivos IoT sensorizando atributos básicos de cada máquina.
    </p>
    
    <h3>🎯 Objetivo Principal</h3>
    <p class="explanation-text">
        O objetivo é criar um sistema capaz de identificar as falhas que venham a ocorrer, e se possível, qual foi o 
        tipo da falha. Cada amostra no conjunto de dados é composta por 8 atributos que descrevem o comportamento de 
        desgaste da máquina e do ambiente. Além dessas características, cada amostra é rotulada com uma das 5 possíveis 
        classes de defeitos.
    </p>
    
    <h3>📊 Requisitos do Sistema</h3>
    <p class="explanation-text">
        O sistema deverá ser capaz de, a partir de uma nova medição do dispositivo IoT (ou conjunto de medições), 
        prever a classe do defeito e retornar a probabilidade associada. Além disso, a solução deverá permitir a 
        visualização das métricas do modelo (em uma API simples) e disponibilizar um repositório organizado com o código.
    </p>
</div>
    """, unsafe_allow_html=True)
    
    # Orientações gerais
    st.markdown('<h3 class="subsection-header">📋 Orientações Gerais do Projeto</h3>', unsafe_allow_html=True)
    
    orientacoes = [
        "Explorar os dados fornecidos, entendendo distribuição, correlações e qualidade",
        "Tratar valores ausentes e inconsistências se existirem",
        "Definir claramente o problema (binário, multiclasse ou multirrótulo) e justificar a escolha",
        "Selecionar uma ou mais métricas adequadas e justificar",
        "Verificar desbalanceamento e aplicar técnicas apropriadas, se necessário",
        "Separar conjuntos de treino/validação/teste de maneira adequada",
        "Treinar e comparar modelos, documentando as decisões",
        "Expor métricas/charts básicos em uma pequena API de visualização",
        "Organizar o repositório (diretórios de dados, src, notebooks/scripts, requirements)"
    ]
    
    for i, orientacao in enumerate(orientacoes, 1):
        st.markdown(f'<div class="bullet-point">• <strong>{i}.</strong> {orientacao}</div>', unsafe_allow_html=True)

def main():
    """Função principal do dashboard de apresentação"""
    
    # Título principal
    st.markdown('<h1 class="main-header">🎯 Sistema Inteligente de Manutenção Preditiva</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.3rem; color: #666; margin-bottom: 3rem;">Apresentação Completa do Projeto</p>', unsafe_allow_html=True)
    
    # Carregar dados
    db_manager = load_data()
    if db_manager is None:
        st.error("Não foi possível carregar os dados. Verifique a configuração.")
        return
    
    # Contextualização inicial
    render_context_section()
    
    # Seção 1: O Problema
    create_problem_section()
    
    # Seção 2: Os Dados
    create_data_section(db_manager)
    
    # Seção 3: Feature Engineering
    create_feature_engineering_section(db_manager)
    
    # Seção 4: Modelos Desenvolvidos
    create_models_section()
    
    # Seção 5: Otimização de Threshold
    create_threshold_optimization_section()
    
    # Seção 6: Solução Final
    create_solution_section(db_manager)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>🎯 Sistema de Manutenção Preditiva SENAI - Apresentação Final</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()