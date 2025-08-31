"""Dashboard Operacional - Sala de Controle

Este módulo implementa o dashboard operacional do sistema de manutenção preditiva,
fornecendo uma visão em tempo real do status das máquinas e equipamentos.

Funcionalidades:
- KPIs de status operacional
- Visualizações de risco por tipo
- Top N equipamentos de maior risco
- Análise de correlações entre variáveis
- Controles interativos para ajuste de thresholds
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Adicionar o diretório src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data.database_manager import DatabaseManager
from config import get_threshold_config, update_threshold_config

# Configuração da página
st.set_page_config(
    page_title="Dashboard Operacional - Manutenção Preditiva",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
<style>
.metric-card {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 4px solid #1f77b4;
}
.status-ok { border-left-color: #2ca02c !important; }
.status-monitor { border-left-color: #ff7f0e !important; }
.status-inspect { border-left-color: #d62728 !important; }
.status-stop { border-left-color: #8b0000 !important; }
</style>
""", unsafe_allow_html=True)

class OperationalDashboard:
    """Classe principal do Dashboard Operacional."""
    
    def __init__(self):
        """Inicializa o dashboard."""
        self.db_manager = None
        self.threshold_config = get_threshold_config()
        
    def initialize_data(self):
        """Inicializa os dados do sistema."""
        if self.db_manager is None:
            self.db_manager = DatabaseManager()
            
            # Criar dados de exemplo se não existirem
            if self.db_manager.itens.empty:
                self._create_sample_data()
                
    def _create_sample_data(self):
        """Cria dados de exemplo para demonstração."""
        np.random.seed(42)
        n_items = 50
        
        # Criar itens
        itens_data = {
            'id': range(1, n_items + 1),
            'id_produto': [f'PROD_{i:03d}' for i in range(1, n_items + 1)],
            'tipo': np.random.choice(['Bomba', 'Motor', 'Compressor', 'Turbina'], n_items)
        }
        self.db_manager.itens = pd.DataFrame(itens_data)
        
        # Criar medidas com variabilidade realística
        medidas_data = []
        for item_id in range(1, n_items + 1):
            # Simular diferentes condições operacionais
            base_temp_ar = np.random.normal(25, 3)
            base_temp_processo = base_temp_ar + np.random.normal(15, 5)
            
            medida = {
                'id': item_id,
                'temperatura_ar': max(15, base_temp_ar),
                'temperatura_processo': max(20, base_temp_processo),
                'umidade_relativa': np.random.uniform(30, 80),
                'velocidade_rotacional': np.random.randint(1000, 5000),
                'torque': np.random.uniform(50, 200),
                'desgaste_da_ferramenta': np.random.randint(0, 1000)
            }
            
            # Calcular variáveis derivadas
            medida['delta_temp'] = medida['temperatura_processo'] - medida['temperatura_ar']
            medida['carga_mecanica'] = medida['torque'] * medida['velocidade_rotacional']
            
            medidas_data.append(medida)
            
        self.db_manager.medidas = pd.DataFrame(medidas_data)
        
        # Criar predições simuladas
        predicoes_data = []
        for item_id in range(1, n_items + 1):
            # Simular probabilidades baseadas nas condições
            medida = self.db_manager.medidas[self.db_manager.medidas['id'] == item_id].iloc[0]
            
            # Lógica simples para simular risco
            risk_factors = [
                medida['delta_temp'] / 30,  # Normalizar delta_temp
                medida['carga_mecanica'] / 500000,  # Normalizar carga
                medida['desgaste_da_ferramenta'] / 1000  # Normalizar desgaste
            ]
            
            prob_falha = min(0.95, max(0.05, np.mean(risk_factors) + np.random.normal(0, 0.1)))
            
            # Determinar status baseado nos thresholds
            if prob_falha >= self.threshold_config.threshold_parar:
                status = 'Parar'
            elif prob_falha >= 0.5:  # Threshold para inspecionar
                status = 'Inspecionar'
            elif prob_falha >= self.threshold_config.threshold_ok:
                status = 'Monitorar'
            else:
                status = 'OK'
                
            predicao = {
                'id_pred': item_id,
                'id': item_id,
                'prob_falha': prob_falha,
                'status_final': status,
                'threshold_usado': self.threshold_config.threshold_parar,
                'modelo': 'RandomForest',
                'versao_modelo': '1.0',
                'created_at': datetime.now()
            }
            
            predicoes_data.append(predicao)
            
        self.db_manager.predicoes = pd.DataFrame(predicoes_data)
        
        # Marcar como inicializado
        self.db_manager._initialized = True
        
    def render_sidebar(self):
        """Renderiza a barra lateral com controles."""
        st.sidebar.header("⚙️ Configurações")
        
        # Controles de threshold
        st.sidebar.subheader("Thresholds de Decisão")
        
        new_threshold_ok = st.sidebar.slider(
            "Threshold OK/Monitorar",
            min_value=0.0,
            max_value=1.0,
            value=float(self.threshold_config.threshold_ok),
            step=0.05,
            help="Probabilidade mínima para status 'Monitorar'"
        )
        
        new_threshold_parar = st.sidebar.slider(
            "Threshold Parar",
            min_value=0.0,
            max_value=1.0,
            value=float(self.threshold_config.threshold_parar),
            step=0.05,
            help="Probabilidade mínima para status 'Parar'"
        )
        
        # Atualizar thresholds se mudaram
        if (new_threshold_ok != self.threshold_config.threshold_ok or 
            new_threshold_parar != self.threshold_config.threshold_parar):
            
            update_threshold_config({
                'threshold_ok': new_threshold_ok,
                'threshold_parar': new_threshold_parar
            })
            
            self.threshold_config = get_threshold_config()
            st.rerun()
            
        # Filtros
        st.sidebar.subheader("🔍 Filtros")
        
        tipos_disponiveis = ['Todos'] + list(self.db_manager.itens['tipo'].unique())
        tipo_selecionado = st.sidebar.selectbox(
            "Tipo de Equipamento",
            tipos_disponiveis
        )
        
        prob_min = st.sidebar.slider(
            "Probabilidade Mínima",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05
        )
        
        return tipo_selecionado, prob_min
        
    def get_filtered_data(self, tipo_selecionado, prob_min):
        """Obtém dados filtrados baseado nos critérios selecionados."""
        # Juntar dados
        data = self.db_manager.itens.merge(
            self.db_manager.medidas, on='id'
        ).merge(
            self.db_manager.predicoes, on='id'
        )
        
        # Aplicar filtros
        if tipo_selecionado != 'Todos':
            data = data[data['tipo'] == tipo_selecionado]
            
        data = data[data['prob_falha'] >= prob_min]
        
        return data
        
    def render_kpis(self, data):
        """Renderiza os KPIs principais."""
        st.header("📊 Visão Geral Operacional")
        
        # Calcular métricas
        total_items = len(data)
        status_counts = data['status_final'].value_counts()
        
        # Criar colunas para KPIs
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total de Equipamentos", total_items)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            ok_count = status_counts.get('OK', 0)
            ok_pct = (ok_count / total_items * 100) if total_items > 0 else 0
            st.markdown('<div class="metric-card status-ok">', unsafe_allow_html=True)
            st.metric("OK", f"{ok_count} ({ok_pct:.1f}%)")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col3:
            monitor_count = status_counts.get('Monitorar', 0)
            monitor_pct = (monitor_count / total_items * 100) if total_items > 0 else 0
            st.markdown('<div class="metric-card status-monitor">', unsafe_allow_html=True)
            st.metric("Monitorar", f"{monitor_count} ({monitor_pct:.1f}%)")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col4:
            inspect_count = status_counts.get('Inspecionar', 0)
            inspect_pct = (inspect_count / total_items * 100) if total_items > 0 else 0
            st.markdown('<div class="metric-card status-inspect">', unsafe_allow_html=True)
            st.metric("Inspecionar", f"{inspect_count} ({inspect_pct:.1f}%)")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col5:
            stop_count = status_counts.get('Parar', 0)
            stop_pct = (stop_count / total_items * 100) if total_items > 0 else 0
            st.markdown('<div class="metric-card status-stop">', unsafe_allow_html=True)
            st.metric("Parar", f"{stop_count} ({stop_pct:.1f}%)")
            st.markdown('</div>', unsafe_allow_html=True)
            
    def render_status_distribution(self, data):
        """Renderiza gráfico de distribuição de status."""
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Distribuição de Status")
            
            status_counts = data['status_final'].value_counts()
            
            # Cores para cada status
            colors = {
                'OK': '#2ca02c',
                'Monitorar': '#ff7f0e', 
                'Inspecionar': '#d62728',
                'Parar': '#8b0000'
            }
            
            fig = px.pie(
                values=status_counts.values,
                names=status_counts.index,
                color=status_counts.index,
                color_discrete_map=colors,
                hole=0.4
            )
            
            fig.update_layout(
                showlegend=True,
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.subheader("📊 Risco por Tipo")
            
            # Calcular % acima de threshold por tipo
            risk_by_type = data.groupby('tipo').agg({
                'prob_falha': ['count', lambda x: (x >= self.threshold_config.threshold_ok).sum()]
            }).round(2)
            
            risk_by_type.columns = ['total', 'acima_threshold']
            risk_by_type['pct_risco'] = (risk_by_type['acima_threshold'] / risk_by_type['total'] * 100).round(1)
            
            fig = px.bar(
                x=risk_by_type.index,
                y=risk_by_type['pct_risco'],
                labels={'x': 'Tipo de Equipamento', 'y': '% Acima do Threshold'},
                color=risk_by_type['pct_risco'],
                color_continuous_scale='Reds'
            )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
    def render_top_risk_table(self, data):
        """Renderiza tabela dos equipamentos de maior risco."""
        st.subheader("🚨 Top 10 Equipamentos de Maior Risco")
        
        # Selecionar top 10 por probabilidade
        top_risk = data.nlargest(10, 'prob_falha')[[
            'id', 'id_produto', 'tipo', 'prob_falha', 'status_final',
            'delta_temp', 'carga_mecanica', 'desgaste_da_ferramenta'
        ]].copy()
        
        # Formatar colunas
        top_risk['prob_falha'] = top_risk['prob_falha'].apply(lambda x: f"{x:.3f}")
        top_risk['delta_temp'] = top_risk['delta_temp'].apply(lambda x: f"{x:.1f}°C")
        top_risk['carga_mecanica'] = top_risk['carga_mecanica'].apply(lambda x: f"{x:,.0f}")
        
        # Renomear colunas
        top_risk.columns = [
            'ID', 'Produto', 'Tipo', 'Prob. Falha', 'Status',
            'ΔTemp', 'Carga Mecânica', 'Desgaste'
        ]
        
        # Aplicar estilo baseado no status
        def style_status(val):
            colors = {
                'OK': 'background-color: #d4edda',
                'Monitorar': 'background-color: #fff3cd',
                'Inspecionar': 'background-color: #f8d7da',
                'Parar': 'background-color: #f5c6cb'
            }
            return colors.get(val, '')
            
        styled_df = top_risk.style.applymap(style_status, subset=['Status'])
        st.dataframe(styled_df, use_container_width=True)
        
    def render_correlation_analysis(self, data):
        """Renderiza análises de correlação."""
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🔗 Torque vs Velocidade")
            
            fig = px.scatter(
                data,
                x='torque',
                y='velocidade_rotacional',
                color='prob_falha',
                size='delta_temp',
                hover_data=['id_produto', 'tipo', 'status_final'],
                color_continuous_scale='Reds',
                labels={
                    'torque': 'Torque (Nm)',
                    'velocidade_rotacional': 'Velocidade (RPM)',
                    'prob_falha': 'Prob. Falha'
                }
            )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.subheader("🌡️ Delta Temperatura por Status")
            
            fig = px.box(
                data,
                x='status_final',
                y='delta_temp',
                color='status_final',
                color_discrete_map={
                    'OK': '#2ca02c',
                    'Monitorar': '#ff7f0e',
                    'Inspecionar': '#d62728',
                    'Parar': '#8b0000'
                },
                labels={
                    'status_final': 'Status',
                    'delta_temp': 'Delta Temperatura (°C)'
                }
            )
            
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
    def render_refresh_controls(self):
        """Renderiza controles de atualização."""
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("🔄 Atualizar Dados", type="primary"):
                st.rerun()
                
        with col2:
            if st.button("🎲 Gerar Novos Dados"):
                self.db_manager = None
                st.rerun()
                
        with col3:
            st.info(f"Última atualização: {datetime.now().strftime('%H:%M:%S')}")
            
    def run(self):
        """Executa o dashboard principal."""
        # Título principal
        st.title("🔧 Dashboard Operacional - Manutenção Preditiva")
        st.markdown("---")
        
        # Inicializar dados
        self.initialize_data()
        
        # Renderizar sidebar e obter filtros
        tipo_selecionado, prob_min = self.render_sidebar()
        
        # Obter dados filtrados
        data = self.get_filtered_data(tipo_selecionado, prob_min)
        
        if data.empty:
            st.warning("Nenhum equipamento encontrado com os filtros selecionados.")
            return
            
        # Renderizar componentes principais
        self.render_kpis(data)
        st.markdown("---")
        
        self.render_status_distribution(data)
        st.markdown("---")
        
        self.render_top_risk_table(data)
        st.markdown("---")
        
        self.render_correlation_analysis(data)
        st.markdown("---")
        
        self.render_refresh_controls()

def main():
    """Função principal para executar o dashboard."""
    dashboard = OperationalDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()