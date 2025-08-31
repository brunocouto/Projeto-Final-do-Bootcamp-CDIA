"""
Módulo de views e consultas para dashboards.

Este módulo implementa views especializadas que agregam e transformam
dados do DatabaseManager para consumo pelos dashboards operacional
e analítico.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class DashboardViews:
    """
    Classe responsável por criar views especializadas para dashboards.
    
    Implementa views para:
    - Dashboard Operacional (status, KPIs, priorização)
    - Dashboard Analítico (qualidade, métricas, comparações)
    - Relatórios de performance e tendências
    """
    
    def __init__(self, db_manager):
        """
        Inicializa DashboardViews com referência ao DatabaseManager.
        
        Args:
            db_manager: Instância do DatabaseManager
        """
        self.db = db_manager
        
    def get_operational_kpis(self) -> Dict[str, Any]:
        """
        Calcula KPIs operacionais principais.
        
        Returns:
            Dicionário com KPIs: total_items, pct_ok, pct_monitorar, pct_inspecionar, pct_parar
        """
        try:
            operational_view = self.db.get_operational_status_view()
            
            if operational_view.empty:
                return {
                    'total_items': 0,
                    'pct_ok': 0,
                    'pct_monitorar': 0,
                    'pct_inspecionar': 0,
                    'pct_parar': 0,
                    'items_criticos': 0
                }
            
            total_items = len(operational_view)
            status_counts = operational_view['status_final'].value_counts()
            
            kpis = {
                'total_items': total_items,
                'pct_ok': (status_counts.get('OK', 0) / total_items) * 100,
                'pct_monitorar': (status_counts.get('Monitorar', 0) / total_items) * 100,
                'pct_inspecionar': (status_counts.get('Inspecionar', 0) / total_items) * 100,
                'pct_parar': (status_counts.get('Parar', 0) / total_items) * 100,
                'items_criticos': status_counts.get('Parar', 0) + status_counts.get('Inspecionar', 0)
            }
            
            # Adicionar tendência se houver dados históricos
            kpis.update(self._calculate_trends())
            
            logger.info(f"KPIs calculados: {total_items} itens, {kpis['items_criticos']} críticos")
            
            return kpis
            
        except Exception as e:
            logger.error(f"Erro ao calcular KPIs operacionais: {str(e)}")
            return {}
    
    def get_status_distribution(self) -> pd.DataFrame:
        """
        Retorna distribuição de status para gráfico pizza/donut.
        
        Returns:
            DataFrame com colunas: status, count, percentage
        """
        try:
            operational_view = self.db.get_operational_status_view()
            
            if operational_view.empty:
                return pd.DataFrame(columns=['status', 'count', 'percentage'])
            
            status_counts = operational_view['status_final'].value_counts()
            total = len(operational_view)
            
            distribution = pd.DataFrame({
                'status': status_counts.index,
                'count': status_counts.values,
                'percentage': (status_counts.values / total) * 100
            })
            
            # Ordenar por prioridade (Parar > Inspecionar > Monitorar > OK)
            status_order = ['Parar', 'Inspecionar', 'Monitorar', 'OK']
            distribution['order'] = distribution['status'].map(
                {status: i for i, status in enumerate(status_order)}
            )
            distribution = distribution.sort_values('order').drop('order', axis=1)
            
            return distribution
            
        except Exception as e:
            logger.error(f"Erro ao calcular distribuição de status: {str(e)}")
            return pd.DataFrame(columns=['status', 'count', 'percentage'])
    
    def get_risk_by_type_detailed(self) -> pd.DataFrame:
        """
        Retorna análise detalhada de risco por tipo de máquina.
        
        Returns:
            DataFrame com análise completa por tipo
        """
        try:
            operational_view = self.db.get_operational_status_view()
            
            if operational_view.empty:
                return pd.DataFrame()
            
            # Análise por tipo
            risk_analysis = operational_view.groupby('tipo').agg({
                'id': 'count',
                'prob_falha': ['mean', 'max', 'std'],
                'status_final': lambda x: (x.isin(['Parar', 'Inspecionar'])).sum()
            }).round(3)
            
            # Flatten column names
            risk_analysis.columns = ['total_items', 'prob_media', 'prob_maxima', 'prob_std', 'items_criticos']
            risk_analysis = risk_analysis.reset_index()
            
            # Calcular percentuais
            risk_analysis['pct_criticos'] = (
                risk_analysis['items_criticos'] / risk_analysis['total_items'] * 100
            ).round(1)
            
            # Classificar tipos por criticidade
            risk_analysis['nivel_risco'] = risk_analysis['pct_criticos'].apply(
                lambda x: 'Alto' if x >= 20 else 'Médio' if x >= 10 else 'Baixo'
            )
            
            # Ordenar por percentual crítico
            risk_analysis = risk_analysis.sort_values('pct_criticos', ascending=False)
            
            return risk_analysis
            
        except Exception as e:
            logger.error(f"Erro ao calcular risco por tipo: {str(e)}")
            return pd.DataFrame()
    
    def get_top_risk_detailed(self, n: int = 10) -> pd.DataFrame:
        """
        Retorna análise detalhada dos itens de maior risco.
        
        Args:
            n: Número de itens a retornar
            
        Returns:
            DataFrame com análise detalhada dos top N
        """
        try:
            operational_view = self.db.get_operational_status_view()
            
            if operational_view.empty:
                return pd.DataFrame()
            
            # Juntar com dados de medidas para variáveis-chave
            if not self.db.medidas.empty:
                detailed_view = operational_view.merge(
                    self.db.medidas[['id', 'delta_temp', 'carga_mecanica', 'temperatura_processo', 
                                   'torque', 'velocidade_rotacional', 'desgaste_da_ferramenta']],
                    on='id',
                    how='left'
                )
            else:
                detailed_view = operational_view
            
            # Ordenar por probabilidade de falha
            top_risk = detailed_view.sort_values('prob_falha', ascending=False).head(n)
            
            # Adicionar ranking
            top_risk = top_risk.reset_index(drop=True)
            top_risk['ranking'] = range(1, len(top_risk) + 1)
            
            # Adicionar alertas baseados em thresholds
            config = self.db.get_current_config()
            top_risk['alerta'] = top_risk['prob_falha'].apply(
                lambda x: 'CRÍTICO' if x >= config['threshold_parar'] else 
                         'ATENÇÃO' if x >= config.get('threshold_inspecionar', 0.5) else 'NORMAL'
            )
            
            return top_risk
            
        except Exception as e:
            logger.error(f"Erro ao calcular top risk: {str(e)}")
            return pd.DataFrame()
    
    def get_correlation_analysis(self) -> pd.DataFrame:
        """
        Retorna análise de correlação entre variáveis.
        
        Returns:
            DataFrame com matriz de correlação
        """
        try:
            if self.db.medidas.empty:
                return pd.DataFrame()
            
            # Selecionar variáveis numéricas relevantes
            numeric_cols = [
                'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
                'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta',
                'delta_temp', 'carga_mecanica'
            ]
            
            available_cols = [col for col in numeric_cols if col in self.db.medidas.columns]
            
            if len(available_cols) < 2:
                return pd.DataFrame()
            
            correlation_matrix = self.db.medidas[available_cols].corr()
            
            return correlation_matrix
            
        except Exception as e:
            logger.error(f"Erro ao calcular correlações: {str(e)}")
            return pd.DataFrame()
    
    def get_data_quality_summary(self) -> Dict[str, Any]:
        """
        Retorna resumo de qualidade dos dados para dashboard analítico.
        
        Returns:
            Dicionário com métricas de qualidade
        """
        try:
            quality_report = self.db.get_data_quality_report()
            
            # Resumir informações principais
            summary = {
                'total_tables': len([t for t in quality_report.keys() if quality_report[t].get('rows', 0) > 0]),
                'total_records': sum([quality_report[t].get('rows', 0) for t in quality_report.keys()]),
                'total_missing': 0,
                'memory_usage_mb': 0,
                'data_types': {},
                'missing_by_table': {}
            }
            
            for table_name, table_info in quality_report.items():
                if table_info.get('status') == 'empty':
                    continue
                
                # Somar valores ausentes
                if 'missing_values' in table_info:
                    table_missing = sum(table_info['missing_values'].values())
                    summary['total_missing'] += table_missing
                    summary['missing_by_table'][table_name] = table_missing
                
                # Somar uso de memória
                summary['memory_usage_mb'] += table_info.get('memory_usage_mb', 0)
                
                # Coletar tipos de dados
                if 'dtypes' in table_info:
                    for col, dtype in table_info['dtypes'].items():
                        summary['data_types'][f"{table_name}.{col}"] = dtype
            
            summary['memory_usage_mb'] = round(summary['memory_usage_mb'], 2)
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao calcular resumo de qualidade: {str(e)}")
            return {}
    
    def get_model_performance_summary(self) -> Dict[str, Any]:
        """
        Retorna resumo de performance dos modelos.
        
        Returns:
            Dicionário com métricas de performance
        """
        try:
            if self.db.predicoes.empty:
                return {
                    'total_predictions': 0,
                    'models_used': [],
                    'avg_confidence': 0,
                    'prediction_distribution': {}
                }
            
            predictions = self.db.predicoes
            
            summary = {
                'total_predictions': len(predictions),
                'models_used': predictions['modelo'].unique().tolist() if 'modelo' in predictions.columns else [],
                'avg_confidence': predictions['prob_falha'].mean() if 'prob_falha' in predictions.columns else 0,
                'prediction_distribution': predictions['status_final'].value_counts().to_dict() if 'status_final' in predictions.columns else {},
                'latest_prediction': predictions['created_at'].max() if 'created_at' in predictions.columns else None
            }
            
            # Adicionar estatísticas por modelo
            if 'modelo' in predictions.columns and 'prob_falha' in predictions.columns:
                model_stats = predictions.groupby('modelo')['prob_falha'].agg(['count', 'mean', 'std']).round(3)
                summary['model_statistics'] = model_stats.to_dict('index')
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao calcular performance dos modelos: {str(e)}")
            return {}
    
    def get_temporal_trends(self, days: int = 7) -> pd.DataFrame:
        """
        Retorna tendências temporais das predições.
        
        Args:
            days: Número de dias para análise
            
        Returns:
            DataFrame com tendências temporais
        """
        try:
            if self.db.predicoes.empty or 'created_at' not in self.db.predicoes.columns:
                return pd.DataFrame()
            
            # Filtrar últimos N dias
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_predictions = self.db.predicoes[
                self.db.predicoes['created_at'] >= cutoff_date
            ].copy()
            
            if recent_predictions.empty:
                return pd.DataFrame()
            
            # Agrupar por data
            recent_predictions['date'] = recent_predictions['created_at'].dt.date
            
            trends = recent_predictions.groupby('date').agg({
                'prob_falha': ['count', 'mean', 'max'],
                'status_final': lambda x: (x.isin(['Parar', 'Inspecionar'])).sum()
            }).round(3)
            
            # Flatten column names
            trends.columns = ['total_predictions', 'avg_prob', 'max_prob', 'critical_items']
            trends = trends.reset_index()
            
            return trends
            
        except Exception as e:
            logger.error(f"Erro ao calcular tendências temporais: {str(e)}")
            return pd.DataFrame()
    
    def get_feature_distribution_stats(self) -> Dict[str, Dict[str, float]]:
        """
        Retorna estatísticas de distribuição das features principais.
        
        Returns:
            Dicionário com estatísticas por feature
        """
        try:
            if self.db.medidas.empty:
                return {}
            
            # Features principais para análise
            key_features = [
                'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
                'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta',
                'delta_temp', 'carga_mecanica'
            ]
            
            available_features = [f for f in key_features if f in self.db.medidas.columns]
            
            stats = {}
            for feature in available_features:
                series = self.db.medidas[feature].dropna()
                
                if len(series) > 0:
                    stats[feature] = {
                        'mean': float(series.mean()),
                        'median': float(series.median()),
                        'std': float(series.std()),
                        'min': float(series.min()),
                        'max': float(series.max()),
                        'q25': float(series.quantile(0.25)),
                        'q75': float(series.quantile(0.75)),
                        'skewness': float(series.skew()),
                        'kurtosis': float(series.kurtosis()),
                        'count': int(len(series))
                    }
            
            return stats
            
        except Exception as e:
            logger.error(f"Erro ao calcular estatísticas de distribuição: {str(e)}")
            return {}
    
    def get_threshold_impact_analysis(self, threshold_range: Tuple[float, float] = (0.3, 0.8),
                                    steps: int = 11) -> pd.DataFrame:
        """
        Analisa impacto de diferentes thresholds na classificação.
        
        Args:
            threshold_range: Range de thresholds para testar
            steps: Número de pontos a testar
            
        Returns:
            DataFrame com análise de impacto
        """
        try:
            operational_view = self.db.get_operational_status_view()
            
            if operational_view.empty or 'prob_falha' not in operational_view.columns:
                return pd.DataFrame()
            
            thresholds = np.linspace(threshold_range[0], threshold_range[1], steps)
            impact_analysis = []
            
            for threshold in thresholds:
                # Simular classificação com este threshold
                parar_count = (operational_view['prob_falha'] >= threshold).sum()
                inspecionar_count = (
                    (operational_view['prob_falha'] >= threshold - 0.1) & 
                    (operational_view['prob_falha'] < threshold)
                ).sum()
                ok_count = (operational_view['prob_falha'] < threshold - 0.1).sum()
                
                total = len(operational_view)
                
                impact_analysis.append({
                    'threshold': round(threshold, 2),
                    'parar_count': parar_count,
                    'inspecionar_count': inspecionar_count,
                    'ok_count': ok_count,
                    'pct_parar': round((parar_count / total) * 100, 1),
                    'pct_inspecionar': round((inspecionar_count / total) * 100, 1),
                    'pct_ok': round((ok_count / total) * 100, 1)
                })
            
            return pd.DataFrame(impact_analysis)
            
        except Exception as e:
            logger.error(f"Erro ao analisar impacto de thresholds: {str(e)}")
            return pd.DataFrame()
    
    def _calculate_trends(self) -> Dict[str, float]:
        """Calcula tendências baseadas em dados históricos."""
        try:
            if self.db.predicoes.empty or 'created_at' not in self.db.predicoes.columns:
                return {'trend_critical': 0, 'trend_avg_prob': 0}
            
            # Comparar últimas 24h com 24h anteriores
            now = datetime.now()
            last_24h = self.db.predicoes[
                self.db.predicoes['created_at'] >= now - timedelta(hours=24)
            ]
            prev_24h = self.db.predicoes[
                (self.db.predicoes['created_at'] >= now - timedelta(hours=48)) &
                (self.db.predicoes['created_at'] < now - timedelta(hours=24))
            ]
            
            if last_24h.empty or prev_24h.empty:
                return {'trend_critical': 0, 'trend_avg_prob': 0}
            
            # Calcular tendências
            last_critical = (last_24h['status_final'].isin(['Parar', 'Inspecionar'])).mean()
            prev_critical = (prev_24h['status_final'].isin(['Parar', 'Inspecionar'])).mean()
            
            last_avg_prob = last_24h['prob_falha'].mean()
            prev_avg_prob = prev_24h['prob_falha'].mean()
            
            return {
                'trend_critical': round((last_critical - prev_critical) * 100, 1),
                'trend_avg_prob': round((last_avg_prob - prev_avg_prob) * 100, 1)
            }
            
        except Exception as e:
            logger.warning(f"Erro ao calcular tendências: {str(e)}")
            return {'trend_critical': 0, 'trend_avg_prob': 0}

class DataViews:
    """
    Classe complementar para views específicas dos dashboards.
    Implementa as views operacionais básicas conforme especificação.
    """
    
    def __init__(self, db_manager):
        self.db = db_manager
    
    def get_operational_status_view(self) -> pd.DataFrame:
        """
        Cria view operacional com classificação OK/Monitorar/Inspecionar/Parar.
        
        Returns:
            DataFrame com colunas: id, tipo, prob_falha, status, prioridade
        """
        try:
            # Obter dados das predições
            predicoes = self.db.get_table('predicoes')
            itens = self.db.get_table('itens')
            
            if predicoes.empty or itens.empty:
                return pd.DataFrame(columns=['id', 'tipo', 'prob_falha', 'status', 'prioridade'])
            
            # Merge para obter informações completas
            view = predicoes.merge(itens[['id', 'tipo']], on='id', how='left')
            
            # Obter configuração atual de thresholds
            config = self.db.get_current_config()
            threshold_parar = config.get('threshold_parar', 0.8)
            threshold_inspecionar = config.get('threshold_inspecionar', 0.5)
            threshold_monitorar = config.get('threshold_monitorar', 0.3)
            
            # Classificar status baseado em probabilidade
            def classify_status(prob_falha):
                if prob_falha >= threshold_parar:
                    return 'Parar'
                elif prob_falha >= threshold_inspecionar:
                    return 'Inspecionar'
                elif prob_falha >= threshold_monitorar:
                    return 'Monitorar'
                else:
                    return 'OK'
            
            def get_priority(status):
                priority_map = {'Parar': 1, 'Inspecionar': 2, 'Monitorar': 3, 'OK': 4}
                return priority_map.get(status, 4)
            
            view['status'] = view['prob_falha'].apply(classify_status)
            view['prioridade'] = view['status'].apply(get_priority)
            
            # Ordenar por prioridade e probabilidade
            view = view.sort_values(['prioridade', 'prob_falha'], ascending=[True, False])
            
            return view[['id', 'tipo', 'prob_falha', 'status', 'prioridade']]
            
        except Exception as e:
            logger.error(f"Erro ao criar view operacional: {str(e)}")
            return pd.DataFrame(columns=['id', 'tipo', 'prob_falha', 'status', 'prioridade'])
    
    def get_risk_by_type_view(self) -> pd.DataFrame:
        """
        Agrega dados de risco por tipo de máquina para dashboard.
        
        Returns:
            DataFrame com estatísticas por tipo
        """
        try:
            operational_view = self.get_operational_status_view()
            
            if operational_view.empty:
                return pd.DataFrame()
            
            # Agregações por tipo
            risk_by_type = operational_view.groupby('tipo').agg({
                'id': 'count',
                'prob_falha': ['mean', 'max', 'std'],
            }).round(4)
            
            # Flatten column names
            risk_by_type.columns = ['total_maquinas', 'prob_media', 'prob_maxima', 'prob_std']
            
            # Adicionar contagem por status
            status_counts = operational_view.groupby(['tipo', 'status']).size().unstack(fill_value=0)
            
            # Merge com dados agregados
            risk_by_type = risk_by_type.join(status_counts, how='left').fillna(0)
            
            # Calcular percentuais para cada status
            for status in ['OK', 'Monitorar', 'Inspecionar', 'Parar']:
                if status in risk_by_type.columns:
                    risk_by_type[f'perc_{status.lower()}'] = (
                        risk_by_type[status] / risk_by_type['total_maquinas'] * 100
                    ).round(2)
            
            # Adicionar classificação de risco por tipo
            risk_by_type['nivel_risco'] = risk_by_type['perc_parar'].apply(
                lambda x: 'Alto' if x >= 20 else 'Médio' if x >= 10 else 'Baixo'
            )
            
            return risk_by_type.reset_index().sort_values('perc_parar', ascending=False)
            
        except Exception as e:
            logger.error(f"Erro ao criar view de risco por tipo: {str(e)}")
            return pd.DataFrame()
    
    def get_top_risk_machines(self, limit: int = 10) -> pd.DataFrame:
        """
        Retorna ranking das máquinas com maior risco para priorização.
        
        Args:
            limit: Número máximo de máquinas a retornar
            
        Returns:
            DataFrame ordenado por probabilidade de falha
        """
        try:
            operational_view = self.get_operational_status_view()
            
            if operational_view.empty:
                return pd.DataFrame()
            
            # Obter dados adicionais das medidas para contexto
            medidas = self.db.get_table('medidas')
            
            if not medidas.empty:
                # Merge com dados de medidas para contexto adicional
                top_risk = operational_view.merge(
                    medidas[['id', 'temperatura_ar', 'temperatura_processo', 
                           'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta']],
                    on='id', 
                    how='left'
                )
                
                # Adicionar variáveis derivadas para contexto
                if 'delta_temp' not in top_risk.columns:
                    top_risk['delta_temp'] = top_risk['temperatura_processo'] - top_risk['temperatura_ar']
                if 'carga_mecanica' not in top_risk.columns:
                    top_risk['carga_mecanica'] = top_risk['torque'] * top_risk['velocidade_rotacional']
            else:
                top_risk = operational_view
            
            # Filtrar apenas máquinas críticas (Parar ou Inspecionar)
            critical_machines = top_risk[top_risk['status'].isin(['Parar', 'Inspecionar'])]
            
            # Se não há máquinas críticas suficientes, incluir as de maior probabilidade
            if len(critical_machines) < limit:
                top_risk = top_risk.head(limit)
            else:
                top_risk = critical_machines.head(limit)
            
            # Adicionar ranking
            top_risk = top_risk.reset_index(drop=True)
            top_risk['ranking'] = range(1, len(top_risk) + 1)
            
            # Adicionar recomendação de ação
            def get_action_recommendation(row):
                if row['status'] == 'Parar':
                    return 'Parar máquina imediatamente'
                elif row['status'] == 'Inspecionar':
                    return 'Agendar inspeção urgente'
                elif row['status'] == 'Monitorar':
                    return 'Monitorar de perto'
                else:
                    return 'Operação normal'
            
            top_risk['recomendacao'] = top_risk.apply(get_action_recommendation, axis=1)
            
            return top_risk
            
        except Exception as e:
            logger.error(f"Erro ao criar ranking de máquinas críticas: {str(e)}")
            return pd.DataFrame()
    
    def get_dashboard_summary(self) -> Dict[str, Any]:
        """
        Retorna resumo completo para dashboard operacional.
        
        Returns:
            Dicionário com todos os dados necessários para o dashboard
        """
        try:
            operational_view = self.get_operational_status_view()
            
            if operational_view.empty:
                return {
                    'kpis': {'total_maquinas': 0, 'criticas': 0, 'ok': 0},
                    'distribuicao_status': pd.DataFrame(),
                    'risco_por_tipo': pd.DataFrame(),
                    'top_criticas': pd.DataFrame()
                }
            
            # KPIs principais
            total_maquinas = len(operational_view)
            status_counts = operational_view['status'].value_counts()
            
            kpis = {
                'total_maquinas': total_maquinas,
                'criticas': status_counts.get('Parar', 0) + status_counts.get('Inspecionar', 0),
                'ok': status_counts.get('OK', 0),
                'monitorar': status_counts.get('Monitorar', 0),
                'perc_criticas': round((status_counts.get('Parar', 0) + status_counts.get('Inspecionar', 0)) / total_maquinas * 100, 1),
                'prob_media': round(operational_view['prob_falha'].mean(), 3)
            }
            
            # Distribuição de status
            distribuicao = operational_view['status'].value_counts().reset_index()
            distribuicao.columns = ['status', 'count']
            distribuicao['percentage'] = (distribuicao['count'] / total_maquinas * 100).round(1)
            
            return {
                'kpis': kpis,
                'distribuicao_status': distribuicao,
                'risco_por_tipo': self.get_risk_by_type_view(),
                'top_criticas': self.get_top_risk_machines()
            }
            
        except Exception as e:
            logger.error(f"Erro ao criar resumo do dashboard: {str(e)}")
            return {
                'kpis': {'total_maquinas': 0, 'criticas': 0, 'ok': 0},
                'distribuicao_status': pd.DataFrame(),
                'risco_por_tipo': pd.DataFrame(),
                'top_criticas': pd.DataFrame()
            }