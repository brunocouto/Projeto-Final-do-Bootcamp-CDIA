"""
Módulo de gerenciamento de banco de dados em memória.

Este módulo implementa a classe DatabaseManager que gerencia todas as tabelas
do sistema em memória usando Pandas DataFrames, seguindo o esquema definido
na arquitetura do projeto.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import logging
import os

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Gerenciador de banco de dados em memória usando Pandas DataFrames.
    
    Responsável por:
    - Carregar dados iniciais dos CSVs (seed)
    - Manter estruturas de dados em memória
    - Criar variáveis derivadas
    - Fornecer views para dashboards
    - Validar qualidade dos dados
    """
    
    def __init__(self):
        """Inicializa o DatabaseManager com estruturas vazias."""
        # Tabelas principais
        self.itens: pd.DataFrame = pd.DataFrame()
        self.medidas: pd.DataFrame = pd.DataFrame()
        self.treino: pd.DataFrame = pd.DataFrame()
        self.predicoes: pd.DataFrame = pd.DataFrame()
        self.configuracoes: pd.DataFrame = pd.DataFrame()
        
        # Estado de inicialização
        self._initialized = False
        self._seed_data = {}
        
        logger.info("DatabaseManager inicializado")
    
    def load_from_csv(self, csv_paths: Dict[str, str]) -> None:
        """
        Carrega dados iniciais dos CSVs fornecidos.
        
        Args:
            csv_paths: Dicionário com caminhos dos CSVs
                      {'train': 'path/to/train.csv', 'test': 'path/to/test.csv'}
        """
        try:
            logger.info("Iniciando carregamento dos CSVs...")
            
            # Carregar dados de treino
            if 'train' in csv_paths and os.path.exists(csv_paths['train']):
                train_data = pd.read_csv(csv_paths['train'])
                logger.info(f"Dados de treino carregados: {train_data.shape}")
                self._process_train_data(train_data)
            
            # Carregar dados de teste
            if 'test' in csv_paths and os.path.exists(csv_paths['test']):
                test_data = pd.read_csv(csv_paths['test'])
                logger.info(f"Dados de teste carregados: {test_data.shape}")
                self._process_test_data(test_data)
            
            # Criar variáveis derivadas
            self.create_derived_features()
            
            # Inicializar configurações padrão
            self._initialize_default_config()
            
            # Validar dados carregados
            self._validate_data()
            
            self._initialized = True
            logger.info("Carregamento dos dados concluído com sucesso")
            
        except Exception as e:
            logger.error(f"Erro ao carregar CSVs: {str(e)}")
            raise
    
    def _process_train_data(self, train_data: pd.DataFrame) -> None:
        """Processa dados de treino e popula tabelas."""
        # Identificar colunas disponíveis
        expected_cols = [
            'id', 'id_produto', 'tipo', 'temperatura_ar', 'temperatura_processo',
            'umidade_relativa', 'velocidade_rotacional', 'torque', 
            'desgaste_da_ferramenta'
        ]
        
        # Mapear nomes de colunas se necessário (flexibilidade para diferentes formatos)
        col_mapping = self._detect_column_mapping(train_data.columns)
        train_data = train_data.rename(columns=col_mapping)
        
        # Extrair tabela itens
        item_cols = ['id', 'id_produto', 'tipo']
        available_item_cols = [col for col in item_cols if col in train_data.columns]
        
        if 'id' not in available_item_cols:
            # Criar ID se não existir
            train_data['id'] = range(1, len(train_data) + 1)
            available_item_cols.append('id')
        
        self.itens = train_data[available_item_cols].drop_duplicates().reset_index(drop=True)
        
        # Extrair tabela medidas
        measure_cols = [
            'id', 'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
            'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta'
        ]
        available_measure_cols = [col for col in measure_cols if col in train_data.columns]
        self.medidas = train_data[available_measure_cols].copy()
        
        # Extrair tabela treino (rótulos)
        label_cols = [col for col in train_data.columns if 'falha' in col.lower()]
        if label_cols:
            treino_cols = ['id'] + label_cols
            self.treino = train_data[treino_cols].copy()
            
            # Mapear falha_maquina para falha se necessário
            if 'falha_maquina' in self.treino.columns and 'falha' not in self.treino.columns:
                # Converter valores textuais para binário
                def convert_to_binary(x):
                    x_str = str(x).lower().strip()
                    if x_str in ['sim', 'yes', 'true', '1', 'y']:
                        return 1
                    elif x_str in ['não', 'no', 'false', '0', 'n']:
                        return 0
                    else:
                        return 0  # Default para valores desconhecidos
                
                self.treino['falha'] = self.treino['falha_maquina'].apply(convert_to_binary)
        
        # Armazenar dados originais para reset
        self._seed_data['train'] = train_data.copy()
    
    def _process_test_data(self, test_data: pd.DataFrame) -> None:
        """Processa dados de teste."""
        # Mapear nomes de colunas
        col_mapping = self._detect_column_mapping(test_data.columns)
        test_data = test_data.rename(columns=col_mapping)
        
        if 'id' not in test_data.columns:
            test_data['id'] = range(len(self.itens) + 1, len(self.itens) + len(test_data) + 1)
        
        # Adicionar aos dados existentes
        item_cols = ['id', 'id_produto', 'tipo']
        available_item_cols = [col for col in item_cols if col in test_data.columns]
        
        if available_item_cols:
            new_items = test_data[available_item_cols].drop_duplicates()
            self.itens = pd.concat([self.itens, new_items], ignore_index=True).drop_duplicates()
        
        # Adicionar medidas
        measure_cols = [
            'id', 'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
            'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta'
        ]
        available_measure_cols = [col for col in measure_cols if col in test_data.columns]
        
        if available_measure_cols:
            new_measures = test_data[available_measure_cols]
            self.medidas = pd.concat([self.medidas, new_measures], ignore_index=True)
        
        # Armazenar dados originais para reset
        self._seed_data['test'] = test_data.copy()
    
    def _detect_column_mapping(self, columns: List[str]) -> Dict[str, str]:
        """Detecta mapeamento de colunas para padronizar nomes."""
        mapping = {}
        
        # Mapeamentos comuns baseados no projeto SENAI
        column_patterns = {
            'temperatura_ar': ['temperatura_ar', 'temp_ar', 'air_temperature'],
            'temperatura_processo': ['temperatura_processo', 'temp_processo', 'process_temperature'],
            'umidade_relativa': ['umidade_relativa', 'humidity', 'relative_humidity'],
            'velocidade_rotacional': ['velocidade_rotacional', 'rotational_speed', 'rpm'],
            'torque': ['torque', 'torque_nm'],
            'desgaste_da_ferramenta': ['desgaste_da_ferramenta', 'tool_wear', 'wear'],
            'id_produto': ['id_produto', 'product_id', 'produto'],
            'tipo': ['tipo', 'type', 'machine_type']
        }
        
        for standard_name, patterns in column_patterns.items():
            for col in columns:
                if col.lower() in [p.lower() for p in patterns]:
                    mapping[col] = standard_name
                    break
        
        return mapping
    
    def create_derived_features(self) -> None:
        """Cria variáveis derivadas conforme especificação."""
        if self.medidas.empty:
            logger.warning("Tabela medidas vazia, não é possível criar features derivadas")
            return
        
        try:
            # delta_temp = temperatura_processo - temperatura_ar
            if 'temperatura_processo' in self.medidas.columns and 'temperatura_ar' in self.medidas.columns:
                self.medidas['delta_temp'] = (
                    self.medidas['temperatura_processo'] - self.medidas['temperatura_ar']
                )
                logger.info("Feature delta_temp criada")
            
            # carga_mecanica = torque × velocidade_rotacional
            if 'torque' in self.medidas.columns and 'velocidade_rotacional' in self.medidas.columns:
                self.medidas['carga_mecanica'] = (
                    self.medidas['torque'] * self.medidas['velocidade_rotacional']
                )
                logger.info("Feature carga_mecanica criada")
            
            # Adicionar timestamp se não existir
            if 'timestamp' not in self.medidas.columns:
                self.medidas['timestamp'] = datetime.now()
            
        except Exception as e:
            logger.error(f"Erro ao criar features derivadas: {str(e)}")
            raise
    
    def _initialize_default_config(self) -> None:
        """Inicializa configurações padrão do sistema."""
        default_config = {
            'threshold_ok': 0.40,
            'threshold_parar': 0.60,
            'custo_fp': 100.0,
            'custo_fn': 1000.0,
            'notas': 'Configuração inicial padrão'
        }
        
        self.configuracoes = pd.DataFrame([default_config])
        logger.info("Configurações padrão inicializadas")
    
    def _validate_data(self) -> None:
        """Valida qualidade e consistência dos dados carregados."""
        validation_results = {
            'itens': self._validate_table(self.itens, 'itens'),
            'medidas': self._validate_table(self.medidas, 'medidas'),
            'treino': self._validate_table(self.treino, 'treino') if not self.treino.empty else {},
        }
        
        # Log resultados da validação
        for table_name, results in validation_results.items():
            if results:
                logger.info(f"Validação {table_name}: {results}")
    
    def _validate_table(self, df: pd.DataFrame, table_name: str) -> Dict[str, Any]:
        """Valida uma tabela específica."""
        if df.empty:
            return {'status': 'empty'}
        
        results = {
            'rows': len(df),
            'columns': len(df.columns),
            'missing_values': df.isnull().sum().sum(),
            'duplicates': df.duplicated().sum()
        }
        
        # Validações específicas por tabela
        if table_name == 'medidas':
            # Validar faixas plausíveis
            if 'temperatura_ar' in df.columns:
                temp_ar_range = (df['temperatura_ar'].min(), df['temperatura_ar'].max())
                results['temperatura_ar_range'] = temp_ar_range
                
                # Alertar se fora da faixa esperada (-50°C a 200°C)
                if temp_ar_range[0] < -50 or temp_ar_range[1] > 200:
                    logger.warning(f"Temperatura ar fora da faixa esperada: {temp_ar_range}")
            
            if 'umidade_relativa' in df.columns:
                humidity_range = (df['umidade_relativa'].min(), df['umidade_relativa'].max())
                results['umidade_range'] = humidity_range
                
                # Alertar se fora da faixa 0-100%
                if humidity_range[0] < 0 or humidity_range[1] > 100:
                    logger.warning(f"Umidade fora da faixa esperada: {humidity_range}")
        
        return results
    
    def get_operational_status_view(self) -> pd.DataFrame:
        """
        Retorna view operacional com status atual das máquinas.
        
        Returns:
            DataFrame com colunas: id, id_produto, tipo, prob_falha, status_final
        """
        if self.predicoes.empty:
            # Se não há predições, retornar dados básicos
            base_view = self.itens.copy()
            base_view['prob_falha'] = 0.0
            base_view['status_final'] = 'OK'
            return base_view
        
        # Pegar última predição por item
        latest_predictions = (
            self.predicoes.sort_values('created_at')
            .groupby('id')
            .last()
            .reset_index()
        )
        
        # Juntar com dados dos itens
        operational_view = self.itens.merge(
            latest_predictions[['id', 'prob_falha', 'status_final']], 
            on='id', 
            how='left'
        )
        
        # Preencher valores ausentes
        operational_view['prob_falha'] = operational_view['prob_falha'].fillna(0.0)
        operational_view['status_final'] = operational_view['status_final'].fillna('OK')
        
        return operational_view
    
    def get_risk_by_type_view(self) -> pd.DataFrame:
        """
        Retorna agregação de risco por tipo de máquina.
        
        Returns:
            DataFrame com colunas: tipo, total_items, pct_acima_threshold
        """
        operational_view = self.get_operational_status_view()
        
        if operational_view.empty:
            return pd.DataFrame(columns=['tipo', 'total_items', 'pct_acima_threshold'])
        
        # Obter threshold atual
        threshold_parar = self.get_current_config()['threshold_parar']
        
        # Calcular estatísticas por tipo
        risk_by_type = operational_view.groupby('tipo').agg({
            'id': 'count',
            'prob_falha': lambda x: (x >= threshold_parar).mean() * 100
        }).reset_index()
        
        risk_by_type.columns = ['tipo', 'total_items', 'pct_acima_threshold']
        
        return risk_by_type.sort_values('pct_acima_threshold', ascending=False)
    
    def get_top_risk_view(self, n: int = 10) -> pd.DataFrame:
        """
        Retorna top N máquinas com maior risco.
        
        Args:
            n: Número de itens a retornar
            
        Returns:
            DataFrame com top N máquinas ordenadas por prob_falha
        """
        operational_view = self.get_operational_status_view()
        
        if operational_view.empty:
            return pd.DataFrame()
        
        # Adicionar variáveis-chave das medidas
        if not self.medidas.empty:
            medidas_key = self.medidas[['id', 'delta_temp', 'carga_mecanica']].copy()
            operational_view = operational_view.merge(medidas_key, on='id', how='left')
        
        # Ordenar por probabilidade de falha e retornar top N
        top_risk = operational_view.sort_values('prob_falha', ascending=False).head(n)
        
        return top_risk
    
    def get_current_config(self) -> Dict[str, Any]:
        """Retorna configuração atual do sistema."""
        if self.configuracoes.empty:
            self._initialize_default_config()
        
        return self.configuracoes.iloc[0].to_dict()
    
    def update_config(self, new_config: Dict[str, Any]) -> None:
        """
        Atualiza configuração do sistema.
        
        Args:
            new_config: Dicionário com novas configurações
        """
        current_config = self.get_current_config()
        current_config.update(new_config)
        
        self.configuracoes = pd.DataFrame([current_config])
        logger.info(f"Configuração atualizada: {new_config}")
    
    def add_predictions(self, predictions_df: pd.DataFrame) -> None:
        """
        Adiciona novas predições ao banco.
        
        Args:
            predictions_df: DataFrame com predições
        """
        if predictions_df.empty:
            return
        
        # Adicionar metadados
        predictions_df = predictions_df.copy()
        predictions_df['created_at'] = datetime.now()
        
        if 'id_pred' not in predictions_df.columns:
            # Gerar IDs sequenciais
            start_id = len(self.predicoes) + 1
            predictions_df['id_pred'] = range(start_id, start_id + len(predictions_df))
        
        # Adicionar ao banco
        self.predicoes = pd.concat([self.predicoes, predictions_df], ignore_index=True)
        logger.info(f"Adicionadas {len(predictions_df)} predições")
    
    def reset_to_seed(self) -> None:
        """Reseta banco para estado inicial (dados do seed)."""
        if not self._seed_data:
            logger.warning("Nenhum dado de seed disponível para reset")
            return
        
        try:
            # Reprocessar dados originais
            if 'train' in self._seed_data:
                self._process_train_data(self._seed_data['train'])
            
            if 'test' in self._seed_data:
                self._process_test_data(self._seed_data['test'])
            
            # Recriar features derivadas
            self.create_derived_features()
            
            # Limpar predições
            self.predicoes = pd.DataFrame()
            
            # Reinicializar configurações
            self._initialize_default_config()
            
            logger.info("Reset para estado inicial concluído")
            
        except Exception as e:
            logger.error(f"Erro durante reset: {str(e)}")
            raise
    
    def get_data_quality_report(self) -> Dict[str, Any]:
        """
        Gera relatório de qualidade dos dados.
        
        Returns:
            Dicionário com estatísticas de qualidade
        """
        report = {}
        
        for table_name, df in [
            ('itens', self.itens),
            ('medidas', self.medidas),
            ('treino', self.treino),
            ('predicoes', self.predicoes)
        ]:
            if df.empty:
                report[table_name] = {'status': 'empty'}
                continue
            
            report[table_name] = {
                'rows': len(df),
                'columns': len(df.columns),
                'missing_values': df.isnull().sum().to_dict(),
                'dtypes': df.dtypes.astype(str).to_dict(),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
            }
            
            # Estatísticas numéricas
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                report[table_name]['numeric_stats'] = df[numeric_cols].describe().to_dict()
        
        return report
    
    @property
    def is_initialized(self) -> bool:
        """Verifica se o banco foi inicializado."""
        return self._initialized
    
    def __repr__(self) -> str:
        """Representação string do DatabaseManager."""
        status = "inicializado" if self._initialized else "não inicializado"
        return f"DatabaseManager({status}, {len(self.itens)} itens, {len(self.medidas)} medidas)"