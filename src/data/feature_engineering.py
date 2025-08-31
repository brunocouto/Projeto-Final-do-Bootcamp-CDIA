"""
Módulo de engenharia de features para manutenção preditiva.

Este módulo implementa funções para criação de variáveis derivadas,
tratamento de dados ausentes e transformações necessárias para
o modelo de machine learning.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Classe responsável pela engenharia de features do sistema.
    
    Implementa:
    - Criação de variáveis derivadas
    - Tratamento de valores ausentes
    - Detecção e tratamento de outliers
    - Transformações temporais (se aplicável)
    - Normalização e padronização
    """
    
    def __init__(self):
        """Inicializa o FeatureEngineer."""
        self.feature_stats = {}
        self.outlier_bounds = {}
        self.imputation_values = {}
        
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cria variáveis derivadas conforme especificação do projeto.
        
        Args:
            df: DataFrame com dados originais
            
        Returns:
            DataFrame com features derivadas adicionadas
        """
        df_enhanced = df.copy()
        
        try:
            # 1. Delta de temperatura (gradiente térmico)
            if 'temperatura_processo' in df.columns and 'temperatura_ar' in df.columns:
                df_enhanced['delta_temp'] = (
                    df_enhanced['temperatura_processo'] - df_enhanced['temperatura_ar']
                )
                logger.info("Feature delta_temp criada")
            
            # 2. Carga mecânica (proxy de esforço)
            if 'torque' in df.columns and 'velocidade_rotacional' in df.columns:
                df_enhanced['carga_mecanica'] = (
                    df_enhanced['torque'] * df_enhanced['velocidade_rotacional']
                )
                logger.info("Feature carga_mecanica criada")
            
            # 3. Razões e proporções úteis
            if 'temperatura_processo' in df.columns and 'temperatura_ar' in df.columns:
                # Evitar divisão por zero
                temp_ar_safe = df_enhanced['temperatura_ar'].replace(0, 0.1)
                df_enhanced['razao_temp'] = df_enhanced['temperatura_processo'] / temp_ar_safe
                logger.info("Feature razao_temp criada")
            
            # 4. Intensidade de uso da ferramenta
            if 'desgaste_da_ferramenta' in df.columns and 'velocidade_rotacional' in df.columns:
                df_enhanced['intensidade_uso'] = (
                    df_enhanced['desgaste_da_ferramenta'] * df_enhanced['velocidade_rotacional'] / 1000
                )
                logger.info("Feature intensidade_uso criada")
            
            # 5. Stress térmico combinado
            if 'delta_temp' in df_enhanced.columns and 'umidade_relativa' in df.columns:
                df_enhanced['stress_termico'] = (
                    df_enhanced['delta_temp'] * (1 + df_enhanced['umidade_relativa'] / 100)
                )
                logger.info("Feature stress_termico criada")
            
            # 6. Eficiência energética (torque por RPM)
            if 'torque' in df.columns and 'velocidade_rotacional' in df.columns:
                rpm_safe = df_enhanced['velocidade_rotacional'].replace(0, 1)
                df_enhanced['eficiencia_energetica'] = df_enhanced['torque'] / rpm_safe
                logger.info("Feature eficiencia_energetica criada")
            
            # 7. Features categóricas derivadas
            df_enhanced = self._create_categorical_features(df_enhanced)
            
            # 8. Features temporais (se timestamp disponível)
            if 'timestamp' in df_enhanced.columns:
                df_enhanced = self._create_temporal_features(df_enhanced)
            
            logger.info(f"Features derivadas criadas. Shape: {df_enhanced.shape}")
            
        except Exception as e:
            logger.error(f"Erro ao criar features derivadas: {str(e)}")
            raise
        
        return df_enhanced
    
    def _create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features categóricas derivadas."""
        df_cat = df.copy()
        
        # Categorizar temperatura
        if 'temperatura_processo' in df.columns:
            df_cat['categoria_temp'] = pd.cut(
                df_cat['temperatura_processo'],
                bins=[0, 50, 100, 150, float('inf')],
                labels=['Baixa', 'Normal', 'Alta', 'Crítica']
            )
        
        # Categorizar velocidade
        if 'velocidade_rotacional' in df.columns:
            df_cat['categoria_velocidade'] = pd.cut(
                df_cat['velocidade_rotacional'],
                bins=[0, 1000, 2000, 3000, float('inf')],
                labels=['Baixa', 'Normal', 'Alta', 'Muito_Alta']
            )
        
        # Categorizar desgaste
        if 'desgaste_da_ferramenta' in df.columns:
            df_cat['categoria_desgaste'] = pd.cut(
                df_cat['desgaste_da_ferramenta'],
                bins=[0, 50, 100, 200, float('inf')],
                labels=['Novo', 'Pouco_Usado', 'Usado', 'Muito_Usado']
            )
        
        return df_cat
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features temporais se timestamp estiver disponível."""
        df_temp = df.copy()
        
        if 'timestamp' not in df.columns:
            return df_temp
        
        try:
            # Converter para datetime se necessário
            if not pd.api.types.is_datetime64_any_dtype(df_temp['timestamp']):
                df_temp['timestamp'] = pd.to_datetime(df_temp['timestamp'])
            
            # Extrair componentes temporais
            df_temp['hora'] = df_temp['timestamp'].dt.hour
            df_temp['dia_semana'] = df_temp['timestamp'].dt.dayofweek
            df_temp['mes'] = df_temp['timestamp'].dt.month
            
            # Categorizar turnos
            df_temp['turno'] = df_temp['hora'].apply(self._categorize_shift)
            
            # Features cíclicas (para capturar periodicidade)
            df_temp['hora_sin'] = np.sin(2 * np.pi * df_temp['hora'] / 24)
            df_temp['hora_cos'] = np.cos(2 * np.pi * df_temp['hora'] / 24)
            df_temp['dia_sin'] = np.sin(2 * np.pi * df_temp['dia_semana'] / 7)
            df_temp['dia_cos'] = np.cos(2 * np.pi * df_temp['dia_semana'] / 7)
            
            logger.info("Features temporais criadas")
            
        except Exception as e:
            logger.warning(f"Erro ao criar features temporais: {str(e)}")
        
        return df_temp
    
    def _categorize_shift(self, hour: int) -> str:
        """Categoriza hora em turnos de trabalho."""
        if 6 <= hour < 14:
            return 'Manhã'
        elif 14 <= hour < 22:
            return 'Tarde'
        else:
            return 'Noite'
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'smart') -> pd.DataFrame:
        """
        Trata valores ausentes usando estratégias apropriadas.
        
        Args:
            df: DataFrame com dados
            strategy: Estratégia de imputação ('smart', 'median', 'mean', 'mode', 'drop')
            
        Returns:
            DataFrame com valores ausentes tratados
        """
        df_clean = df.copy()
        
        # Identificar colunas com valores ausentes
        missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
        
        if not missing_cols:
            logger.info("Nenhum valor ausente encontrado")
            return df_clean
        
        logger.info(f"Tratando valores ausentes em {len(missing_cols)} colunas")
        
        for col in missing_cols:
            missing_count = df_clean[col].isnull().sum()
            missing_pct = (missing_count / len(df_clean)) * 100
            
            logger.info(f"Coluna {col}: {missing_count} ausentes ({missing_pct:.1f}%)")
            
            if strategy == 'smart':
                df_clean = self._smart_imputation(df_clean, col)
            elif strategy == 'median':
                if df_clean[col].dtype in ['int64', 'float64']:
                    fill_value = df_clean[col].median()
                    df_clean[col].fillna(fill_value, inplace=True)
                    self.imputation_values[col] = fill_value
            elif strategy == 'mean':
                if df_clean[col].dtype in ['int64', 'float64']:
                    fill_value = df_clean[col].mean()
                    df_clean[col].fillna(fill_value, inplace=True)
                    self.imputation_values[col] = fill_value
            elif strategy == 'mode':
                fill_value = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 0
                df_clean[col].fillna(fill_value, inplace=True)
                self.imputation_values[col] = fill_value
            elif strategy == 'drop':
                # Remover linhas com valores ausentes (usar com cuidado)
                df_clean.dropna(subset=[col], inplace=True)
        
        logger.info(f"Tratamento concluído. Shape final: {df_clean.shape}")
        return df_clean
    
    def _smart_imputation(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Imputação inteligente baseada no tipo e contexto da coluna."""
        df_smart = df.copy()
        
        # Estratégias específicas por tipo de variável
        if col in ['temperatura_ar', 'temperatura_processo']:
            # Para temperaturas, usar mediana por tipo de máquina se disponível
            if 'tipo' in df.columns:
                fill_values = df_smart.groupby('tipo')[col].median()
                for tipo, fill_value in fill_values.items():
                    mask = (df_smart['tipo'] == tipo) & (df_smart[col].isnull())
                    df_smart.loc[mask, col] = fill_value
            else:
                fill_value = df_smart[col].median()
                df_smart[col].fillna(fill_value, inplace=True)
            
        elif col == 'umidade_relativa':
            # Umidade: usar mediana (mais robusta que média)
            fill_value = df_smart[col].median()
            df_smart[col].fillna(fill_value, inplace=True)
            
        elif col in ['velocidade_rotacional', 'torque']:
            # Para variáveis operacionais, usar mediana por tipo
            if 'tipo' in df.columns:
                fill_values = df_smart.groupby('tipo')[col].median()
                for tipo, fill_value in fill_values.items():
                    mask = (df_smart['tipo'] == tipo) & (df_smart[col].isnull())
                    df_smart.loc[mask, col] = fill_value
            else:
                fill_value = df_smart[col].median()
                df_smart[col].fillna(fill_value, inplace=True)
                
        elif col == 'desgaste_da_ferramenta':
            # Desgaste: usar mediana (valor mais conservador)
            fill_value = df_smart[col].median()
            df_smart[col].fillna(fill_value, inplace=True)
            
        else:
            # Para outras colunas, usar estratégia padrão
            if df_smart[col].dtype in ['int64', 'float64']:
                fill_value = df_smart[col].median()
            else:
                fill_value = df_smart[col].mode().iloc[0] if not df_smart[col].mode().empty else 'Unknown'
            
            df_smart[col].fillna(fill_value, inplace=True)
        
        return df_smart
    
    def detect_and_handle_outliers(self, df: pd.DataFrame, method: str = 'iqr', 
                                 action: str = 'clip') -> pd.DataFrame:
        """
        Detecta e trata outliers.
        
        Args:
            df: DataFrame com dados
            method: Método de detecção ('iqr', 'zscore', 'isolation')
            action: Ação a tomar ('clip', 'remove', 'flag')
            
        Returns:
            DataFrame com outliers tratados
        """
        df_clean = df.copy()
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        logger.info(f"Detectando outliers em {len(numeric_cols)} colunas numéricas")
        
        for col in numeric_cols:
            if method == 'iqr':
                outliers_mask, bounds = self._detect_outliers_iqr(df_clean[col])
            elif method == 'zscore':
                outliers_mask, bounds = self._detect_outliers_zscore(df_clean[col])
            else:
                continue
            
            outliers_count = outliers_mask.sum()
            if outliers_count > 0:
                logger.info(f"Coluna {col}: {outliers_count} outliers detectados")
                
                self.outlier_bounds[col] = bounds
                
                if action == 'clip':
                    df_clean[col] = df_clean[col].clip(bounds[0], bounds[1])
                elif action == 'remove':
                    df_clean = df_clean[~outliers_mask]
                elif action == 'flag':
                    df_clean[f'{col}_outlier'] = outliers_mask
        
        return df_clean
    
    def _detect_outliers_iqr(self, series: pd.Series) -> Tuple[pd.Series, Tuple[float, float]]:
        """Detecta outliers usando método IQR."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_mask = (series < lower_bound) | (series > upper_bound)
        
        return outliers_mask, (lower_bound, upper_bound)
    
    def _detect_outliers_zscore(self, series: pd.Series, threshold: float = 3.0) -> Tuple[pd.Series, Tuple[float, float]]:
        """Detecta outliers usando Z-score."""
        z_scores = np.abs(stats.zscore(series.dropna()))
        mean_val = series.mean()
        std_val = series.std()
        
        lower_bound = mean_val - threshold * std_val
        upper_bound = mean_val + threshold * std_val
        
        outliers_mask = pd.Series(False, index=series.index)
        outliers_mask[series.dropna().index] = z_scores > threshold
        
        return outliers_mask, (lower_bound, upper_bound)
    
    def create_interaction_features(self, df: pd.DataFrame, 
                                  feature_pairs: Optional[List[Tuple[str, str]]] = None) -> pd.DataFrame:
        """
        Cria features de interação entre variáveis.
        
        Args:
            df: DataFrame com dados
            feature_pairs: Lista de pares de features para interação
            
        Returns:
            DataFrame com features de interação
        """
        df_interact = df.copy()
        
        if feature_pairs is None:
            # Pares padrão baseados no domínio
            feature_pairs = [
                ('temperatura_processo', 'umidade_relativa'),
                ('torque', 'velocidade_rotacional'),  # já é carga_mecanica
                ('delta_temp', 'desgaste_da_ferramenta'),
                ('temperatura_ar', 'umidade_relativa')
            ]
        
        for feat1, feat2 in feature_pairs:
            if feat1 in df.columns and feat2 in df.columns:
                # Interação multiplicativa
                interaction_name = f'{feat1}_x_{feat2}'
                df_interact[interaction_name] = df_interact[feat1] * df_interact[feat2]
                
                # Interação aditiva (soma ponderada)
                sum_name = f'{feat1}_plus_{feat2}'
                df_interact[sum_name] = df_interact[feat1] + df_interact[feat2]
                
                logger.info(f"Features de interação criadas: {interaction_name}, {sum_name}")
        
        return df_interact
    
    def create_polynomial_features(self, df: pd.DataFrame, degree: int = 2,
                                 features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Cria features polinomiais para capturar não-linearidades.
        
        Args:
            df: DataFrame com dados
            degree: Grau do polinômio
            features: Lista de features para transformar
            
        Returns:
            DataFrame com features polinomiais
        """
        df_poly = df.copy()
        
        if features is None:
            # Features numéricas principais
            features = [
                'temperatura_processo', 'temperatura_ar', 'torque',
                'velocidade_rotacional', 'desgaste_da_ferramenta'
            ]
        
        # Filtrar apenas features existentes
        available_features = [f for f in features if f in df.columns]
        
        for feature in available_features:
            for d in range(2, degree + 1):
                poly_name = f'{feature}_pow_{d}'
                df_poly[poly_name] = df_poly[feature] ** d
                logger.info(f"Feature polinomial criada: {poly_name}")
        
        return df_poly
    
    def get_feature_importance_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calcula estatísticas de importância das features.
        
        Args:
            df: DataFrame com features
            
        Returns:
            Dicionário com estatísticas
        """
        stats_dict = {}
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            stats_dict[col] = {
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'skewness': df[col].skew(),
                'kurtosis': df[col].kurtosis(),
                'missing_pct': (df[col].isnull().sum() / len(df)) * 100
            }
        
        return stats_dict
    
    def apply_transformations(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Aplica transformações necessárias para o modelo.
        
        Args:
            df: DataFrame com dados
            fit: Se True, calcula parâmetros de transformação
            
        Returns:
            DataFrame transformado
        """
        df_transformed = df.copy()
        
        # Log transform para features com distribuição assimétrica
        skewed_features = []
        numeric_cols = df_transformed.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if abs(df_transformed[col].skew()) > 1.0:  # Threshold para assimetria
                skewed_features.append(col)
        
        for feature in skewed_features:
            if (df_transformed[feature] > 0).all():  # Apenas se todos valores são positivos
                log_name = f'{feature}_log'
                df_transformed[log_name] = np.log1p(df_transformed[feature])
                logger.info(f"Transformação log aplicada: {log_name}")
        
        return df_transformed