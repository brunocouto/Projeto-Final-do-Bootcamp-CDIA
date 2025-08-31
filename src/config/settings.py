"""Módulo de configuração centralizado para o sistema de manutenção preditiva.

Este módulo define todas as configurações do sistema, incluindo:
- Parâmetros de modelos de ML
- Thresholds de decisão
- Custos de falsos positivos e negativos
- Configurações de banco de dados
- Configurações de dashboards
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configurações para modelos de machine learning."""
    
    # Parâmetros gerais
    target_recall: float = 0.85
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    
    # Gradient Boosting
    gb_n_estimators: int = 100
    gb_learning_rate: float = 0.1
    gb_max_depth: int = 6
    gb_min_samples_split: int = 10
    gb_min_samples_leaf: int = 5
    gb_subsample: float = 0.8
    
    # Random Forest
    rf_n_estimators: int = 100
    rf_max_depth: Optional[int] = None
    rf_min_samples_split: int = 5
    rf_min_samples_leaf: int = 2
    rf_max_features: str = 'sqrt'
    
    # Logistic Regression
    lr_max_iter: int = 1000
    lr_solver: str = 'liblinear'
    lr_penalty: str = 'l2'
    lr_C: float = 1.0


@dataclass
class ThresholdConfig:
    """Configurações de thresholds para classificação de risco."""
    
    # Thresholds de decisão
    threshold_ok: float = 0.40
    threshold_monitorar: float = 0.50
    threshold_inspecionar: float = 0.60
    threshold_parar: float = 0.70
    
    # Custos para otimização
    custo_fp: float = 100.0  # Custo de falso positivo
    custo_fn: float = 1000.0  # Custo de falso negativo
    
    # Configurações de otimização
    optimize_for_cost: bool = True
    cost_optimization_method: str = 'grid_search'
    threshold_search_range: tuple = (0.1, 0.9)
    threshold_search_step: float = 0.01


@dataclass
class FeatureConfig:
    """Configurações para engenharia de features."""
    
    # Features temporais
    window_sizes: List[int] = field(default_factory=lambda: [1, 6, 24])  # horas
    lag_periods: List[int] = field(default_factory=lambda: [1, 6, 24])  # períodos
    
    # Features derivadas
    calculate_deltas: bool = True
    calculate_ratios: bool = True
    calculate_rolling_stats: bool = True
    
    # Normalização
    normalize_features: bool = True
    normalization_method: str = 'standard'  # 'standard', 'minmax', 'robust'
    
    # Seleção de features
    feature_selection: bool = True
    max_features: Optional[int] = None
    feature_selection_method: str = 'mutual_info'  # 'mutual_info', 'chi2', 'f_classif'


@dataclass
class DatabaseConfig:
    """Configurações para gerenciamento de dados em memória."""
    
    # Configurações de inicialização
    use_fixtures: bool = True
    fixture_size: int = 1000  # número de registros sintéticos
    
    # Configurações de dados
    datetime_format: str = '%Y-%m-%d %H:%M:%S'
    decimal_precision: int = 4
    
    # Configurações de validação
    validate_data_types: bool = True
    check_missing_values: bool = True
    missing_value_threshold: float = 0.1  # máximo 10% de valores ausentes
    
    # Configurações de backup
    auto_backup: bool = False
    backup_interval_minutes: int = 30


@dataclass
class DashboardConfig:
    """Configurações para dashboards Streamlit."""
    
    # Configurações gerais
    page_title: str = "Sistema de Manutenção Preditiva"
    page_icon: str = "🔧"
    layout: str = "wide"
    
    # Configurações de atualização
    auto_refresh: bool = False
    refresh_interval_seconds: int = 30
    
    # Configurações de visualização
    default_chart_height: int = 400
    color_palette: List[str] = field(default_factory=lambda: [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
    ])
    
    # Configurações de tabelas
    max_rows_display: int = 100
    enable_download: bool = True
    
    # Configurações de filtros
    enable_date_filter: bool = True
    enable_type_filter: bool = True
    enable_risk_filter: bool = True


@dataclass
class APIConfig:
    """Configurações para API Flask."""
    
    # Configurações do servidor
    host: str = '127.0.0.1'
    port: int = 5000
    debug: bool = False
    
    # Configurações de CORS
    enable_cors: bool = True
    cors_origins: List[str] = field(default_factory=lambda: ['*'])
    
    # Configurações de autenticação
    enable_auth: bool = False
    api_key: Optional[str] = None
    
    # Configurações de rate limiting
    enable_rate_limiting: bool = False
    rate_limit: str = '100 per hour'
    
    # Configurações de logging
    log_requests: bool = True
    log_level: str = 'INFO'


@dataclass
class SystemConfig:
    """Configuração principal do sistema."""
    
    # Configurações de ambiente
    environment: str = 'development'  # 'development', 'production', 'testing'
    debug_mode: bool = True
    
    # Configurações de logging
    log_level: str = 'INFO'
    log_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    log_file: Optional[str] = None
    
    # Configurações de performance
    max_memory_usage_mb: int = 2048
    enable_multiprocessing: bool = False
    n_jobs: int = -1  # para scikit-learn
    
    # Configurações de segurança
    enable_data_validation: bool = True
    enable_input_sanitization: bool = True
    
    # Sub-configurações
    model: ModelConfig = field(default_factory=ModelConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    api: APIConfig = field(default_factory=APIConfig)


class ConfigManager:
    """Gerenciador centralizado de configurações."""
    
    def __init__(self, config_file: Optional[str] = None):
        """Inicializa o gerenciador de configurações.
        
        Args:
            config_file: Caminho para arquivo de configuração personalizado
        """
        self._config = SystemConfig()
        self._config_file = config_file
        self._load_environment_variables()
        
        if config_file and os.path.exists(config_file):
            self._load_from_file(config_file)
    
    def _load_environment_variables(self):
        """Carrega configurações de variáveis de ambiente."""
        # Configurações de ambiente
        self._config.environment = os.getenv('ENVIRONMENT', self._config.environment)
        self._config.debug_mode = os.getenv('DEBUG', str(self._config.debug_mode)).lower() == 'true'
        
        # Configurações de API
        self._config.api.host = os.getenv('API_HOST', self._config.api.host)
        self._config.api.port = int(os.getenv('API_PORT', str(self._config.api.port)))
        self._config.api.debug = os.getenv('API_DEBUG', str(self._config.api.debug)).lower() == 'true'
        
        # Configurações de custos
        self._config.threshold.custo_fp = float(os.getenv('CUSTO_FP', str(self._config.threshold.custo_fp)))
        self._config.threshold.custo_fn = float(os.getenv('CUSTO_FN', str(self._config.threshold.custo_fn)))
        
        # Configurações de modelo
        self._config.model.target_recall = float(os.getenv('TARGET_RECALL', str(self._config.model.target_recall)))
        
        logger.info("Configurações carregadas de variáveis de ambiente")
    
    def _load_from_file(self, config_file: str):
        """Carrega configurações de arquivo.
        
        Args:
            config_file: Caminho para arquivo de configuração
        """
        # TODO: Implementar carregamento de arquivo JSON/YAML
        logger.info(f"Carregamento de arquivo de configuração: {config_file}")
    
    def get_config(self) -> SystemConfig:
        """Retorna a configuração atual do sistema.
        
        Returns:
            Configuração completa do sistema
        """
        return self._config
    
    def get_model_config(self) -> ModelConfig:
        """Retorna configurações de modelo."""
        return self._config.model
    
    def get_threshold_config(self) -> ThresholdConfig:
        """Retorna configurações de threshold."""
        return self._config.threshold
    
    def get_feature_config(self) -> FeatureConfig:
        """Retorna configurações de features."""
        return self._config.feature
    
    def get_database_config(self) -> DatabaseConfig:
        """Retorna configurações de banco de dados."""
        return self._config.database
    
    def get_dashboard_config(self) -> DashboardConfig:
        """Retorna configurações de dashboard."""
        return self._config.dashboard
    
    def get_api_config(self) -> APIConfig:
        """Retorna configurações de API."""
        return self._config.api
    
    def update_config(self, **kwargs):
        """Atualiza configurações dinamicamente.
        
        Args:
            **kwargs: Configurações a serem atualizadas
        """
        for key, value in kwargs.items():
            if hasattr(self._config, key):
                setattr(self._config, key, value)
                logger.info(f"Configuração atualizada: {key} = {value}")
            else:
                logger.warning(f"Configuração desconhecida ignorada: {key}")
    
    def update_threshold_config(self, **kwargs):
        """Atualiza configurações de threshold.
        
        Args:
            **kwargs: Configurações de threshold a serem atualizadas
        """
        for key, value in kwargs.items():
            if hasattr(self._config.threshold, key):
                setattr(self._config.threshold, key, value)
                logger.info(f"Threshold configuração atualizada: {key} = {value}")
            else:
                logger.warning(f"Threshold configuração desconhecida ignorada: {key}")
    
    def update_model_config(self, **kwargs):
        """Atualiza configurações de modelo.
        
        Args:
            **kwargs: Configurações de modelo a serem atualizadas
        """
        for key, value in kwargs.items():
            if hasattr(self._config.model, key):
                setattr(self._config.model, key, value)
                logger.info(f"Modelo configuração atualizada: {key} = {value}")
            else:
                logger.warning(f"Modelo configuração desconhecida ignorada: {key}")
    
    def reset_to_defaults(self):
        """Reseta todas as configurações para os valores padrão."""
        self._config = SystemConfig()
        self._load_environment_variables()
        logger.info("Configurações resetadas para valores padrão")
    
    def export_config(self) -> Dict[str, Any]:
        """Exporta configurações como dicionário.
        
        Returns:
            Dicionário com todas as configurações
        """
        return {
            'environment': self._config.environment,
            'debug_mode': self._config.debug_mode,
            'log_level': self._config.log_level,
            'model': {
                'target_recall': self._config.model.target_recall,
                'random_state': self._config.model.random_state,
                'test_size': self._config.model.test_size,
                'cv_folds': self._config.model.cv_folds,
                'gb_n_estimators': self._config.model.gb_n_estimators,
                'gb_learning_rate': self._config.model.gb_learning_rate,
                'gb_max_depth': self._config.model.gb_max_depth,
                'rf_n_estimators': self._config.model.rf_n_estimators,
                'rf_max_depth': self._config.model.rf_max_depth,
                'lr_max_iter': self._config.model.lr_max_iter
            },
            'threshold': {
                'threshold_ok': self._config.threshold.threshold_ok,
                'threshold_monitorar': self._config.threshold.threshold_monitorar,
                'threshold_inspecionar': self._config.threshold.threshold_inspecionar,
                'threshold_parar': self._config.threshold.threshold_parar,
                'custo_fp': self._config.threshold.custo_fp,
                'custo_fn': self._config.threshold.custo_fn,
                'optimize_for_cost': self._config.threshold.optimize_for_cost
            },
            'feature': {
                'window_sizes': self._config.feature.window_sizes,
                'lag_periods': self._config.feature.lag_periods,
                'calculate_deltas': self._config.feature.calculate_deltas,
                'normalize_features': self._config.feature.normalize_features,
                'normalization_method': self._config.feature.normalization_method
            },
            'database': {
                'use_fixtures': self._config.database.use_fixtures,
                'fixture_size': self._config.database.fixture_size,
                'datetime_format': self._config.database.datetime_format,
                'validate_data_types': self._config.database.validate_data_types
            },
            'dashboard': {
                'page_title': self._config.dashboard.page_title,
                'layout': self._config.dashboard.layout,
                'auto_refresh': self._config.dashboard.auto_refresh,
                'default_chart_height': self._config.dashboard.default_chart_height,
                'max_rows_display': self._config.dashboard.max_rows_display
            },
            'api': {
                'host': self._config.api.host,
                'port': self._config.api.port,
                'debug': self._config.api.debug,
                'enable_cors': self._config.api.enable_cors,
                'log_requests': self._config.api.log_requests
            }
        }
    
    def get_summary(self) -> str:
        """Retorna um resumo das configurações principais.
        
        Returns:
            String com resumo das configurações
        """
        return f"""Sistema de Manutenção Preditiva - Configurações
=================================================
Ambiente: {self._config.environment}
Debug: {self._config.debug_mode}
Target Recall: {self._config.model.target_recall}
Custo FP: {self._config.threshold.custo_fp}
Custo FN: {self._config.threshold.custo_fn}
Threshold OK: {self._config.threshold.threshold_ok}
Threshold Parar: {self._config.threshold.threshold_parar}
API Host: {self._config.api.host}:{self._config.api.port}
"""


# Instância global do gerenciador de configurações
config_manager = ConfigManager()

# Funções de conveniência para acesso rápido
def get_config() -> SystemConfig:
    """Retorna a configuração completa do sistema."""
    return config_manager.get_config()

def get_model_config() -> ModelConfig:
    """Retorna configurações de modelo."""
    return config_manager.get_model_config()

def get_threshold_config() -> ThresholdConfig:
    """Retorna configurações de threshold."""
    return config_manager.get_threshold_config()

def get_feature_config() -> FeatureConfig:
    """Retorna configurações de features."""
    return config_manager.get_feature_config()

def get_database_config() -> DatabaseConfig:
    """Retorna configurações de banco de dados."""
    return config_manager.get_database_config()

def get_dashboard_config() -> DashboardConfig:
    """Retorna configurações de dashboard."""
    return config_manager.get_dashboard_config()

def get_api_config() -> APIConfig:
    """Retorna configurações de API."""
    return config_manager.get_api_config()

def update_config(**kwargs):
    """Atualiza configurações do sistema."""
    config_manager.update_config(**kwargs)

def update_threshold_config(**kwargs):
    """Atualiza configurações de threshold."""
    config_manager.update_threshold_config(**kwargs)

def update_model_config(**kwargs):
    """Atualiza configurações de modelo."""
    config_manager.update_model_config(**kwargs)