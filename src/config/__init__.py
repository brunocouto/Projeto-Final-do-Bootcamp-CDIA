"""Módulo de configuração centralizado do sistema.

Este módulo fornece uma interface unificada para gerenciar todas as
configurações do sistema, incluindo modelos de ML, thresholds, custos,
configuração de banco de dados, dashboard e API.
"""

from .settings import (
    SystemConfig,
    ModelConfig,
    ThresholdConfig,
    FeatureConfig,
    DatabaseConfig,
    DashboardConfig,
    APIConfig,
    ConfigManager,
    config_manager
)

from .validators import (
    ConfigValidator,
    ConfigValidationError
)

from .integration import (
    ConfigIntegrationManager,
    integration_manager,
    setup_integration,
    sync_configs,
    get_config_differences,
    get_integration_status
)

# Funções de conveniência
def get_system_config():
    """Retorna configuração do sistema."""
    return config_manager.get_config()

def get_model_config():
    """Retorna configuração de modelos."""
    return config_manager.get_model_config()

def get_threshold_config():
    """Retorna configuração de thresholds."""
    return config_manager.get_threshold_config()

def get_feature_config():
    """Retorna configuração de features."""
    return config_manager.get_feature_config()

def get_database_config():
    """Retorna configuração de database."""
    return config_manager.get_database_config()

def get_dashboard_config():
    """Retorna configuração de dashboard."""
    return config_manager.get_dashboard_config()

def get_api_config():
    """Retorna configuração de API."""
    return config_manager.get_api_config()

def update_threshold_config(**kwargs):
    """Atualiza configuração de thresholds."""
    config_manager.update_threshold_config(**kwargs)

def update_model_config(**kwargs):
    """Atualiza configuração de modelos."""
    config_manager.update_model_config(**kwargs)

__all__ = [
    # Classes de configuração
    'SystemConfig',
    'ModelConfig',
    'ThresholdConfig',
    'FeatureConfig',
    'DatabaseConfig',
    'DashboardConfig',
    'APIConfig',
    
    # Gerenciador de configuração
    'ConfigManager',
    'config_manager',
    
    # Funções de acesso
    'get_system_config',
    'get_model_config',
    'get_threshold_config',
    'get_feature_config',
    'get_database_config',
    'get_dashboard_config',
    'get_api_config',
    
    # Funções de atualização
    'update_threshold_config',
    'update_model_config',
    
    # Validação
    'ConfigValidator',
    'ConfigValidationError',
    
    # Integração
    'ConfigIntegrationManager',
    'integration_manager',
    'setup_integration',
    'sync_configs',
    'get_config_differences',
    'get_integration_status'
]