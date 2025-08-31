"""Validadores para configurações do sistema.

Este módulo contém validadores para garantir que as configurações
estejam corretas e dentro dos limites esperados.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import fields

from .settings import (
    SystemConfig, ModelConfig, ThresholdConfig, FeatureConfig,
    DatabaseConfig, DashboardConfig, APIConfig
)

logger = logging.getLogger(__name__)


class ConfigValidationError(Exception):
    """Exceção levantada quando uma configuração é inválida."""
    pass


class ConfigValidator:
    """Validador de configurações do sistema."""
    
    @staticmethod
    def validate_model_config(config: ModelConfig) -> List[str]:
        """Valida configurações de modelo.
        
        Args:
            config: Configuração de modelo a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar target_recall
        if not 0.0 <= config.target_recall <= 1.0:
            errors.append(f"target_recall deve estar entre 0.0 e 1.0, recebido: {config.target_recall}")
        
        # Validar test_size
        if not 0.0 < config.test_size < 1.0:
            errors.append(f"test_size deve estar entre 0.0 e 1.0, recebido: {config.test_size}")
        
        # Validar cv_folds
        if config.cv_folds < 2:
            errors.append(f"cv_folds deve ser >= 2, recebido: {config.cv_folds}")
        
        # Validar parâmetros Gradient Boosting
        if config.gb_n_estimators < 1:
            errors.append(f"gb_n_estimators deve ser >= 1, recebido: {config.gb_n_estimators}")
        
        if not 0.0 < config.gb_learning_rate <= 1.0:
            errors.append(f"gb_learning_rate deve estar entre 0.0 e 1.0, recebido: {config.gb_learning_rate}")
        
        if config.gb_max_depth < 1:
            errors.append(f"gb_max_depth deve ser >= 1, recebido: {config.gb_max_depth}")
        
        if config.gb_min_samples_split < 2:
            errors.append(f"gb_min_samples_split deve ser >= 2, recebido: {config.gb_min_samples_split}")
        
        if config.gb_min_samples_leaf < 1:
            errors.append(f"gb_min_samples_leaf deve ser >= 1, recebido: {config.gb_min_samples_leaf}")
        
        if not 0.0 < config.gb_subsample <= 1.0:
            errors.append(f"gb_subsample deve estar entre 0.0 e 1.0, recebido: {config.gb_subsample}")
        
        # Validar parâmetros Random Forest
        if config.rf_n_estimators < 1:
            errors.append(f"rf_n_estimators deve ser >= 1, recebido: {config.rf_n_estimators}")
        
        if config.rf_max_depth is not None and config.rf_max_depth < 1:
            errors.append(f"rf_max_depth deve ser >= 1 ou None, recebido: {config.rf_max_depth}")
        
        if config.rf_min_samples_split < 2:
            errors.append(f"rf_min_samples_split deve ser >= 2, recebido: {config.rf_min_samples_split}")
        
        if config.rf_min_samples_leaf < 1:
            errors.append(f"rf_min_samples_leaf deve ser >= 1, recebido: {config.rf_min_samples_leaf}")
        
        if config.rf_max_features not in ['auto', 'sqrt', 'log2', None]:
            if not isinstance(config.rf_max_features, (int, float)):
                errors.append(f"rf_max_features deve ser 'auto', 'sqrt', 'log2', None ou número, recebido: {config.rf_max_features}")
        
        # Validar parâmetros Logistic Regression
        if config.lr_max_iter < 1:
            errors.append(f"lr_max_iter deve ser >= 1, recebido: {config.lr_max_iter}")
        
        if config.lr_solver not in ['newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga']:
            errors.append(f"lr_solver deve ser um dos solvers válidos, recebido: {config.lr_solver}")
        
        if config.lr_penalty not in ['l1', 'l2', 'elasticnet', 'none']:
            errors.append(f"lr_penalty deve ser 'l1', 'l2', 'elasticnet' ou 'none', recebido: {config.lr_penalty}")
        
        if config.lr_C <= 0:
            errors.append(f"lr_C deve ser > 0, recebido: {config.lr_C}")
        
        return errors
    
    @staticmethod
    def validate_threshold_config(config: ThresholdConfig) -> List[str]:
        """Valida configurações de threshold.
        
        Args:
            config: Configuração de threshold a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar que todos os thresholds estão entre 0 e 1
        thresholds = [
            ('threshold_ok', config.threshold_ok),
            ('threshold_monitorar', config.threshold_monitorar),
            ('threshold_inspecionar', config.threshold_inspecionar),
            ('threshold_parar', config.threshold_parar)
        ]
        
        for name, value in thresholds:
            if not 0.0 <= value <= 1.0:
                errors.append(f"{name} deve estar entre 0.0 e 1.0, recebido: {value}")
        
        # Validar ordem dos thresholds
        if config.threshold_ok >= config.threshold_monitorar:
            errors.append(f"threshold_ok ({config.threshold_ok}) deve ser < threshold_monitorar ({config.threshold_monitorar})")
        
        if config.threshold_monitorar >= config.threshold_inspecionar:
            errors.append(f"threshold_monitorar ({config.threshold_monitorar}) deve ser < threshold_inspecionar ({config.threshold_inspecionar})")
        
        if config.threshold_inspecionar >= config.threshold_parar:
            errors.append(f"threshold_inspecionar ({config.threshold_inspecionar}) deve ser < threshold_parar ({config.threshold_parar})")
        
        # Validar custos
        if config.custo_fp < 0:
            errors.append(f"custo_fp deve ser >= 0, recebido: {config.custo_fp}")
        
        if config.custo_fn < 0:
            errors.append(f"custo_fn deve ser >= 0, recebido: {config.custo_fn}")
        
        # Validar configurações de otimização
        if config.cost_optimization_method not in ['grid_search', 'random_search', 'bayesian']:
            errors.append(f"cost_optimization_method deve ser 'grid_search', 'random_search' ou 'bayesian', recebido: {config.cost_optimization_method}")
        
        # Validar range de busca de threshold
        if len(config.threshold_search_range) != 2:
            errors.append(f"threshold_search_range deve ter exatamente 2 valores, recebido: {config.threshold_search_range}")
        else:
            min_val, max_val = config.threshold_search_range
            if not 0.0 <= min_val < max_val <= 1.0:
                errors.append(f"threshold_search_range deve estar entre 0.0 e 1.0 com min < max, recebido: {config.threshold_search_range}")
        
        if not 0.001 <= config.threshold_search_step <= 0.1:
            errors.append(f"threshold_search_step deve estar entre 0.001 e 0.1, recebido: {config.threshold_search_step}")
        
        return errors
    
    @staticmethod
    def validate_feature_config(config: FeatureConfig) -> List[str]:
        """Valida configurações de features.
        
        Args:
            config: Configuração de features a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar window_sizes
        if not config.window_sizes:
            errors.append("window_sizes não pode estar vazio")
        else:
            for size in config.window_sizes:
                if not isinstance(size, int) or size < 1:
                    errors.append(f"Todos os window_sizes devem ser inteiros >= 1, encontrado: {size}")
        
        # Validar lag_periods
        if not config.lag_periods:
            errors.append("lag_periods não pode estar vazio")
        else:
            for period in config.lag_periods:
                if not isinstance(period, int) or period < 1:
                    errors.append(f"Todos os lag_periods devem ser inteiros >= 1, encontrado: {period}")
        
        # Validar método de normalização
        if config.normalization_method not in ['standard', 'minmax', 'robust']:
            errors.append(f"normalization_method deve ser 'standard', 'minmax' ou 'robust', recebido: {config.normalization_method}")
        
        # Validar max_features
        if config.max_features is not None and config.max_features < 1:
            errors.append(f"max_features deve ser >= 1 ou None, recebido: {config.max_features}")
        
        # Validar método de seleção de features
        if config.feature_selection_method not in ['mutual_info', 'chi2', 'f_classif']:
            errors.append(f"feature_selection_method deve ser 'mutual_info', 'chi2' ou 'f_classif', recebido: {config.feature_selection_method}")
        
        return errors
    
    @staticmethod
    def validate_database_config(config: DatabaseConfig) -> List[str]:
        """Valida configurações de banco de dados.
        
        Args:
            config: Configuração de banco de dados a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar fixture_size
        if config.fixture_size < 1:
            errors.append(f"fixture_size deve ser >= 1, recebido: {config.fixture_size}")
        
        # Validar decimal_precision
        if config.decimal_precision < 0:
            errors.append(f"decimal_precision deve ser >= 0, recebido: {config.decimal_precision}")
        
        # Validar missing_value_threshold
        if not 0.0 <= config.missing_value_threshold <= 1.0:
            errors.append(f"missing_value_threshold deve estar entre 0.0 e 1.0, recebido: {config.missing_value_threshold}")
        
        # Validar backup_interval_minutes
        if config.backup_interval_minutes < 1:
            errors.append(f"backup_interval_minutes deve ser >= 1, recebido: {config.backup_interval_minutes}")
        
        return errors
    
    @staticmethod
    def validate_dashboard_config(config: DashboardConfig) -> List[str]:
        """Valida configurações de dashboard.
        
        Args:
            config: Configuração de dashboard a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar layout
        if config.layout not in ['centered', 'wide']:
            errors.append(f"layout deve ser 'centered' ou 'wide', recebido: {config.layout}")
        
        # Validar refresh_interval_seconds
        if config.refresh_interval_seconds < 1:
            errors.append(f"refresh_interval_seconds deve ser >= 1, recebido: {config.refresh_interval_seconds}")
        
        # Validar default_chart_height
        if config.default_chart_height < 100:
            errors.append(f"default_chart_height deve ser >= 100, recebido: {config.default_chart_height}")
        
        # Validar color_palette
        if not config.color_palette:
            errors.append("color_palette não pode estar vazio")
        
        # Validar max_rows_display
        if config.max_rows_display < 1:
            errors.append(f"max_rows_display deve ser >= 1, recebido: {config.max_rows_display}")
        
        return errors
    
    @staticmethod
    def validate_api_config(config: APIConfig) -> List[str]:
        """Valida configurações de API.
        
        Args:
            config: Configuração de API a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar porta
        if not 1 <= config.port <= 65535:
            errors.append(f"port deve estar entre 1 e 65535, recebido: {config.port}")
        
        # Validar log_level
        valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if config.log_level not in valid_log_levels:
            errors.append(f"log_level deve ser um dos: {valid_log_levels}, recebido: {config.log_level}")
        
        return errors
    
    @staticmethod
    def validate_system_config(config: SystemConfig) -> List[str]:
        """Valida configuração completa do sistema.
        
        Args:
            config: Configuração do sistema a ser validada
            
        Returns:
            Lista de erros encontrados (vazia se válida)
        """
        errors = []
        
        # Validar environment
        if config.environment not in ['development', 'production', 'testing']:
            errors.append(f"environment deve ser 'development', 'production' ou 'testing', recebido: {config.environment}")
        
        # Validar log_level
        valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if config.log_level not in valid_log_levels:
            errors.append(f"log_level deve ser um dos: {valid_log_levels}, recebido: {config.log_level}")
        
        # Validar max_memory_usage_mb
        if config.max_memory_usage_mb < 128:
            errors.append(f"max_memory_usage_mb deve ser >= 128, recebido: {config.max_memory_usage_mb}")
        
        # Validar n_jobs
        if config.n_jobs != -1 and config.n_jobs < 1:
            errors.append(f"n_jobs deve ser -1 ou >= 1, recebido: {config.n_jobs}")
        
        # Validar sub-configurações
        errors.extend(ConfigValidator.validate_model_config(config.model))
        errors.extend(ConfigValidator.validate_threshold_config(config.threshold))
        errors.extend(ConfigValidator.validate_feature_config(config.feature))
        errors.extend(ConfigValidator.validate_database_config(config.database))
        errors.extend(ConfigValidator.validate_dashboard_config(config.dashboard))
        errors.extend(ConfigValidator.validate_api_config(config.api))
        
        return errors
    
    @classmethod
    def validate_and_raise(cls, config: SystemConfig):
        """Valida configuração e levanta exceção se inválida.
        
        Args:
            config: Configuração a ser validada
            
        Raises:
            ConfigValidationError: Se a configuração for inválida
        """
        errors = cls.validate_system_config(config)
        if errors:
            error_msg = "Configuração inválida:\n" + "\n".join(f"- {error}" for error in errors)
            raise ConfigValidationError(error_msg)
        
        logger.info("Configuração validada com sucesso")
    
    @classmethod
    def validate_and_warn(cls, config: SystemConfig) -> bool:
        """Valida configuração e emite warnings se inválida.
        
        Args:
            config: Configuração a ser validada
            
        Returns:
            True se válida, False caso contrário
        """
        errors = cls.validate_system_config(config)
        if errors:
            logger.warning("Configuração contém erros:")
            for error in errors:
                logger.warning(f"- {error}")
            return False
        
        logger.info("Configuração validada com sucesso")
        return True


def validate_config(config: SystemConfig, raise_on_error: bool = True) -> bool:
    """Função de conveniência para validar configuração.
    
    Args:
        config: Configuração a ser validada
        raise_on_error: Se True, levanta exceção em caso de erro
        
    Returns:
        True se válida, False caso contrário
        
    Raises:
        ConfigValidationError: Se raise_on_error=True e configuração inválida
    """
    if raise_on_error:
        ConfigValidator.validate_and_raise(config)
        return True
    else:
        return ConfigValidator.validate_and_warn(config)