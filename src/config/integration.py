"""Módulo de integração entre configurações centralizadas e database_manager.

Este módulo fornece uma ponte entre o novo sistema de configuração
centralizado e o database_manager existente, permitindo sincronização
bidirecional de configurações.
"""

import logging
from typing import Dict, Any, Optional
from datetime import datetime

from .settings import config_manager, get_threshold_config, update_threshold_config
from data.database_manager import DatabaseManager

logger = logging.getLogger(__name__)


class ConfigIntegrationManager:
    """Gerenciador de integração entre configurações centralizadas e database."""
    
    def __init__(self, database_manager: Optional[DatabaseManager] = None):
        """Inicializa o gerenciador de integração.
        
        Args:
            database_manager: Instância do DatabaseManager (opcional)
        """
        self.db_manager = database_manager
        self._sync_enabled = True
        self._last_sync = None
        
        logger.info("ConfigIntegrationManager inicializado")
    
    def set_database_manager(self, database_manager: DatabaseManager):
        """Define o database manager a ser usado.
        
        Args:
            database_manager: Instância do DatabaseManager
        """
        self.db_manager = database_manager
        logger.info("Database manager configurado")
    
    def enable_sync(self):
        """Habilita sincronização automática."""
        self._sync_enabled = True
        logger.info("Sincronização automática habilitada")
    
    def disable_sync(self):
        """Desabilita sincronização automática."""
        self._sync_enabled = False
        logger.info("Sincronização automática desabilitada")
    
    def sync_from_database(self) -> bool:
        """Sincroniza configurações do database para o sistema centralizado.
        
        Returns:
            True se sincronização foi bem-sucedida, False caso contrário
        """
        if not self.db_manager:
            logger.warning("Database manager não configurado")
            return False
        
        try:
            # Obter configurações do database
            db_config = self.db_manager.get_current_config()
            
            # Mapear configurações do database para o sistema centralizado
            threshold_updates = {}
            
            if 'threshold_ok' in db_config:
                threshold_updates['threshold_ok'] = float(db_config['threshold_ok'])
            
            if 'threshold_parar' in db_config:
                threshold_updates['threshold_parar'] = float(db_config['threshold_parar'])
            
            if 'custo_fp' in db_config:
                threshold_updates['custo_fp'] = float(db_config['custo_fp'])
            
            if 'custo_fn' in db_config:
                threshold_updates['custo_fn'] = float(db_config['custo_fn'])
            
            # Atualizar configurações centralizadas
            if threshold_updates:
                update_threshold_config(**threshold_updates)
                self._last_sync = datetime.now()
                logger.info(f"Configurações sincronizadas do database: {threshold_updates}")
                return True
            else:
                logger.info("Nenhuma configuração para sincronizar do database")
                return True
                
        except Exception as e:
            logger.error(f"Erro ao sincronizar do database: {e}")
            return False
    
    def sync_to_database(self) -> bool:
        """Sincroniza configurações do sistema centralizado para o database.
        
        Returns:
            True se sincronização foi bem-sucedida, False caso contrário
        """
        if not self.db_manager:
            logger.warning("Database manager não configurado")
            return False
        
        try:
            # Obter configurações centralizadas
            threshold_config = get_threshold_config()
            
            # Mapear para formato do database
            db_updates = {
                'threshold_ok': threshold_config.threshold_ok,
                'threshold_parar': threshold_config.threshold_parar,
                'custo_fp': threshold_config.custo_fp,
                'custo_fn': threshold_config.custo_fn,
                'notas': f'Atualizado via sistema centralizado em {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
            }
            
            # Atualizar database
            self.db_manager.update_config(db_updates)
            self._last_sync = datetime.now()
            logger.info(f"Configurações sincronizadas para database: {db_updates}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao sincronizar para database: {e}")
            return False
    
    def bidirectional_sync(self, prefer_source: str = 'centralized') -> bool:
        """Realiza sincronização bidirecional.
        
        Args:
            prefer_source: Fonte preferencial em caso de conflito ('centralized' ou 'database')
            
        Returns:
            True se sincronização foi bem-sucedida, False caso contrário
        """
        if not self.db_manager:
            logger.warning("Database manager não configurado")
            return False
        
        try:
            if prefer_source == 'centralized':
                # Sincronizar do centralizado para database
                success = self.sync_to_database()
            else:
                # Sincronizar do database para centralizado
                success = self.sync_from_database()
            
            if success:
                logger.info(f"Sincronização bidirecional concluída (fonte preferencial: {prefer_source})")
            
            return success
            
        except Exception as e:
            logger.error(f"Erro na sincronização bidirecional: {e}")
            return False
    
    def detect_config_differences(self) -> Dict[str, Dict[str, Any]]:
        """Detecta diferenças entre configurações centralizadas e database.
        
        Returns:
            Dicionário com diferenças encontradas
        """
        if not self.db_manager:
            return {'error': 'Database manager não configurado'}
        
        try:
            # Obter configurações de ambas as fontes
            threshold_config = get_threshold_config()
            db_config = self.db_manager.get_current_config()
            
            differences = {}
            
            # Comparar thresholds
            config_mappings = {
                'threshold_ok': 'threshold_ok',
                'threshold_parar': 'threshold_parar',
                'custo_fp': 'custo_fp',
                'custo_fn': 'custo_fn'
            }
            
            for central_key, db_key in config_mappings.items():
                central_value = getattr(threshold_config, central_key)
                db_value = db_config.get(db_key)
                
                if db_value is not None and abs(float(central_value) - float(db_value)) > 1e-6:
                    differences[central_key] = {
                        'centralized': central_value,
                        'database': db_value
                    }
            
            return differences
            
        except Exception as e:
            logger.error(f"Erro ao detectar diferenças: {e}")
            return {'error': str(e)}
    
    def auto_sync_if_enabled(self, prefer_source: str = 'centralized') -> bool:
        """Executa sincronização automática se habilitada.
        
        Args:
            prefer_source: Fonte preferencial para sincronização
            
        Returns:
            True se sincronização foi executada e bem-sucedida, False caso contrário
        """
        if not self._sync_enabled:
            return False
        
        return self.bidirectional_sync(prefer_source)
    
    def get_sync_status(self) -> Dict[str, Any]:
        """Retorna status da sincronização.
        
        Returns:
            Dicionário com informações de status
        """
        return {
            'sync_enabled': self._sync_enabled,
            'last_sync': self._last_sync.isoformat() if self._last_sync else None,
            'database_manager_configured': self.db_manager is not None,
            'differences': self.detect_config_differences()
        }
    
    def force_sync_from_environment(self) -> bool:
        """Força sincronização a partir de variáveis de ambiente.
        
        Returns:
            True se sincronização foi bem-sucedida, False caso contrário
        """
        try:
            # Recriar config manager para carregar variáveis de ambiente
            from .settings import ConfigManager
            temp_manager = ConfigManager()
            temp_config = temp_manager.get_threshold_config()
            
            # Atualizar configurações centralizadas
            update_threshold_config(
                threshold_ok=temp_config.threshold_ok,
                threshold_parar=temp_config.threshold_parar,
                custo_fp=temp_config.custo_fp,
                custo_fn=temp_config.custo_fn
            )
            
            # Sincronizar para database se disponível
            if self.db_manager:
                self.sync_to_database()
            
            logger.info("Sincronização forçada a partir de variáveis de ambiente concluída")
            return True
            
        except Exception as e:
            logger.error(f"Erro na sincronização forçada: {e}")
            return False


# Instância global do gerenciador de integração
integration_manager = ConfigIntegrationManager()


def setup_integration(database_manager: DatabaseManager, enable_auto_sync: bool = True):
    """Configura integração entre configurações e database.
    
    Args:
        database_manager: Instância do DatabaseManager
        enable_auto_sync: Se deve habilitar sincronização automática
    """
    integration_manager.set_database_manager(database_manager)
    
    if enable_auto_sync:
        integration_manager.enable_sync()
        # Sincronizar inicialmente do database para centralizado
        integration_manager.sync_from_database()
    
    logger.info("Integração configurada com sucesso")


def sync_configs(direction: str = 'bidirectional', prefer_source: str = 'centralized') -> bool:
    """Função de conveniência para sincronizar configurações.
    
    Args:
        direction: Direção da sincronização ('to_db', 'from_db', 'bidirectional')
        prefer_source: Fonte preferencial para sincronização bidirecional
        
    Returns:
        True se sincronização foi bem-sucedida, False caso contrário
    """
    if direction == 'to_db':
        return integration_manager.sync_to_database()
    elif direction == 'from_db':
        return integration_manager.sync_from_database()
    elif direction == 'bidirectional':
        return integration_manager.bidirectional_sync(prefer_source)
    else:
        logger.error(f"Direção de sincronização inválida: {direction}")
        return False


def get_config_differences() -> Dict[str, Dict[str, Any]]:
    """Função de conveniência para obter diferenças de configuração.
    
    Returns:
        Dicionário com diferenças encontradas
    """
    return integration_manager.detect_config_differences()


def get_integration_status() -> Dict[str, Any]:
    """Função de conveniência para obter status da integração.
    
    Returns:
        Dicionário com informações de status
    """
    return integration_manager.get_sync_status()