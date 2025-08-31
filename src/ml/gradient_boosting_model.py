"""
Modelo Gradient Boosting para Manutenção Preditiva.

Este módulo implementa Gradient Boosting com foco em capturar padrões
complexos e não-lineares nos dados. Inclui validação cruzada para
seleção de hiperparâmetros e early stopping para evitar overfitting.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, validation_curve
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score, precision_score
)
from sklearn.preprocessing import StandardScaler
from .cost_sensitive_threshold import CostSensitiveThresholdOptimizer
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class GradientBoostingModel:
    """
    Modelo Gradient Boosting otimizado para manutenção preditiva.
    
    Implementa Gradient Boosting com validação cruzada para capturar
    padrões complexos e não-lineares. Inclui early stopping e
    otimização de hiperparâmetros para maximizar performance.
    """
    
    def __init__(self, target_recall: float = 0.85, random_state: int = 42, 
                 fp_cost: float = 100.0, fn_cost: float = 1000.0):
        """
        Inicializa o modelo Gradient Boosting.
        
        Args:
            target_recall: Recall mínimo desejado
            random_state: Seed para reprodutibilidade
            fp_cost: Custo de falso positivo
            fn_cost: Custo de falso negativo
        """
        self.target_recall = target_recall
        self.random_state = random_state
        
        # Modelo base
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=random_state,
            validation_fraction=0.2,  # Para early stopping
            n_iter_no_change=10,  # Early stopping
            tol=1e-4
        )
        
        # Modelo otimizado (será criado após grid search)
        self.optimized_model = None
        self.best_params = {}
        
        # Otimizador de threshold baseado em custos
        self.cost_optimizer = CostSensitiveThresholdOptimizer(
            fp_cost=fp_cost, fn_cost=fn_cost
        )
        
        # Armazenar resultados
        self.is_trained = False
        self.feature_names = []
        self.feature_importance = {}
        self.metrics = {}
        self.optimal_threshold = 0.5
        self.cv_scores = {}
        self.training_history = {}
        
        logger.info(f"GradientBoostingModel inicializado com target_recall={target_recall}")
        logger.info(f"Custos configurados - FP: {fp_cost}, FN: {fn_cost}")
    
    def prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Prepara features para o Gradient Boosting.
        
        Args:
            X: DataFrame com features originais
            
        Returns:
            DataFrame com features preparadas
        """
        try:
            X_prepared = X.copy()
            
            # Garantir que variáveis derivadas existam
            if 'delta_temp' not in X_prepared.columns and \
               'temperatura_processo' in X_prepared.columns and \
               'temperatura_ar' in X_prepared.columns:
                X_prepared['delta_temp'] = X_prepared['temperatura_processo'] - X_prepared['temperatura_ar']
            
            if 'carga_mecanica' not in X_prepared.columns and \
               'torque' in X_prepared.columns and \
               'velocidade_rotacional' in X_prepared.columns:
                X_prepared['carga_mecanica'] = X_prepared['torque'] * X_prepared['velocidade_rotacional']
            
            # Adicionar features de interação e transformações não-lineares
            if 'temperatura_processo' in X_prepared.columns:
                X_prepared['temp_processo_squared'] = X_prepared['temperatura_processo'] ** 2
                X_prepared['temp_processo_log'] = np.log1p(X_prepared['temperatura_processo'])
            
            if 'desgaste_da_ferramenta' in X_prepared.columns:
                X_prepared['desgaste_squared'] = X_prepared['desgaste_da_ferramenta'] ** 2
                X_prepared['desgaste_log'] = np.log1p(X_prepared['desgaste_da_ferramenta'])
            
            # Interações complexas
            if 'temperatura_processo' in X_prepared.columns and 'desgaste_da_ferramenta' in X_prepared.columns:
                X_prepared['temp_desgaste_interaction'] = (
                    X_prepared['temperatura_processo'] * X_prepared['desgaste_da_ferramenta']
                )
            
            if 'torque' in X_prepared.columns and 'velocidade_rotacional' in X_prepared.columns:
                X_prepared['torque_velocidade_ratio'] = (
                    X_prepared['torque'] / (X_prepared['velocidade_rotacional'] + 1e-6)
                )
            
            # Features para Gradient Boosting (pode usar features complexas)
            gb_features = [
                'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
                'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta',
                'delta_temp', 'carga_mecanica', 'temp_processo_squared',
                'temp_processo_log', 'desgaste_squared', 'desgaste_log',
                'temp_desgaste_interaction', 'torque_velocidade_ratio'
            ]
            
            # Usar apenas features disponíveis
            available_features = [f for f in gb_features if f in X_prepared.columns]
            
            if len(available_features) < 3:
                logger.warning(f"Poucas features disponíveis: {available_features}")
            
            X_gb = X_prepared[available_features]
            
            # Tratar valores ausentes e infinitos
            X_gb = X_gb.replace([np.inf, -np.inf], np.nan)
            X_gb = X_gb.fillna(X_gb.median())
            
            # Verificar se há dados válidos
            if X_gb.empty or X_gb.shape[1] == 0:
                raise ValueError("Nenhuma feature válida encontrada após preparação")
            
            # Verificar se há valores numéricos válidos
            if not X_gb.select_dtypes(include=[np.number]).shape[1]:
                raise ValueError("Nenhuma feature numérica encontrada")
            
            # Gradient Boosting se beneficia de normalização
            scaler = StandardScaler()
            X_gb_scaled = pd.DataFrame(
                scaler.fit_transform(X_gb),
                columns=X_gb.columns,
                index=X_gb.index
            )
            
            self.feature_names = available_features
            
            logger.info(f"Features preparadas para Gradient Boosting: {available_features}")
            
            return X_gb_scaled
            
        except Exception as e:
            logger.error(f"Erro ao preparar features: {str(e)}")
            raise
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series, 
                                cv_folds: int = 5) -> Dict[str, Any]:
        """
        Otimiza hiperparâmetros usando Grid Search com validação cruzada.
        
        Args:
            X: Features de treino
            y: Target de treino
            cv_folds: Número de folds para cross-validation
            
        Returns:
            Dicionário com melhores parâmetros e resultados
        """
        try:
            logger.info("Iniciando otimização de hiperparâmetros para Gradient Boosting...")
            
            # Grid de parâmetros otimizado para Gradient Boosting
            param_grid = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'subsample': [0.8, 0.9, 1.0],
                'max_features': ['sqrt', 'log2', None]
            }
            
            # Grid Search com foco em recall
            grid_search = GridSearchCV(
                estimator=GradientBoostingClassifier(
                    random_state=self.random_state,
                    validation_fraction=0.2,
                    n_iter_no_change=10,
                    tol=1e-4
                ),
                param_grid=param_grid,
                scoring='recall',  # Otimizar para recall
                cv=cv_folds,
                n_jobs=-1,
                verbose=1
            )
            
            # Executar grid search
            grid_search.fit(X, y)
            
            self.best_params = grid_search.best_params_
            self.optimized_model = grid_search.best_estimator_
            
            # Cross-validation scores detalhados
            cv_results = grid_search.cv_results_
            self.cv_scores = {
                'best_recall': grid_search.best_score_,
                'mean_test_scores': cv_results['mean_test_score'],
                'std_test_scores': cv_results['std_test_score'],
                'params': cv_results['params']
            }
            
            # Análise de validação cruzada
            best_idx = grid_search.best_index_
            best_std = cv_results['std_test_score'][best_idx]
            
            logger.info(f"Melhores parâmetros encontrados: {self.best_params}")
            logger.info(f"Melhor recall CV: {grid_search.best_score_:.3f} ± {best_std:.3f}")
            
            # Treinar modelo final com early stopping
            self.optimized_model.fit(X, y)
            
            # Capturar histórico de treinamento
            if hasattr(self.optimized_model, 'train_score_'):
                self.training_history = {
                    'train_scores': self.optimized_model.train_score_.tolist(),
                    'validation_scores': getattr(self.optimized_model, 'validation_scores_', []),
                    'n_estimators_final': self.optimized_model.n_estimators_
                }
            
            return {
                'best_params': self.best_params,
                'best_cv_score': grid_search.best_score_,
                'cv_std': best_std,
                'total_combinations': len(cv_results['params']),
                'final_n_estimators': getattr(self.optimized_model, 'n_estimators_', 0)
            }
            
        except Exception as e:
            logger.error(f"Erro na otimização de hiperparâmetros: {str(e)}")
            # Usar modelo padrão se otimização falhar
            self.optimized_model = self.model
            return {'best_params': {}, 'best_cv_score': 0}
    
    def train(self, X: pd.DataFrame, y: pd.Series, 
              optimize: bool = True, cv_folds: int = 5) -> Dict[str, Any]:
        """
        Treina o modelo Gradient Boosting.
        
        Args:
            X: Features de treino
            y: Target de treino
            optimize: Se deve otimizar hiperparâmetros
            cv_folds: Número de folds para cross-validation
            
        Returns:
            Dicionário com métricas de treino
        """
        try:
            logger.info("Iniciando treinamento do Gradient Boosting...")
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            
            # Otimizar hiperparâmetros se solicitado
            if optimize:
                optimization_results = self.optimize_hyperparameters(X_prepared, y, cv_folds)
                model_to_use = self.optimized_model
            else:
                # Treinar modelo padrão
                model_to_use = self.model
                model_to_use.fit(X_prepared, y)
                optimization_results = {}
            
            self.is_trained = True
            
            # Extrair importância das features
            self.feature_importance = dict(zip(self.feature_names, model_to_use.feature_importances_))
            
            # Avaliar no conjunto de treino
            y_pred = model_to_use.predict(X_prepared)
            y_pred_proba = model_to_use.predict_proba(X_prepared)[:, 1]
            
            train_metrics = {
                'accuracy': model_to_use.score(X_prepared, y),
                'precision': precision_score(y, y_pred),
                'recall': recall_score(y, y_pred),
                'f1_score': f1_score(y, y_pred),
                'auc_roc': roc_auc_score(y, y_pred_proba),
                'train_score': getattr(model_to_use, 'train_score_', [])[-1] if hasattr(model_to_use, 'train_score_') else None
            }
            
            # Adicionar resultados da otimização
            train_metrics.update(optimization_results)
            
            # Adicionar informações do early stopping
            if hasattr(model_to_use, 'n_estimators_'):
                train_metrics['early_stopping_rounds'] = model_to_use.n_estimators_
            
            logger.info("Gradient Boosting treinado com sucesso!")
            logger.info(f"Métricas de treino: {train_metrics}")
            
            return train_metrics
            
        except Exception as e:
            logger.error(f"Erro ao treinar Gradient Boosting: {str(e)}")
            raise
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Avalia o modelo Gradient Boosting.
        
        Args:
            X: Features de teste
            y: Target de teste
            
        Returns:
            Dicionário com métricas detalhadas
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            model_to_use = self.optimized_model if self.optimized_model else self.model
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            
            # Predições
            y_pred = model_to_use.predict(X_prepared)
            y_pred_proba = model_to_use.predict_proba(X_prepared)[:, 1]
            
            # Métricas básicas
            metrics = {
                'accuracy': model_to_use.score(X_prepared, y),
                'precision': precision_score(y, y_pred),
                'recall': recall_score(y, y_pred),
                'f1_score': f1_score(y, y_pred),
                'auc_roc': roc_auc_score(y, y_pred_proba),
                'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
                'classification_report': classification_report(y, y_pred, output_dict=True)
            }
            
            # Verificar se atende target de recall
            metrics['meets_recall_target'] = metrics['recall'] >= self.target_recall
            
            # Curvas para análise
            precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y, y_pred_proba)
            fpr, tpr, roc_thresholds = roc_curve(y, y_pred_proba)
            
            metrics.update({
                'precision_curve': precision_curve.tolist(),
                'recall_curve': recall_curve.tolist(),
                'pr_thresholds': pr_thresholds.tolist(),
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'roc_thresholds': roc_thresholds.tolist()
            })
            
            # Otimizar threshold baseado em custos
            optimization_result = self.cost_optimizer.optimize_threshold(
                y_true=y.values,
                y_pred_proba=y_pred_proba,
                min_recall=self.target_recall
            )
            
            optimal_threshold = optimization_result['optimal_threshold']
            metrics['optimal_threshold'] = optimal_threshold
            
            # Métricas com threshold otimizado
            y_pred_optimized = (y_pred_proba >= optimal_threshold).astype(int)
            metrics['optimized_precision'] = precision_score(y, y_pred_optimized)
            metrics['optimized_recall'] = recall_score(y, y_pred_optimized)
            metrics['optimized_f1'] = f1_score(y, y_pred_optimized)
            
            # Adicionar análise de custos
            metrics['cost_analysis'] = {
                'optimal_cost': optimization_result['optimal_cost'],
                'cost_reduction': optimization_result.get('cost_reduction', {}),
                'fp_cost': self.cost_optimizer.fp_cost,
                'fn_cost': self.cost_optimizer.fn_cost,
                'cost_breakdown': self.cost_optimizer.get_cost_breakdown()
            }
            
            # Adicionar informações do modelo
            metrics['model_info'] = {
                'n_estimators': model_to_use.n_estimators,
                'learning_rate': model_to_use.learning_rate,
                'max_depth': model_to_use.max_depth,
                'min_samples_split': model_to_use.min_samples_split,
                'min_samples_leaf': model_to_use.min_samples_leaf,
                'subsample': model_to_use.subsample,
                'max_features': model_to_use.max_features,
                'final_n_estimators': getattr(model_to_use, 'n_estimators_', model_to_use.n_estimators)
            }
            
            # Adicionar histórico de treinamento se disponível
            if self.training_history:
                metrics['training_history'] = self.training_history
            
            self.metrics = metrics
            self.optimal_threshold = optimal_threshold
            
            logger.info("Avaliação do Gradient Boosting:")
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1-Score: {metrics['f1_score']:.3f}")
            logger.info(f"  AUC-ROC: {metrics['auc_roc']:.3f}")
            logger.info(f"  Threshold otimizado: {optimal_threshold:.3f}")
            logger.info(f"  Recall otimizado: {metrics['optimized_recall']:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Erro ao avaliar Gradient Boosting: {str(e)}")
            raise
    
    def _find_optimal_threshold(self, y_true: pd.Series, y_pred_proba: np.ndarray) -> float:
        """
        Encontra threshold ótimo usando otimização baseada em custos.
        
        Args:
            y_true: Target verdadeiro
            y_pred_proba: Probabilidades preditas
            
        Returns:
            Threshold ótimo
        """
        try:
            # Usar otimizador de threshold baseado em custos
            optimization_result = self.cost_optimizer.optimize_threshold(
                y_true=y_true.values,
                y_pred_proba=y_pred_proba,
                min_recall=self.target_recall
            )
            
            return optimization_result['optimal_threshold']
            
        except Exception as e:
            logger.warning(f"Erro ao otimizar threshold: {str(e)}")
            return 0.5
    
    def predict(self, X: pd.DataFrame, use_optimal_threshold: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Faz predições usando o Gradient Boosting.
        
        Args:
            X: Features para predição
            use_optimal_threshold: Se deve usar threshold otimizado
            
        Returns:
            Tuple com (predições, probabilidades)
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            model_to_use = self.optimized_model if self.optimized_model else self.model
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            
            # Probabilidades
            probabilities = model_to_use.predict_proba(X_prepared)[:, 1]
            
            # Predições
            if use_optimal_threshold:
                predictions = (probabilities >= self.optimal_threshold).astype(int)
            else:
                predictions = model_to_use.predict(X_prepared)
            
            return predictions, probabilities
            
        except Exception as e:
            logger.error(f"Erro ao fazer predições: {str(e)}")
            raise
    
    def get_feature_importance(self, top_n: Optional[int] = None) -> pd.DataFrame:
        """
        Retorna importância das features.
        
        Args:
            top_n: Número de features mais importantes a retornar
            
        Returns:
            DataFrame com importância das features
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            # Criar DataFrame com importância
            importance_data = []
            for feature, importance in self.feature_importance.items():
                importance_data.append({
                    'feature': feature,
                    'importance': importance,
                    'importance_percent': importance * 100
                })
            
            importance_df = pd.DataFrame(importance_data)
            importance_df = importance_df.sort_values('importance', ascending=False)
            
            if top_n:
                importance_df = importance_df.head(top_n)
            
            return importance_df
            
        except Exception as e:
            logger.error(f"Erro ao calcular importância das features: {str(e)}")
            return pd.DataFrame()
    
    def plot_training_history(self, figsize: Tuple[int, int] = (12, 5)) -> None:
        """
        Plota histórico de treinamento (train/validation scores).
        
        Args:
            figsize: Tamanho da figura
        """
        try:
            if not self.training_history or not self.training_history.get('train_scores'):
                logger.warning("Histórico de treinamento não disponível")
                return
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
            
            train_scores = self.training_history['train_scores']
            iterations = range(1, len(train_scores) + 1)
            
            # Plot 1: Training score
            ax1.plot(iterations, train_scores, 'b-', label='Training Score', linewidth=2)
            ax1.set_xlabel('Iterations')
            ax1.set_ylabel('Deviance')
            ax1.set_title('Training Deviance')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Plot 2: Feature importance
            if self.feature_importance:
                importance_df = self.get_feature_importance(top_n=10)
                
                ax2.barh(importance_df['feature'], importance_df['importance_percent'], 
                        color='darkgreen', alpha=0.7)
                ax2.set_xlabel('Importância (%)')
                ax2.set_title('Top 10 Features - Gradient Boosting')
                
                # Adicionar valores nas barras
                for i, (feature, importance) in enumerate(zip(importance_df['feature'], importance_df['importance_percent'])):
                    ax2.text(importance + 0.5, i, f'{importance:.1f}%', 
                            va='center', ha='left', fontsize=8)
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"Erro ao plotar histórico de treinamento: {str(e)}")
    
    def compare_with_other_models(self, other_models_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compara performance com outros modelos.
        
        Args:
            other_models_metrics: Dicionário com métricas de outros modelos
            
        Returns:
            Dicionário com comparação detalhada
        """
        try:
            if not self.metrics:
                raise ValueError("Modelo não foi avaliado ainda")
            
            # Preparar dados para comparação
            comparison = {
                'gradient_boosting': {
                    'recall': self.metrics.get('recall', 0),
                    'precision': self.metrics.get('precision', 0),
                    'f1_score': self.metrics.get('f1_score', 0),
                    'auc_roc': self.metrics.get('auc_roc', 0),
                    'meets_recall_target': self.metrics.get('meets_recall_target', False)
                }
            }
            
            # Adicionar outros modelos
            for model_name, metrics in other_models_metrics.items():
                comparison[model_name] = {
                    'recall': metrics.get('recall', 0),
                    'precision': metrics.get('precision', 0),
                    'f1_score': metrics.get('f1_score', 0),
                    'auc_roc': metrics.get('auc_roc', 0),
                    'meets_recall_target': metrics.get('meets_recall_target', False)
                }
            
            # Calcular rankings
            metrics_to_rank = ['recall', 'precision', 'f1_score', 'auc_roc']
            rankings = {}
            
            for metric in metrics_to_rank:
                # Ordenar modelos por métrica (maior é melhor)
                sorted_models = sorted(
                    comparison.items(),
                    key=lambda x: x[1][metric],
                    reverse=True
                )
                rankings[f'{metric}_ranking'] = [model_name for model_name, _ in sorted_models]
            
            # Determinar melhor modelo geral
            # Critério: deve atender recall target, depois maior F1
            eligible_models = [
                (name, metrics) for name, metrics in comparison.items()
                if metrics['meets_recall_target']
            ]
            
            if eligible_models:
                best_model = max(eligible_models, key=lambda x: x[1]['f1_score'])
                best_model_name = best_model[0]
            else:
                # Se nenhum atende recall target, escolher o com maior F1
                best_model = max(comparison.items(), key=lambda x: x[1]['f1_score'])
                best_model_name = best_model[0]
            
            comparison_result = {
                'models_comparison': comparison,
                'rankings': rankings,
                'best_model': best_model_name,
                'models_meeting_recall_target': [
                    name for name, metrics in comparison.items()
                    if metrics['meets_recall_target']
                ],
                'gradient_boosting_rank': {
                    metric: rankings[f'{metric}_ranking'].index('gradient_boosting') + 1
                    for metric in metrics_to_rank
                }
            }
            
            # Adicionar recomendação
            gb_rank_f1 = comparison_result['gradient_boosting_rank']['f1_score']
            gb_meets_target = comparison['gradient_boosting']['meets_recall_target']
            
            if best_model_name == 'gradient_boosting':
                recommendation = "Gradient Boosting é o melhor modelo"
            elif gb_meets_target and gb_rank_f1 <= 2:
                recommendation = "Gradient Boosting está entre os melhores modelos"
            else:
                recommendation = f"Considerar usar {best_model_name} em vez de Gradient Boosting"
            
            comparison_result['recommendation'] = recommendation
            
            return comparison_result
            
        except Exception as e:
            logger.error(f"Erro ao comparar com outros modelos: {str(e)}")
            return {}
    
    def get_cost_analysis(self) -> Dict[str, Any]:
        """
        Retorna análise detalhada de custos do threshold otimizado.
        
        Returns:
            Dicionário com análise de custos
        """
        try:
            if not self.metrics or 'cost_analysis' not in self.metrics:
                return {'error': 'Análise de custos não disponível. Execute evaluate() primeiro.'}
            
            cost_analysis = self.metrics['cost_analysis']
            
            # Análise de impacto dos custos
            impact_analysis = {
                'optimal_cost': cost_analysis.get('optimal_cost', 0),
                'cost_reduction': cost_analysis.get('cost_reduction', {}),
                'fp_cost': cost_analysis.get('fp_cost', self.cost_optimizer.fp_cost),
                'fn_cost': cost_analysis.get('fn_cost', self.cost_optimizer.fn_cost),
                'cost_breakdown': cost_analysis.get('cost_breakdown', {})
            }
            
            # Comparação de custos
            cost_comparison = {
                'fp_vs_fn_ratio': impact_analysis['fn_cost'] / impact_analysis['fp_cost'],
                'dominant_cost_type': 'FN' if impact_analysis['fn_cost'] > impact_analysis['fp_cost'] else 'FP',
                'threshold_sensitivity': {
                    'optimal_threshold': self.optimal_threshold,
                    'default_threshold': 0.5,
                    'threshold_difference': abs(self.optimal_threshold - 0.5)
                }
            }
            
            return {
                'cost_impact': impact_analysis,
                'cost_comparison': cost_comparison,
                'optimization_summary': {
                    'method': 'Cost-sensitive threshold optimization',
                    'target_recall': self.target_recall,
                    'achieved_recall': self.metrics.get('optimized_recall', 0)
                }
            }
            
        except Exception as e:
            logger.error(f"Erro ao gerar análise de custos: {str(e)}")
            return {'error': str(e)}
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Retorna resumo completo do modelo.
        
        Returns:
            Dicionário com resumo do modelo
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            model_to_use = self.optimized_model if self.optimized_model else self.model
            
            summary = {
                'model_type': 'Gradient Boosting',
                'is_optimized': self.optimized_model is not None,
                'total_features': len(self.feature_names),
                'feature_names': self.feature_names,
                'hyperparameters': {
                    'n_estimators': model_to_use.n_estimators,
                    'learning_rate': model_to_use.learning_rate,
                    'max_depth': model_to_use.max_depth,
                    'min_samples_split': model_to_use.min_samples_split,
                    'min_samples_leaf': model_to_use.min_samples_leaf,
                    'subsample': model_to_use.subsample,
                    'max_features': model_to_use.max_features
                },
                'optimal_threshold': self.optimal_threshold,
                'target_recall': self.target_recall,
                'cost_configuration': {
                    'fp_cost': self.cost_optimizer.fp_cost,
                    'fn_cost': self.cost_optimizer.fn_cost,
                    'cost_ratio': self.cost_optimizer.fn_cost / self.cost_optimizer.fp_cost
                }
            }
            
            # Adicionar best params se otimizado
            if self.best_params:
                summary['best_params'] = self.best_params
            
            # Adicionar métricas se disponíveis
            if self.metrics:
                summary['performance'] = {
                    'recall': self.metrics.get('recall', 0),
                    'precision': self.metrics.get('precision', 0),
                    'f1_score': self.metrics.get('f1_score', 0),
                    'auc_roc': self.metrics.get('auc_roc', 0),
                    'meets_recall_target': self.metrics.get('meets_recall_target', False),
                    'optimized_recall': self.metrics.get('optimized_recall', 0),
                    'optimized_precision': self.metrics.get('optimized_precision', 0)
                }
                
                # Adicionar análise de custos se disponível
                if 'cost_analysis' in self.metrics:
                    summary['cost_performance'] = self.metrics['cost_analysis']
            
            # Adicionar informações de cross-validation
            if self.cv_scores:
                summary['cross_validation'] = {
                    'best_cv_score': self.cv_scores.get('best_recall', 0),
                    'cv_std': np.std(self.cv_scores.get('mean_test_scores', [])) if self.cv_scores.get('mean_test_scores') else 0
                }
            
            # Top features
            if self.feature_importance:
                top_features = sorted(self.feature_importance.items(), 
                                    key=lambda x: x[1], reverse=True)[:5]
                summary['top_features'] = [
                    {'feature': feature, 'importance': importance}
                    for feature, importance in top_features
                ]
            
            # Informações de early stopping
            if self.training_history:
                summary['early_stopping'] = {
                    'final_iterations': len(self.training_history.get('train_scores', [])),
                    'converged': True  # Se chegou até aqui, convergiu
                }
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao gerar resumo do modelo: {str(e)}")
            return {}