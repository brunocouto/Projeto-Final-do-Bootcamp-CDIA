"""
Modelo Random Forest para Manutenção Preditiva.

Este módulo implementa Random Forest com foco em performance,
mantendo interpretabilidade através da importância das features.
Otimizado para atingir Recall >= 0.85 com melhor F1-Score que o baseline.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score, precision_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class RandomForestModel:
    """
    Modelo Random Forest otimizado para manutenção preditiva.
    
    Implementa Random Forest com class_weight='balanced' para lidar
    com desbalanceamento e foco em maximizar recall mantendo
    boa performance geral. Inclui otimização de hiperparâmetros.
    """
    
    def __init__(self, target_recall: float = 0.85, random_state: int = 42):
        """
        Inicializa o modelo Random Forest.
        
        Args:
            target_recall: Recall mínimo desejado
            random_state: Seed para reprodutibilidade
        """
        self.target_recall = target_recall
        self.random_state = random_state
        
        # Modelo base
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            class_weight='balanced',  # Lidar com desbalanceamento
            n_jobs=-1,  # Usar todos os cores
            oob_score=True  # Out-of-bag score para validação
        )
        
        # Modelo otimizado (será criado após grid search)
        self.optimized_model = None
        self.best_params = {}
        
        # Armazenar resultados
        self.is_trained = False
        self.feature_names = []
        self.feature_importance = {}
        self.metrics = {}
        self.optimal_threshold = 0.5
        self.cv_scores = {}
        
        logger.info(f"RandomForestModel inicializado com target_recall={target_recall}")
    
    def prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Prepara features para o Random Forest.
        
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
            
            # Adicionar features de interação para Random Forest
            if 'temperatura_processo' in X_prepared.columns and 'desgaste_da_ferramenta' in X_prepared.columns:
                X_prepared['temp_desgaste_interaction'] = (
                    X_prepared['temperatura_processo'] * X_prepared['desgaste_da_ferramenta']
                )
            
            if 'torque' in X_prepared.columns and 'desgaste_da_ferramenta' in X_prepared.columns:
                X_prepared['torque_desgaste_interaction'] = (
                    X_prepared['torque'] * X_prepared['desgaste_da_ferramenta']
                )
            
            # Features para Random Forest (pode usar mais features que o baseline)
            rf_features = [
                'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
                'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta',
                'delta_temp', 'carga_mecanica', 'temp_desgaste_interaction',
                'torque_desgaste_interaction'
            ]
            
            # Usar apenas features disponíveis
            available_features = [f for f in rf_features if f in X_prepared.columns]
            
            if len(available_features) < 3:
                logger.warning(f"Poucas features disponíveis: {available_features}")
            
            X_rf = X_prepared[available_features]
            
            # Tratar valores ausentes
            X_rf = X_rf.fillna(X_rf.median())
            
            # Random Forest não precisa de normalização, mas vamos tratar outliers
            X_rf = self._handle_outliers(X_rf)
            
            self.feature_names = available_features
            
            logger.info(f"Features preparadas para Random Forest: {available_features}")
            
            return X_rf
            
        except Exception as e:
            logger.error(f"Erro ao preparar features: {str(e)}")
            raise
    
    def _handle_outliers(self, X: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
        """
        Trata outliers usando método IQR.
        
        Args:
            X: DataFrame com features
            method: Método para tratar outliers
            
        Returns:
            DataFrame com outliers tratados
        """
        try:
            X_clean = X.copy()
            
            for column in X_clean.select_dtypes(include=[np.number]).columns:
                Q1 = X_clean[column].quantile(0.25)
                Q3 = X_clean[column].quantile(0.75)
                IQR = Q3 - Q1
                
                # Definir limites
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Clipar outliers
                X_clean[column] = X_clean[column].clip(lower=lower_bound, upper=upper_bound)
            
            return X_clean
            
        except Exception as e:
            logger.warning(f"Erro ao tratar outliers: {str(e)}")
            return X
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series, 
                                cv_folds: int = 5) -> Dict[str, Any]:
        """
        Otimiza hiperparâmetros usando Grid Search.
        
        Args:
            X: Features de treino
            y: Target de treino
            cv_folds: Número de folds para cross-validation
            
        Returns:
            Dicionário com melhores parâmetros
        """
        try:
            logger.info("Iniciando otimização de hiperparâmetros...")
            
            # Grid de parâmetros para otimização
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }
            
            # Grid Search com foco em recall
            grid_search = GridSearchCV(
                estimator=RandomForestClassifier(
                    random_state=self.random_state,
                    class_weight='balanced',
                    n_jobs=-1,
                    oob_score=True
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
            
            # Cross-validation scores
            self.cv_scores = {
                'best_recall': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            }
            
            logger.info(f"Melhores parâmetros encontrados: {self.best_params}")
            logger.info(f"Melhor recall CV: {grid_search.best_score_:.3f}")
            
            return {
                'best_params': self.best_params,
                'best_cv_score': grid_search.best_score_,
                'total_combinations': len(grid_search.cv_results_['params'])
            }
            
        except Exception as e:
            logger.error(f"Erro na otimização de hiperparâmetros: {str(e)}")
            # Usar modelo padrão se otimização falhar
            self.optimized_model = self.model
            return {'best_params': {}, 'best_cv_score': 0}
    
    def train(self, X: pd.DataFrame, y: pd.Series, 
              optimize: bool = True) -> Dict[str, Any]:
        """
        Treina o modelo Random Forest.
        
        Args:
            X: Features de treino
            y: Target de treino
            optimize: Se deve otimizar hiperparâmetros
            
        Returns:
            Dicionário com métricas de treino
        """
        try:
            logger.info("Iniciando treinamento do Random Forest...")
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            
            # Otimizar hiperparâmetros se solicitado
            if optimize:
                optimization_results = self.optimize_hyperparameters(X_prepared, y)
                model_to_use = self.optimized_model
            else:
                model_to_use = self.model
                optimization_results = {}
            
            # Treinar modelo final
            model_to_use.fit(X_prepared, y)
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
                'oob_score': getattr(model_to_use, 'oob_score_', None)
            }
            
            # Adicionar resultados da otimização
            train_metrics.update(optimization_results)
            
            logger.info("Random Forest treinado com sucesso!")
            logger.info(f"Métricas de treino: {train_metrics}")
            if train_metrics['oob_score']:
                logger.info(f"OOB Score: {train_metrics['oob_score']:.3f}")
            
            return train_metrics
            
        except Exception as e:
            logger.error(f"Erro ao treinar Random Forest: {str(e)}")
            raise
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Avalia o modelo Random Forest.
        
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
            
            # Otimizar threshold para atingir target recall
            optimal_threshold = self._find_optimal_threshold(y, y_pred_proba)
            metrics['optimal_threshold'] = optimal_threshold
            
            # Métricas com threshold otimizado
            y_pred_optimized = (y_pred_proba >= optimal_threshold).astype(int)
            metrics['optimized_precision'] = precision_score(y, y_pred_optimized)
            metrics['optimized_recall'] = recall_score(y, y_pred_optimized)
            metrics['optimized_f1'] = f1_score(y, y_pred_optimized)
            
            # Adicionar informações do modelo
            metrics['model_info'] = {
                'n_estimators': model_to_use.n_estimators,
                'max_depth': model_to_use.max_depth,
                'min_samples_split': model_to_use.min_samples_split,
                'min_samples_leaf': model_to_use.min_samples_leaf,
                'max_features': model_to_use.max_features,
                'oob_score': getattr(model_to_use, 'oob_score_', None)
            }
            
            self.metrics = metrics
            self.optimal_threshold = optimal_threshold
            
            logger.info("Avaliação do Random Forest:")
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1-Score: {metrics['f1_score']:.3f}")
            logger.info(f"  AUC-ROC: {metrics['auc_roc']:.3f}")
            logger.info(f"  Threshold otimizado: {optimal_threshold:.3f}")
            logger.info(f"  Recall otimizado: {metrics['optimized_recall']:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Erro ao avaliar Random Forest: {str(e)}")
            raise
    
    def _find_optimal_threshold(self, y_true: pd.Series, y_pred_proba: np.ndarray) -> float:
        """
        Encontra threshold ótimo para atingir target recall.
        
        Args:
            y_true: Target verdadeiro
            y_pred_proba: Probabilidades preditas
            
        Returns:
            Threshold ótimo
        """
        try:
            # Testar diferentes thresholds
            thresholds = np.arange(0.1, 0.9, 0.01)
            best_threshold = 0.5
            best_f1 = 0
            
            for threshold in thresholds:
                y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                
                recall = recall_score(y_true, y_pred_thresh)
                
                # Só considerar thresholds que atendem o target recall
                if recall >= self.target_recall:
                    f1 = f1_score(y_true, y_pred_thresh)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_threshold = threshold
            
            return best_threshold
            
        except Exception as e:
            logger.warning(f"Erro ao otimizar threshold: {str(e)}")
            return 0.5
    
    def predict(self, X: pd.DataFrame, use_optimal_threshold: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Faz predições usando o Random Forest.
        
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
    
    def plot_feature_importance(self, top_n: int = 10, figsize: Tuple[int, int] = (10, 6)) -> None:
        """
        Plota importância das features.
        
        Args:
            top_n: Número de features mais importantes a plotar
            figsize: Tamanho da figura
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            importance_df = self.get_feature_importance(top_n)
            
            plt.figure(figsize=figsize)
            
            # Criar gráfico de barras
            plt.barh(importance_df['feature'], importance_df['importance_percent'], 
                    color='forestgreen', alpha=0.7)
            plt.xlabel('Importância (%)')
            plt.ylabel('Features')
            plt.title(f'Top {top_n} Features Mais Importantes - Random Forest')
            
            # Adicionar valores nas barras
            for i, (feature, importance) in enumerate(zip(importance_df['feature'], importance_df['importance_percent'])):
                plt.text(importance + 0.5, i, f'{importance:.1f}%', 
                        va='center', ha='left')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"Erro ao plotar importância das features: {str(e)}")
    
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
                'model_type': 'Random Forest',
                'is_optimized': self.optimized_model is not None,
                'total_features': len(self.feature_names),
                'feature_names': self.feature_names,
                'hyperparameters': {
                    'n_estimators': model_to_use.n_estimators,
                    'max_depth': model_to_use.max_depth,
                    'min_samples_split': model_to_use.min_samples_split,
                    'min_samples_leaf': model_to_use.min_samples_leaf,
                    'max_features': model_to_use.max_features,
                    'class_weight': model_to_use.class_weight
                },
                'optimal_threshold': self.optimal_threshold,
                'target_recall': self.target_recall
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
                    'oob_score': self.metrics.get('model_info', {}).get('oob_score')
                }
            
            # Top features
            if self.feature_importance:
                top_features = sorted(self.feature_importance.items(), 
                                    key=lambda x: x[1], reverse=True)[:5]
                summary['top_features'] = [
                    {'feature': feature, 'importance': importance}
                    for feature, importance in top_features
                ]
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao gerar resumo do modelo: {str(e)}")
            return {}
    
    def compare_with_baseline(self, baseline_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compara performance com modelo baseline.
        
        Args:
            baseline_metrics: Métricas do modelo baseline
            
        Returns:
            Dicionário com comparação
        """
        try:
            if not self.metrics:
                raise ValueError("Modelo não foi avaliado ainda")
            
            comparison = {
                'random_forest': {
                    'recall': self.metrics.get('recall', 0),
                    'precision': self.metrics.get('precision', 0),
                    'f1_score': self.metrics.get('f1_score', 0),
                    'auc_roc': self.metrics.get('auc_roc', 0)
                },
                'baseline': {
                    'recall': baseline_metrics.get('recall', 0),
                    'precision': baseline_metrics.get('precision', 0),
                    'f1_score': baseline_metrics.get('f1_score', 0),
                    'auc_roc': baseline_metrics.get('auc_roc', 0)
                }
            }
            
            # Calcular melhorias
            improvements = {}
            for metric in ['recall', 'precision', 'f1_score', 'auc_roc']:
                rf_value = comparison['random_forest'][metric]
                baseline_value = comparison['baseline'][metric]
                
                if baseline_value > 0:
                    improvement = ((rf_value - baseline_value) / baseline_value) * 100
                    improvements[f'{metric}_improvement'] = improvement
                else:
                    improvements[f'{metric}_improvement'] = 0
            
            comparison['improvements'] = improvements
            
            # Determinar qual modelo é melhor
            rf_f1 = comparison['random_forest']['f1_score']
            baseline_f1 = comparison['baseline']['f1_score']
            rf_recall = comparison['random_forest']['recall']
            baseline_recall = comparison['baseline']['recall']
            
            # Critério: ambos devem atender recall target, depois maior F1
            rf_meets_target = rf_recall >= self.target_recall
            baseline_meets_target = baseline_recall >= self.target_recall
            
            if rf_meets_target and baseline_meets_target:
                better_model = 'random_forest' if rf_f1 > baseline_f1 else 'baseline'
            elif rf_meets_target:
                better_model = 'random_forest'
            elif baseline_meets_target:
                better_model = 'baseline'
            else:
                better_model = 'random_forest' if rf_f1 > baseline_f1 else 'baseline'
            
            comparison['better_model'] = better_model
            comparison['recommendation'] = (
                f"Random Forest é melhor" if better_model == 'random_forest' 
                else "Baseline é melhor"
            )
            
            return comparison
            
        except Exception as e:
            logger.error(f"Erro ao comparar com baseline: {str(e)}")
            return {}