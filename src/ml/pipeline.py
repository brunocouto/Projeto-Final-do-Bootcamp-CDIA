"""
Pipeline de Machine Learning para Manutenção Preditiva.

Este módulo implementa a classe MLPipeline que gerencia todo o processo
de machine learning, desde preparação dos dados até avaliação dos modelos.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import logging
from datetime import datetime
import joblib
import os

# Scikit-learn imports
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score, precision_score
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class MLPipeline:
    """
    Pipeline completo de Machine Learning para manutenção preditiva.
    
    Gerencia múltiplos modelos, preparação de features, treinamento,
    avaliação e seleção do melhor modelo baseado em métricas de negócio.
    """
    
    def __init__(self, db_manager, target_recall: float = 0.85):
        """
        Inicializa o pipeline de ML.
        
        Args:
            db_manager: Instância do DatabaseManager
            target_recall: Recall mínimo desejado (padrão 0.85)
        """
        self.db = db_manager
        self.target_recall = target_recall
        
        # Modelos disponíveis
        self.models = {
            'logistic_regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                class_weight='balanced'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=42,
                learning_rate=0.1
            )
        }
        
        # Armazenar resultados
        self.trained_models = {}
        self.model_metrics = {}
        self.best_model = None
        self.best_model_name = None
        self.preprocessor = None
        self.feature_names = []
        
        # Dados de treino/teste
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        logger.info(f"MLPipeline inicializado com target_recall={target_recall}")
    
    def prepare_features(self, include_derived: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara features e target para treinamento.
        
        Args:
            include_derived: Se deve incluir variáveis derivadas
            
        Returns:
            Tuple com (features, target)
        """
        try:
            # Obter dados das tabelas
            medidas = self.db.medidas
            itens = self.db.itens
            treino = self.db.treino
            
            if medidas.empty or itens.empty or treino.empty:
                raise ValueError("Dados insuficientes para preparar features")
            
            # Merge dos dados
            data = medidas.merge(itens[['id', 'tipo']], on='id', how='inner')
            data = data.merge(treino[['id', 'falha']], on='id', how='inner')
            
            logger.info(f"Dataset merged: {len(data)} registros")
            
            # Features base
            feature_cols = [
                'temperatura_ar', 'temperatura_processo', 'umidade_relativa',
                'velocidade_rotacional', 'torque', 'desgaste_da_ferramenta'
            ]
            
            # Adicionar variáveis derivadas se solicitado
            if include_derived:
                if 'delta_temp' not in data.columns:
                    data['delta_temp'] = data['temperatura_processo'] - data['temperatura_ar']
                if 'carga_mecanica' not in data.columns:
                    data['carga_mecanica'] = data['torque'] * data['velocidade_rotacional']
                
                feature_cols.extend(['delta_temp', 'carga_mecanica'])
            
            # Adicionar variável categórica 'tipo'
            feature_cols.append('tipo')
            
            # Verificar se todas as colunas existem
            available_cols = [col for col in feature_cols if col in data.columns]
            missing_cols = [col for col in feature_cols if col not in data.columns]
            
            if missing_cols:
                logger.warning(f"Colunas ausentes: {missing_cols}")
            
            # Preparar features e target
            X = data[available_cols].copy()
            y = data['falha'].copy()
            
            # Tratar valores ausentes
            X = X.fillna(X.median(numeric_only=True))
            X = X.fillna(X.mode().iloc[0])  # Para categóricas
            
            self.feature_names = available_cols
            
            logger.info(f"Features preparadas: {X.shape}, Target: {y.shape}")
            logger.info(f"Distribuição do target: {y.value_counts().to_dict()}")
            
            return X, y
            
        except Exception as e:
            logger.error(f"Erro ao preparar features: {str(e)}")
            raise
    
    def create_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """
        Cria preprocessador para features numéricas e categóricas.
        
        Args:
            X: DataFrame com features
            
        Returns:
            ColumnTransformer configurado
        """
        try:
            # Identificar colunas numéricas e categóricas
            numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_features = X.select_dtypes(include=['object']).columns.tolist()
            
            logger.info(f"Features numéricas: {numeric_features}")
            logger.info(f"Features categóricas: {categorical_features}")
            
            # Criar transformadores
            transformers = []
            
            if numeric_features:
                transformers.append(('num', StandardScaler(), numeric_features))
            
            if categorical_features:
                transformers.append(('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features))
            
            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder='passthrough'
            )
            
            return preprocessor
            
        except Exception as e:
            logger.error(f"Erro ao criar preprocessador: {str(e)}")
            raise
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, 
                   test_size: float = 0.2, val_size: float = 0.2) -> None:
        """
        Divide dados em treino, validação e teste de forma estratificada.
        
        Args:
            X: Features
            y: Target
            test_size: Proporção para teste
            val_size: Proporção para validação (do conjunto de treino)
        """
        try:
            # Primeira divisão: treino+val vs teste
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            
            # Segunda divisão: treino vs validação
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
            )
            
            logger.info(f"Divisão dos dados:")
            logger.info(f"  Treino: {self.X_train.shape[0]} registros")
            logger.info(f"  Validação: {self.X_val.shape[0]} registros")
            logger.info(f"  Teste: {self.X_test.shape[0]} registros")
            
            # Verificar distribuição do target
            for name, y_split in [('Treino', self.y_train), ('Val', self.y_val), ('Teste', self.y_test)]:
                dist = y_split.value_counts(normalize=True)
                logger.info(f"  {name} - Falha: {dist.get(1, 0):.3f}, Normal: {dist.get(0, 0):.3f}")
            
        except Exception as e:
            logger.error(f"Erro ao dividir dados: {str(e)}")
            raise
    
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """
        Treina um modelo específico.
        
        Args:
            model_name: Nome do modelo a treinar
            X_train: Features de treino
            y_train: Target de treino
            
        Returns:
            Pipeline treinado
        """
        try:
            if model_name not in self.models:
                raise ValueError(f"Modelo {model_name} não disponível")
            
            # Criar pipeline com preprocessamento
            pipeline = Pipeline([
                ('preprocessor', self.preprocessor),
                ('classifier', self.models[model_name])
            ])
            
            logger.info(f"Treinando modelo: {model_name}")
            start_time = datetime.now()
            
            # Treinar modelo
            pipeline.fit(X_train, y_train)
            
            training_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"Modelo {model_name} treinado em {training_time:.2f}s")
            
            return pipeline
            
        except Exception as e:
            logger.error(f"Erro ao treinar modelo {model_name}: {str(e)}")
            raise
    
    def evaluate_model(self, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str) -> Dict[str, Any]:
        """
        Avalia um modelo treinado.
        
        Args:
            model: Pipeline treinado
            X_test: Features de teste
            y_test: Target de teste
            model_name: Nome do modelo
            
        Returns:
            Dicionário com métricas de avaliação
        """
        try:
            # Predições
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Métricas básicas
            metrics = {
                'model_name': model_name,
                'accuracy': model.score(X_test, y_test),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'auc_roc': roc_auc_score(y_test, y_pred_proba),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            
            # Curvas PR e ROC
            precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
            fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
            
            metrics.update({
                'precision_curve': precision_curve.tolist(),
                'recall_curve': recall_curve.tolist(),
                'pr_thresholds': pr_thresholds.tolist(),
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist(),
                'roc_thresholds': roc_thresholds.tolist()
            })
            
            # Verificar se atende target de recall
            metrics['meets_recall_target'] = metrics['recall'] >= self.target_recall
            
            logger.info(f"Avaliação {model_name}:")
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1-Score: {metrics['f1_score']:.3f}")
            logger.info(f"  AUC-ROC: {metrics['auc_roc']:.3f}")
            logger.info(f"  Atende target recall: {metrics['meets_recall_target']}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Erro ao avaliar modelo {model_name}: {str(e)}")
            raise
    
    def train_gradient_boosting_with_cv(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Treina Gradient Boosting com validação cruzada para seleção de hiperparâmetros.
        
        Args:
            X: Features de treino
            y: Target de treino
            
        Returns:
            Dicionário com métricas e resultados da validação cruzada
        """
        try:
            from .gradient_boosting_model import GradientBoostingModel
            
            logger.info("=== Treinando Gradient Boosting com Cross-Validation ===")
            
            # Criar instância do modelo Gradient Boosting
            gb_model = GradientBoostingModel(target_recall=self.target_recall)
            
            # Treinar com otimização de hiperparâmetros
            train_results = gb_model.train(X, y, optimize=True, cv_folds=5)
            
            # Avaliar no conjunto de validação
            eval_results = gb_model.evaluate(self.X_val, self.y_val)
            
            # Combinar resultados
            gb_metrics = {
                'model_name': 'gradient_boosting',
                'train_results': train_results,
                'eval_results': eval_results,
                'accuracy': eval_results.get('accuracy', 0),
                'precision': eval_results.get('precision', 0),
                'recall': eval_results.get('recall', 0),
                'f1_score': eval_results.get('f1_score', 0),
                'auc_roc': eval_results.get('auc_roc', 0),
                'meets_recall_target': eval_results.get('meets_recall_target', False),
                'confusion_matrix': eval_results.get('confusion_matrix', []),
                'classification_report': eval_results.get('classification_report', {}),
                'optimal_threshold': eval_results.get('optimal_threshold', 0.5),
                'cv_score': train_results.get('best_cv_score', 0),
                'cv_std': train_results.get('cv_std', 0),
                'best_params': train_results.get('best_params', {}),
                'precision_curve': eval_results.get('precision_curve', []),
                'recall_curve': eval_results.get('recall_curve', []),
                'pr_thresholds': eval_results.get('pr_thresholds', []),
                'fpr': eval_results.get('fpr', []),
                'tpr': eval_results.get('tpr', []),
                'roc_thresholds': eval_results.get('roc_thresholds', [])
            }
            
            # Armazenar modelo treinado
            self.trained_models['gradient_boosting'] = gb_model
            
            logger.info("Gradient Boosting treinado com sucesso!")
            logger.info(f"CV Score: {gb_metrics['cv_score']:.3f} ± {gb_metrics['cv_std']:.3f}")
            logger.info(f"Validation Recall: {gb_metrics['recall']:.3f}")
            logger.info(f"Validation F1: {gb_metrics['f1_score']:.3f}")
            
            return gb_metrics
            
        except Exception as e:
            logger.error(f"Erro ao treinar Gradient Boosting: {str(e)}")
            raise

    def train_all_models(self) -> Dict[str, Any]:
        """
        Treina todos os modelos disponíveis e compara performance.
        
        Returns:
            Dicionário com resultados de todos os modelos
        """
        try:
            # Preparar dados
            X, y = self.prepare_features()
            
            # Criar preprocessador
            self.preprocessor = self.create_preprocessor(X)
            
            # Dividir dados
            self.split_data(X, y)
            
            # Treinar modelos básicos (Logistic Regression e Random Forest)
            results = {}
            
            for model_name in ['logistic_regression', 'random_forest']:
                if model_name in self.models:
                    logger.info(f"\n=== Treinando {model_name} ===")
                    
                    # Treinar modelo
                    trained_model = self.train_model(model_name, self.X_train, self.y_train)
                    self.trained_models[model_name] = trained_model
                    
                    # Avaliar modelo
                    metrics = self.evaluate_model(trained_model, self.X_val, self.y_val, model_name)
                    self.model_metrics[model_name] = metrics
                    results[model_name] = metrics
            
            # Treinar Gradient Boosting com validação cruzada
            logger.info(f"\n=== Treinando Gradient Boosting com Cross-Validation ===")
            gb_metrics = self.train_gradient_boosting_with_cv(self.X_train, self.y_train)
            self.model_metrics['gradient_boosting'] = gb_metrics
            results['gradient_boosting'] = gb_metrics
            
            # Selecionar melhor modelo
            self._select_best_model()
            
            # Comparar todos os modelos
            comparison_results = self._compare_all_models()
            results['model_comparison'] = comparison_results
            
            logger.info(f"\n=== Melhor modelo selecionado: {self.best_model_name} ===")
            logger.info(f"=== Resumo da comparação ===")
            self._log_model_comparison(comparison_results)
            
            return results
            
        except Exception as e:
            logger.error(f"Erro ao treinar modelos: {str(e)}")
            raise
    
    def _compare_all_models(self) -> Dict[str, Any]:
        """
        Compara todos os modelos treinados.
        
        Returns:
            Dicionário com comparação detalhada
        """
        try:
            comparison = {}
            
            # Preparar dados para comparação
            for model_name, metrics in self.model_metrics.items():
                comparison[model_name] = {
                    'recall': metrics.get('recall', 0),
                    'precision': metrics.get('precision', 0),
                    'f1_score': metrics.get('f1_score', 0),
                    'auc_roc': metrics.get('auc_roc', 0),
                    'meets_recall_target': metrics.get('meets_recall_target', False),
                    'cv_score': metrics.get('cv_score', 0) if 'cv_score' in metrics else None
                }
            
            # Calcular rankings
            metrics_to_rank = ['recall', 'precision', 'f1_score', 'auc_roc']
            rankings = {}
            
            for metric in metrics_to_rank:
                sorted_models = sorted(
                    comparison.items(),
                    key=lambda x: x[1][metric],
                    reverse=True
                )
                rankings[f'{metric}_ranking'] = [model_name for model_name, _ in sorted_models]
            
            # Identificar modelos que atendem recall target
            models_meeting_target = [
                name for name, metrics in comparison.items()
                if metrics['meets_recall_target']
            ]
            
            # Calcular melhorias do Gradient Boosting vs outros modelos
            improvements = {}
            if 'gradient_boosting' in comparison:
                gb_metrics = comparison['gradient_boosting']
                
                for other_model, other_metrics in comparison.items():
                    if other_model != 'gradient_boosting':
                        model_improvements = {}
                        for metric in metrics_to_rank:
                            gb_value = gb_metrics[metric]
                            other_value = other_metrics[metric]
                            
                            if other_value > 0:
                                improvement = ((gb_value - other_value) / other_value) * 100
                                model_improvements[f'{metric}_improvement'] = improvement
                            else:
                                model_improvements[f'{metric}_improvement'] = 0
                        
                        improvements[f'gb_vs_{other_model}'] = model_improvements
            
            return {
                'models_comparison': comparison,
                'rankings': rankings,
                'models_meeting_recall_target': models_meeting_target,
                'improvements': improvements,
                'total_models': len(comparison),
                'best_model_by_f1': rankings['f1_score_ranking'][0] if rankings.get('f1_score_ranking') else None,
                'best_model_by_recall': rankings['recall_ranking'][0] if rankings.get('recall_ranking') else None
            }
            
        except Exception as e:
            logger.error(f"Erro ao comparar modelos: {str(e)}")
            return {}
    
    def _log_model_comparison(self, comparison_results: Dict[str, Any]) -> None:
        """
        Registra resumo da comparação de modelos no log.
        
        Args:
            comparison_results: Resultados da comparação
        """
        try:
            models_comparison = comparison_results.get('models_comparison', {})
            rankings = comparison_results.get('rankings', {})
            
            logger.info("Ranking por F1-Score:")
            for i, model_name in enumerate(rankings.get('f1_score_ranking', []), 1):
                metrics = models_comparison.get(model_name, {})
                meets_target = "✓" if metrics.get('meets_recall_target', False) else "✗"
                logger.info(f"  {i}. {model_name}: F1={metrics.get('f1_score', 0):.3f}, "
                           f"Recall={metrics.get('recall', 0):.3f} {meets_target}")
            
            logger.info("Ranking por Recall:")
            for i, model_name in enumerate(rankings.get('recall_ranking', []), 1):
                metrics = models_comparison.get(model_name, {})
                meets_target = "✓" if metrics.get('meets_recall_target', False) else "✗"
                logger.info(f"  {i}. {model_name}: Recall={metrics.get('recall', 0):.3f}, "
                           f"F1={metrics.get('f1_score', 0):.3f} {meets_target}")
            
            models_meeting_target = comparison_results.get('models_meeting_recall_target', [])
            logger.info(f"Modelos que atendem recall target (≥{self.target_recall}): {models_meeting_target}")
            
        except Exception as e:
            logger.warning(f"Erro ao registrar comparação: {str(e)}")

    def _select_best_model(self) -> None:
        """
        Seleciona o melhor modelo baseado em critérios de negócio.
        Prioriza recall >= target, depois F1-score.
        """
        try:
            best_score = -1
            best_name = None
            
            for model_name, metrics in self.model_metrics.items():
                # Critério: recall >= target_recall, depois maior F1
                if metrics.get('meets_recall_target', False):
                    score = metrics.get('f1_score', 0)
                    # Bonus para modelos com validação cruzada
                    if metrics.get('cv_score', 0) > 0:
                        score += 0.01  # Pequeno bonus para modelos com CV
                else:
                    # Penalizar modelos que não atendem recall target
                    score = metrics.get('f1_score', 0) * 0.5
                
                if score > best_score:
                    best_score = score
                    best_name = model_name
            
            if best_name:
                self.best_model_name = best_name
                
                # Para Gradient Boosting, usar a instância específica
                if best_name == 'gradient_boosting':
                    self.best_model = self.trained_models[best_name]
                else:
                    self.best_model = self.trained_models[best_name]
                
                logger.info(f"Melhor modelo: {best_name} (Score: {best_score:.3f})")
                
                # Log adicional para o melhor modelo
                best_metrics = self.model_metrics[best_name]
                logger.info(f"  Recall: {best_metrics.get('recall', 0):.3f}")
                logger.info(f"  Precision: {best_metrics.get('precision', 0):.3f}")
                logger.info(f"  F1-Score: {best_metrics.get('f1_score', 0):.3f}")
                logger.info(f"  AUC-ROC: {best_metrics.get('auc_roc', 0):.3f}")
                if best_metrics.get('cv_score'):
                    logger.info(f"  CV Score: {best_metrics.get('cv_score', 0):.3f}")
            else:
                logger.warning("Nenhum modelo foi selecionado")
                
        except Exception as e:
            logger.error(f"Erro ao selecionar melhor modelo: {str(e)}")
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Faz predições usando o melhor modelo.
        
        Args:
            X: Features para predição
            
        Returns:
            Tuple com (predições, probabilidades)
        """
        try:
            if self.best_model is None:
                raise ValueError("Nenhum modelo treinado disponível")
            
            # Para Gradient Boosting, usar método específico
            if self.best_model_name == 'gradient_boosting':
                predictions, probabilities = self.best_model.predict(X, use_optimal_threshold=True)
            else:
                # Para outros modelos (Pipeline do scikit-learn)
                predictions = self.best_model.predict(X)
                probabilities = self.best_model.predict_proba(X)[:, 1]
            
            return predictions, probabilities
            
        except Exception as e:
            logger.error(f"Erro ao fazer predições: {str(e)}")
            raise
    
    def get_feature_importance(self, model_name: str = None) -> pd.DataFrame:
        """
        Retorna importância das features para um modelo.
        
        Args:
            model_name: Nome do modelo (usa o melhor se None)
            
        Returns:
            DataFrame com importância das features
        """
        try:
            if model_name is None:
                model_name = self.best_model_name
                model = self.best_model
            else:
                model = self.trained_models.get(model_name)
            
            if model is None:
                raise ValueError(f"Modelo {model_name} não encontrado")
            
            # Para Gradient Boosting, usar método específico
            if model_name == 'gradient_boosting':
                return model.get_feature_importance()
            
            # Para outros modelos
            classifier = model.named_steps['classifier']
            
            # Obter nomes das features após preprocessamento
            preprocessor = model.named_steps['preprocessor']
            feature_names = []
            
            for name, transformer, columns in preprocessor.transformers_:
                if name == 'num':
                    feature_names.extend(columns)
                elif name == 'cat':
                    # Para OneHotEncoder, obter nomes das features criadas
                    if hasattr(transformer, 'get_feature_names_out'):
                        cat_features = transformer.get_feature_names_out(columns)
                        feature_names.extend(cat_features)
                    else:
                        feature_names.extend(columns)
            
            # Obter importância baseada no tipo de modelo
            if hasattr(classifier, 'feature_importances_'):
                # Random Forest, Gradient Boosting
                importance = classifier.feature_importances_
            elif hasattr(classifier, 'coef_'):
                # Logistic Regression
                importance = np.abs(classifier.coef_[0])
            else:
                raise ValueError(f"Modelo {model_name} não suporta importância de features")
            
            # Criar DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importance)],
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return importance_df
            
        except Exception as e:
            logger.error(f"Erro ao calcular importância das features: {str(e)}")
            return pd.DataFrame()
    
    def save_model(self, filepath: str, model_name: str = None) -> None:
        """
        Salva modelo treinado em disco.
        
        Args:
            filepath: Caminho para salvar o modelo
            model_name: Nome do modelo (usa o melhor se None)
        """
        try:
            if model_name is None:
                model_name = self.best_model_name
                model = self.best_model
            else:
                model = self.trained_models.get(model_name)
            
            if model is None:
                raise ValueError(f"Modelo {model_name} não encontrado")
            
            # Criar diretório se não existir
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # Salvar modelo e metadados
            model_data = {
                'model': model,
                'model_name': model_name,
                'metrics': self.model_metrics.get(model_name, {}),
                'feature_names': self.feature_names,
                'target_recall': self.target_recall,
                'trained_at': datetime.now().isoformat()
            }
            
            joblib.dump(model_data, filepath)
            logger.info(f"Modelo {model_name} salvo em {filepath}")
            
        except Exception as e:
            logger.error(f"Erro ao salvar modelo: {str(e)}")
            raise
    
    def load_model(self, filepath: str) -> None:
        """
        Carrega modelo salvo do disco.
        
        Args:
            filepath: Caminho do modelo salvo
        """
        try:
            model_data = joblib.load(filepath)
            
            self.best_model = model_data['model']
            self.best_model_name = model_data['model_name']
            self.feature_names = model_data.get('feature_names', [])
            self.target_recall = model_data.get('target_recall', 0.85)
            
            # Restaurar métricas se disponíveis
            if 'metrics' in model_data:
                self.model_metrics[self.best_model_name] = model_data['metrics']
            
            logger.info(f"Modelo {self.best_model_name} carregado de {filepath}")
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {str(e)}")
            raise
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Retorna resumo dos modelos treinados.
        
        Returns:
            Dicionário com resumo dos modelos
        """
        try:
            summary = {
                'total_models': len(self.trained_models),
                'best_model': self.best_model_name,
                'target_recall': self.target_recall,
                'models_meeting_target': sum(
                    1 for metrics in self.model_metrics.values() 
                    if metrics.get('meets_recall_target', False)
                ),
                'model_metrics': self.model_metrics
            }
            
            if self.best_model_name and self.best_model_name in self.model_metrics:
                best_metrics = self.model_metrics[self.best_model_name]
                summary['best_model_metrics'] = {
                    'accuracy': best_metrics.get('accuracy', 0),
                    'precision': best_metrics.get('precision', 0),
                    'recall': best_metrics.get('recall', 0),
                    'f1_score': best_metrics.get('f1_score', 0),
                    'auc_roc': best_metrics.get('auc_roc', 0)
                }
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao gerar resumo dos modelos: {str(e)}")
            return {}