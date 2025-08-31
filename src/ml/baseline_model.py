"""
Modelo Baseline - Regressão Logística para Manutenção Preditiva.

Este módulo implementa o modelo baseline usando Regressão Logística,
focando em interpretabilidade e estabelecendo uma linha de base
para comparação com modelos mais complexos.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score, recall_score, precision_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class BaselineModel:
    """
    Modelo baseline usando Regressão Logística.
    
    Implementa um modelo explicável e interpretável que serve como
    linha de base para comparação com modelos mais complexos.
    Foca em atingir recall >= 0.85 mantendo interpretabilidade.
    """
    
    def __init__(self, target_recall: float = 0.85, random_state: int = 42):
        """
        Inicializa o modelo baseline.
        
        Args:
            target_recall: Recall mínimo desejado
            random_state: Seed para reprodutibilidade
        """
        self.target_recall = target_recall
        self.random_state = random_state
        
        # Modelo e preprocessador
        self.model = LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            class_weight='balanced',  # Lidar com desbalanceamento
            solver='liblinear'  # Melhor para datasets pequenos
        )
        self.scaler = StandardScaler()
        
        # Armazenar resultados
        self.is_trained = False
        self.feature_names = []
        self.coefficients = {}
        self.metrics = {}
        self.optimal_threshold = 0.5
        
        logger.info(f"BaselineModel inicializado com target_recall={target_recall}")
    
    def prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Prepara features para o modelo baseline.
        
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
            
            # Selecionar features mais relevantes para interpretabilidade
            baseline_features = [
                'temperatura_ar', 'temperatura_processo', 'delta_temp',
                'velocidade_rotacional', 'torque', 'carga_mecanica',
                'desgaste_da_ferramenta'
            ]
            
            # Usar apenas features disponíveis
            available_features = [f for f in baseline_features if f in X_prepared.columns]
            
            if len(available_features) < 3:
                logger.warning(f"Poucas features disponíveis: {available_features}")
            
            X_baseline = X_prepared[available_features]
            
            # Tratar valores ausentes
            X_baseline = X_baseline.fillna(X_baseline.median())
            
            self.feature_names = available_features
            
            logger.info(f"Features preparadas para baseline: {available_features}")
            
            return X_baseline
            
        except Exception as e:
            logger.error(f"Erro ao preparar features: {str(e)}")
            raise
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Treina o modelo baseline.
        
        Args:
            X: Features de treino
            y: Target de treino
            
        Returns:
            Dicionário com métricas de treino
        """
        try:
            logger.info("Iniciando treinamento do modelo baseline...")
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            
            # Normalizar features
            X_scaled = self.scaler.fit_transform(X_prepared)
            
            # Treinar modelo
            self.model.fit(X_scaled, y)
            self.is_trained = True
            
            # Extrair coeficientes para interpretabilidade
            self.coefficients = dict(zip(self.feature_names, self.model.coef_[0]))
            
            # Avaliar no conjunto de treino
            y_pred = self.model.predict(X_scaled)
            y_pred_proba = self.model.predict_proba(X_scaled)[:, 1]
            
            train_metrics = {
                'accuracy': self.model.score(X_scaled, y),
                'precision': precision_score(y, y_pred),
                'recall': recall_score(y, y_pred),
                'f1_score': f1_score(y, y_pred),
                'auc_roc': roc_auc_score(y, y_pred_proba)
            }
            
            logger.info("Modelo baseline treinado com sucesso!")
            logger.info(f"Métricas de treino: {train_metrics}")
            
            return train_metrics
            
        except Exception as e:
            logger.error(f"Erro ao treinar modelo baseline: {str(e)}")
            raise
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Avalia o modelo baseline.
        
        Args:
            X: Features de teste
            y: Target de teste
            
        Returns:
            Dicionário com métricas detalhadas
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            X_scaled = self.scaler.transform(X_prepared)
            
            # Predições
            y_pred = self.model.predict(X_scaled)
            y_pred_proba = self.model.predict_proba(X_scaled)[:, 1]
            
            # Métricas básicas
            metrics = {
                'accuracy': self.model.score(X_scaled, y),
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
            
            self.metrics = metrics
            self.optimal_threshold = optimal_threshold
            
            logger.info("Avaliação do modelo baseline:")
            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  F1-Score: {metrics['f1_score']:.3f}")
            logger.info(f"  AUC-ROC: {metrics['auc_roc']:.3f}")
            logger.info(f"  Threshold otimizado: {optimal_threshold:.3f}")
            logger.info(f"  Recall otimizado: {metrics['optimized_recall']:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Erro ao avaliar modelo baseline: {str(e)}")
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
        Faz predições usando o modelo baseline.
        
        Args:
            X: Features para predição
            use_optimal_threshold: Se deve usar threshold otimizado
            
        Returns:
            Tuple com (predições, probabilidades)
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            X_scaled = self.scaler.transform(X_prepared)
            
            # Probabilidades
            probabilities = self.model.predict_proba(X_scaled)[:, 1]
            
            # Predições
            if use_optimal_threshold:
                predictions = (probabilities >= self.optimal_threshold).astype(int)
            else:
                predictions = self.model.predict(X_scaled)
            
            return predictions, probabilities
            
        except Exception as e:
            logger.error(f"Erro ao fazer predições: {str(e)}")
            raise
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Retorna importância das features baseada nos coeficientes.
        
        Returns:
            DataFrame com importância das features
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            # Importância baseada no valor absoluto dos coeficientes
            importance_data = []
            for feature, coef in self.coefficients.items():
                importance_data.append({
                    'feature': feature,
                    'coefficient': coef,
                    'abs_coefficient': abs(coef),
                    'importance': abs(coef),
                    'effect': 'Positivo' if coef > 0 else 'Negativo'
                })
            
            importance_df = pd.DataFrame(importance_data)
            importance_df = importance_df.sort_values('importance', ascending=False)
            
            # Normalizar importância para 0-1
            max_importance = importance_df['importance'].max()
            if max_importance > 0:
                importance_df['importance_normalized'] = importance_df['importance'] / max_importance
            else:
                importance_df['importance_normalized'] = 0
            
            return importance_df
            
        except Exception as e:
            logger.error(f"Erro ao calcular importância das features: {str(e)}")
            return pd.DataFrame()
    
    def plot_coefficients(self, figsize: Tuple[int, int] = (10, 6)) -> None:
        """
        Plota coeficientes do modelo para interpretabilidade.
        
        Args:
            figsize: Tamanho da figura
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            importance_df = self.get_feature_importance()
            
            plt.figure(figsize=figsize)
            
            # Criar gráfico de barras
            colors = ['red' if coef < 0 else 'blue' for coef in importance_df['coefficient']]
            
            plt.barh(importance_df['feature'], importance_df['coefficient'], color=colors, alpha=0.7)
            plt.xlabel('Coeficiente')
            plt.ylabel('Features')
            plt.title('Coeficientes do Modelo Baseline (Regressão Logística)')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            
            # Adicionar valores nos bars
            for i, (feature, coef) in enumerate(zip(importance_df['feature'], importance_df['coefficient'])):
                plt.text(coef + (0.01 if coef >= 0 else -0.01), i, f'{coef:.3f}', 
                        va='center', ha='left' if coef >= 0 else 'right')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"Erro ao plotar coeficientes: {str(e)}")
    
    def get_interpretation_summary(self) -> Dict[str, Any]:
        """
        Retorna resumo interpretativo do modelo.
        
        Returns:
            Dicionário com interpretação do modelo
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            importance_df = self.get_feature_importance()
            
            # Features mais importantes
            top_positive = importance_df[importance_df['coefficient'] > 0].head(3)
            top_negative = importance_df[importance_df['coefficient'] < 0].head(3)
            
            summary = {
                'model_type': 'Regressão Logística (Baseline)',
                'total_features': len(self.feature_names),
                'intercept': float(self.model.intercept_[0]),
                'top_positive_features': top_positive[['feature', 'coefficient']].to_dict('records'),
                'top_negative_features': top_negative[['feature', 'coefficient']].to_dict('records'),
                'feature_importance_ranking': importance_df[['feature', 'importance_normalized']].to_dict('records'),
                'interpretation': {
                    'most_important_feature': importance_df.iloc[0]['feature'],
                    'strongest_positive_predictor': top_positive.iloc[0]['feature'] if not top_positive.empty else None,
                    'strongest_negative_predictor': top_negative.iloc[0]['feature'] if not top_negative.empty else None
                }
            }
            
            # Adicionar métricas se disponíveis
            if self.metrics:
                summary['performance'] = {
                    'recall': self.metrics.get('recall', 0),
                    'precision': self.metrics.get('precision', 0),
                    'f1_score': self.metrics.get('f1_score', 0),
                    'auc_roc': self.metrics.get('auc_roc', 0),
                    'meets_recall_target': self.metrics.get('meets_recall_target', False),
                    'optimal_threshold': self.optimal_threshold
                }
            
            return summary
            
        except Exception as e:
            logger.error(f"Erro ao gerar resumo interpretativo: {str(e)}")
            return {}
    
    def explain_prediction(self, X: pd.DataFrame, index: int = 0) -> Dict[str, Any]:
        """
        Explica uma predição específica.
        
        Args:
            X: Features
            index: Índice da predição a explicar
            
        Returns:
            Dicionário com explicação da predição
        """
        try:
            if not self.is_trained:
                raise ValueError("Modelo não foi treinado ainda")
            
            # Preparar features
            X_prepared = self.prepare_features(X)
            X_scaled = self.scaler.transform(X_prepared)
            
            # Predição para o exemplo específico
            sample = X_scaled[index:index+1]
            probability = self.model.predict_proba(sample)[0, 1]
            prediction = (probability >= self.optimal_threshold).astype(int)
            
            # Contribuição de cada feature
            feature_contributions = []
            for i, (feature, coef) in enumerate(self.coefficients.items()):
                feature_value = X_prepared.iloc[index, i]
                scaled_value = sample[0, i]
                contribution = coef * scaled_value
                
                feature_contributions.append({
                    'feature': feature,
                    'value': feature_value,
                    'scaled_value': scaled_value,
                    'coefficient': coef,
                    'contribution': contribution
                })
            
            # Ordenar por contribuição absoluta
            feature_contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
            
            explanation = {
                'prediction': int(prediction),
                'probability': float(probability),
                'threshold_used': self.optimal_threshold,
                'intercept': float(self.model.intercept_[0]),
                'feature_contributions': feature_contributions,
                'top_positive_contributors': [
                    fc for fc in feature_contributions if fc['contribution'] > 0
                ][:3],
                'top_negative_contributors': [
                    fc for fc in feature_contributions if fc['contribution'] < 0
                ][:3]
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Erro ao explicar predição: {str(e)}")
            return {}