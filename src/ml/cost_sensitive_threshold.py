"""Módulo para otimização de threshold baseado em custos de FP/FN.

Este módulo implementa otimização de threshold considerando os custos específicos
de falsos positivos e falsos negativos para o contexto de manutenção preditiva.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from sklearn.metrics import confusion_matrix, precision_recall_curve
import logging

logger = logging.getLogger(__name__)

class CostSensitiveThresholdOptimizer:
    """
    Otimizador de threshold baseado em custos de falsos positivos e negativos.
    
    Attributes:
        fp_cost: Custo de falso positivo (parada desnecessária)
        fn_cost: Custo de falso negativo (falha não detectada)
        optimal_threshold: Threshold ótimo encontrado
        cost_analysis: Análise detalhada de custos por threshold
    """
    
    def __init__(self, fp_cost: float = 100.0, fn_cost: float = 1000.0):
        """
        Inicializa o otimizador com custos específicos.
        
        Args:
            fp_cost: Custo de falso positivo (default: 100.0)
            fn_cost: Custo de falso negativo (default: 1000.0)
        """
        self.fp_cost = fp_cost
        self.fn_cost = fn_cost
        self.optimal_threshold = 0.5
        self.cost_analysis = None
        
        logger.info(f"Inicializado otimizador com custos FP: {fp_cost}, FN: {fn_cost}")
    
    def calculate_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calcula custo total baseado na matriz de confusão.
        
        Args:
            y_true: Labels verdadeiros
            y_pred: Predições binárias
            
        Returns:
            Custo total
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        total_cost = (fp * self.fp_cost) + (fn * self.fn_cost)
        
        return total_cost
    
    def optimize_threshold(self, 
                          y_true: np.ndarray, 
                          y_pred_proba: np.ndarray,
                          threshold_range: Tuple[float, float] = (0.05, 0.95),
                          step_size: float = 0.01,
                          min_recall: float = 0.85) -> Dict:
        """
        Encontra threshold ótimo que minimiza custo total.
        
        Args:
            y_true: Labels verdadeiros
            y_pred_proba: Probabilidades preditas
            threshold_range: Range de thresholds para testar
            step_size: Tamanho do passo entre thresholds
            min_recall: Recall mínimo exigido
            
        Returns:
            Dicionário com resultados da otimização
        """
        try:
            thresholds = np.arange(threshold_range[0], threshold_range[1], step_size)
            
            results = []
            min_cost = float('inf')
            best_threshold = 0.5
            
            for threshold in thresholds:
                y_pred = (y_pred_proba >= threshold).astype(int)
                
                # Calcular métricas
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
                
                # Evitar divisão por zero
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                # Calcular custo
                cost = (fp * self.fp_cost) + (fn * self.fn_cost)
                
                result = {
                    'threshold': threshold,
                    'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'fp_cost': fp * self.fp_cost,
                    'fn_cost': fn * self.fn_cost,
                    'total_cost': cost,
                    'meets_recall_target': recall >= min_recall
                }
                
                results.append(result)
                
                # Atualizar melhor threshold (considerando recall mínimo)
                if recall >= min_recall and cost < min_cost:
                    min_cost = cost
                    best_threshold = threshold
            
            self.cost_analysis = pd.DataFrame(results)
            self.optimal_threshold = best_threshold
            
            # Estatísticas do threshold ótimo
            optimal_result = self.cost_analysis[
                self.cost_analysis['threshold'] == best_threshold
            ].iloc[0]
            
            optimization_summary = {
                'optimal_threshold': best_threshold,
                'optimal_cost': min_cost,
                'optimal_metrics': {
                    'precision': optimal_result['precision'],
                    'recall': optimal_result['recall'],
                    'f1_score': optimal_result['f1_score'],
                    'fp_count': optimal_result['fp'],
                    'fn_count': optimal_result['fn'],
                    'fp_cost': optimal_result['fp_cost'],
                    'fn_cost': optimal_result['fn_cost']
                },
                'cost_reduction': self._calculate_cost_reduction(),
                'thresholds_tested': len(thresholds),
                'valid_thresholds': len(self.cost_analysis[
                    self.cost_analysis['meets_recall_target']
                ])
            }
            
            logger.info(f"Threshold ótimo encontrado: {best_threshold:.3f}")
            logger.info(f"Custo mínimo: {min_cost:.2f}")
            logger.info(f"Recall: {optimal_result['recall']:.3f}")
            
            return optimization_summary
            
        except Exception as e:
            logger.error(f"Erro na otimização de threshold: {str(e)}")
            return {
                'optimal_threshold': 0.5,
                'optimal_cost': float('inf'),
                'error': str(e)
            }
    
    def _calculate_cost_reduction(self) -> Dict:
        """
        Calcula redução de custo comparado com threshold padrão (0.5).
        
        Returns:
            Dicionário com análise de redução de custo
        """
        if self.cost_analysis is None:
            return {}
        
        try:
            # Custo com threshold padrão (0.5)
            baseline_cost = self.cost_analysis[
                abs(self.cost_analysis['threshold'] - 0.5) < 0.01
            ]['total_cost'].iloc[0]
            
            # Custo com threshold ótimo
            optimal_cost = self.cost_analysis[
                self.cost_analysis['threshold'] == self.optimal_threshold
            ]['total_cost'].iloc[0]
            
            reduction_absolute = baseline_cost - optimal_cost
            reduction_percentage = (reduction_absolute / baseline_cost) * 100 if baseline_cost > 0 else 0
            
            return {
                'baseline_cost': baseline_cost,
                'optimal_cost': optimal_cost,
                'reduction_absolute': reduction_absolute,
                'reduction_percentage': reduction_percentage
            }
            
        except Exception as e:
            logger.warning(f"Erro ao calcular redução de custo: {str(e)}")
            return {}
    
    def get_threshold_impact_analysis(self, 
                                    top_n: int = 10) -> pd.DataFrame:
        """
        Retorna análise de impacto dos melhores thresholds.
        
        Args:
            top_n: Número de melhores thresholds para analisar
            
        Returns:
            DataFrame com análise de impacto
        """
        if self.cost_analysis is None:
            logger.warning("Análise de custo não disponível. Execute optimize_threshold primeiro.")
            return pd.DataFrame()
        
        # Filtrar apenas thresholds que atendem recall mínimo
        valid_analysis = self.cost_analysis[
            self.cost_analysis['meets_recall_target']
        ].copy()
        
        if valid_analysis.empty:
            logger.warning("Nenhum threshold atende o recall mínimo.")
            return self.cost_analysis.nsmallest(top_n, 'total_cost')
        
        # Ordenar por custo total e pegar top N
        top_thresholds = valid_analysis.nsmallest(top_n, 'total_cost')
        
        # Adicionar colunas de análise
        top_thresholds['cost_rank'] = range(1, len(top_thresholds) + 1)
        top_thresholds['cost_vs_optimal'] = (
            top_thresholds['total_cost'] - top_thresholds['total_cost'].min()
        )
        
        return top_thresholds[[
            'cost_rank', 'threshold', 'precision', 'recall', 'f1_score',
            'fp', 'fn', 'total_cost', 'cost_vs_optimal'
        ]]
    
    def get_cost_breakdown(self) -> Dict:
        """
        Retorna breakdown detalhado de custos para o threshold ótimo.
        
        Returns:
            Dicionário com breakdown de custos
        """
        if self.cost_analysis is None:
            return {}
        
        # Encontrar o threshold mais próximo (devido a precisão de ponto flutuante)
        threshold_diff = np.abs(self.cost_analysis['threshold'] - self.optimal_threshold)
        closest_idx = threshold_diff.idxmin()
        optimal_row = self.cost_analysis.loc[closest_idx]
        
        total_predictions = optimal_row['tp'] + optimal_row['tn'] + optimal_row['fp'] + optimal_row['fn']
        
        return {
            'threshold': self.optimal_threshold,
            'total_predictions': total_predictions,
            'confusion_matrix': {
                'true_positives': optimal_row['tp'],
                'true_negatives': optimal_row['tn'],
                'false_positives': optimal_row['fp'],
                'false_negatives': optimal_row['fn']
            },
            'costs': {
                'fp_unit_cost': self.fp_cost,
                'fn_unit_cost': self.fn_cost,
                'fp_total_cost': optimal_row['fp_cost'],
                'fn_total_cost': optimal_row['fn_cost'],
                'total_cost': optimal_row['total_cost']
            },
            'cost_distribution': {
                'fp_percentage': (optimal_row['fp_cost'] / optimal_row['total_cost']) * 100 if optimal_row['total_cost'] > 0 else 0,
                'fn_percentage': (optimal_row['fn_cost'] / optimal_row['total_cost']) * 100 if optimal_row['total_cost'] > 0 else 0
            },
            'metrics': {
                'precision': optimal_row['precision'],
                'recall': optimal_row['recall'],
                'f1_score': optimal_row['f1_score']
            }
        }
    
    def apply_threshold(self, y_pred_proba: np.ndarray) -> np.ndarray:
        """
        Aplica threshold ótimo às probabilidades.
        
        Args:
            y_pred_proba: Probabilidades preditas
            
        Returns:
            Predições binárias com threshold ótimo
        """
        return (y_pred_proba >= self.optimal_threshold).astype(int)
    
    def get_summary(self) -> Dict:
        """
        Retorna resumo completo da otimização.
        
        Returns:
            Dicionário com resumo da otimização
        """
        summary = {
            'optimizer_config': {
                'fp_cost': self.fp_cost,
                'fn_cost': self.fn_cost,
                'cost_ratio': self.fn_cost / self.fp_cost
            },
            'optimal_threshold': self.optimal_threshold,
            'cost_breakdown': self.get_cost_breakdown(),
            'cost_reduction': self._calculate_cost_reduction()
        }
        
        if self.cost_analysis is not None:
            summary['analysis_stats'] = {
                'thresholds_tested': len(self.cost_analysis),
                'min_cost': self.cost_analysis['total_cost'].min(),
                'max_cost': self.cost_analysis['total_cost'].max(),
                'cost_std': self.cost_analysis['total_cost'].std()
            }
        
        return summary