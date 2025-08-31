import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from sklearn.metrics import (
    precision_recall_curve, roc_curve, auc, confusion_matrix,
    classification_report, precision_score, recall_score, f1_score
)
from sklearn.inspection import partial_dependence
import sys
import os

# Adicionar src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data.database_manager import DatabaseManager
from data.views import DashboardViews
from ml.pipeline import MLPipeline
from config.integration import ConfigIntegrationManager
from config.settings import ConfigManager

def load_data():
    """Carrega dados e inicializa componentes."""
    try:
        # Inicializar componentes
        config_manager = ConfigManager()
        config_integration = ConfigIntegrationManager()
        db_manager = DatabaseManager()
        views = DashboardViews(db_manager)
        ml_pipeline = MLPipeline(db_manager)
        
        # Carregar dados de exemplo se não existirem
        if db_manager.itens.empty:
            csv_paths = {
                'train': 'bootcamp_train.csv',
                'test': 'bootcamp_test.csv'
            }
            db_manager.load_from_csv(csv_paths)
        
        return {
            'config_manager': config_manager,
            'config_integration': config_integration,
            'db_manager': db_manager,
            'views': views,
            'ml_pipeline': ml_pipeline
        }
    except Exception as e:
        st.error(f"Erro ao carregar dados: {str(e)}")
        return None

def show_data_quality(views):
    """Exibe análise de qualidade dos dados."""
    st.header("📊 Qualidade dos Dados")
    
    try:
        quality_summary = views.get_data_quality_summary()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Estatísticas Gerais")
            st.dataframe(quality_summary)
        
        with col2:
            st.subheader("Valores Ausentes por Tabela")
            
            # Análise de valores ausentes
            missing_data = []
            for table_name in ['itens', 'medidas', 'treino', 'predicoes']:
                table = getattr(views.db, table_name)
                if not table.empty:
                    missing_count = table.isnull().sum().sum()
                    total_values = table.size
                    missing_pct = (missing_count / total_values) * 100 if total_values > 0 else 0
                    missing_data.append({
                        'Tabela': table_name,
                        'Valores Ausentes': missing_count,
                        'Total Valores': total_values,
                        'Percentual (%)': round(missing_pct, 2)
                    })
            
            if missing_data:
                missing_df = pd.DataFrame(missing_data)
                st.dataframe(missing_df)
                
                # Gráfico de valores ausentes
                fig = px.bar(
                    missing_df, 
                    x='Tabela', 
                    y='Percentual (%)',
                    title='Percentual de Valores Ausentes por Tabela',
                    color='Percentual (%)',
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Análise de tipos de dados
        st.subheader("Tipos de Dados")
        if not views.db.medidas.empty:
            dtypes_info = views.db.medidas.dtypes.reset_index()
            dtypes_info.columns = ['Coluna', 'Tipo']
            dtypes_info['Tipo'] = dtypes_info['Tipo'].astype(str)
            
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(dtypes_info)
            
            with col2:
                # Contagem por tipo
                type_counts = dtypes_info['Tipo'].value_counts()
                fig = px.pie(
                    values=type_counts.values,
                    names=type_counts.index,
                    title='Distribuição de Tipos de Dados'
                )
                st.plotly_chart(fig, use_container_width=True)
    
    except Exception as e:
        st.error(f"Erro ao analisar qualidade dos dados: {str(e)}")

def show_data_distributions(db_manager):
    """Exibe distribuições das variáveis."""
    st.header("📈 Distribuições das Variáveis")
    
    try:
        if db_manager.medidas.empty:
            st.warning("Nenhum dado de medidas disponível.")
            return
        
        # Selecionar variáveis numéricas
        numeric_cols = db_manager.medidas.select_dtypes(include=[np.number]).columns.tolist()
        if 'id' in numeric_cols:
            numeric_cols.remove('id')
        
        if not numeric_cols:
            st.warning("Nenhuma variável numérica encontrada.")
            return
        
        # Seletor de variáveis
        selected_vars = st.multiselect(
            "Selecione as variáveis para análise:",
            numeric_cols,
            default=numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols
        )
        
        if not selected_vars:
            st.warning("Selecione pelo menos uma variável.")
            return
        
        # Tipo de gráfico
        chart_type = st.selectbox(
            "Tipo de visualização:",
            ["Histograma", "Box Plot", "Violin Plot", "Densidade"]
        )
        
        # Criar subplots
        n_vars = len(selected_vars)
        cols = min(2, n_vars)
        rows = (n_vars + cols - 1) // cols
        
        if chart_type == "Histograma":
            fig = make_subplots(
                rows=rows, cols=cols,
                subplot_titles=selected_vars,
                vertical_spacing=0.1
            )
            
            for i, var in enumerate(selected_vars):
                row = i // cols + 1
                col = i % cols + 1
                
                fig.add_trace(
                    go.Histogram(
                        x=db_manager.medidas[var].dropna(),
                        name=var,
                        showlegend=False
                    ),
                    row=row, col=col
                )
            
            fig.update_layout(
                title="Distribuições - Histogramas",
                height=300 * rows
            )
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Box Plot":
            fig = go.Figure()
            for var in selected_vars:
                fig.add_trace(
                    go.Box(
                        y=db_manager.medidas[var].dropna(),
                        name=var
                    )
                )
            
            fig.update_layout(
                title="Distribuições - Box Plots",
                yaxis_title="Valores"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Violin Plot":
            fig = go.Figure()
            for var in selected_vars:
                fig.add_trace(
                    go.Violin(
                        y=db_manager.medidas[var].dropna(),
                        name=var,
                        box_visible=True
                    )
                )
            
            fig.update_layout(
                title="Distribuições - Violin Plots",
                yaxis_title="Valores"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Densidade":
            fig = go.Figure()
            for var in selected_vars:
                data = db_manager.medidas[var].dropna()
                if len(data) > 1:
                    hist_data = [data]
                    group_labels = [var]
                    
                    # Criar curva de densidade
                    from scipy import stats
                    density = stats.gaussian_kde(data)
                    xs = np.linspace(data.min(), data.max(), 200)
                    ys = density(xs)
                    
                    fig.add_trace(
                        go.Scatter(
                            x=xs, y=ys,
                            mode='lines',
                            name=var,
                            fill='tonexty' if var != selected_vars[0] else 'tozeroy'
                        )
                    )
            
            fig.update_layout(
                title="Distribuições - Curvas de Densidade",
                xaxis_title="Valores",
                yaxis_title="Densidade"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Estatísticas descritivas
        st.subheader("Estatísticas Descritivas")
        desc_stats = db_manager.medidas[selected_vars].describe()
        st.dataframe(desc_stats)
    
    except Exception as e:
        st.error(f"Erro ao exibir distribuições: {str(e)}")

def show_model_performance(ml_pipeline, db_manager):
    """Exibe performance dos modelos."""
    st.header("🎯 Performance dos Modelos")
    
    try:
        if db_manager.treino.empty:
            st.warning("Nenhum dado de treino disponível.")
            return
        
        # Verificar se há modelos treinados
        available_models = []
        for model_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:
            if hasattr(ml_pipeline, model_name) and getattr(ml_pipeline, model_name) is not None:
                available_models.append(model_name)
        
        if not available_models:
            st.warning("Nenhum modelo treinado disponível. Treine os modelos primeiro.")
            return
        
        # Preparar dados
        X = db_manager.treino.drop(['id', 'falha'], axis=1, errors='ignore')
        y = db_manager.treino['falha'] if 'falha' in db_manager.treino.columns else None
        
        if y is None:
            st.error("Coluna 'falha' não encontrada nos dados de treino.")
            return
        
        # Calcular métricas para cada modelo
        model_metrics = {}
        
        for model_name in available_models:
            try:
                model = getattr(ml_pipeline, model_name)
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X)[:, 1]
                    y_pred = model.predict(X)
                    
                    # Calcular métricas
                    precision, recall, _ = precision_recall_curve(y, y_proba)
                    fpr, tpr, _ = roc_curve(y, y_proba)
                    
                    model_metrics[model_name] = {
                        'y_true': y,
                        'y_proba': y_proba,
                        'y_pred': y_pred,
                        'precision': precision,
                        'recall': recall,
                        'fpr': fpr,
                        'tpr': tpr,
                        'auc_pr': auc(recall, precision),
                        'auc_roc': auc(fpr, tpr),
                        'f1': f1_score(y, y_pred),
                        'precision_score': precision_score(y, y_pred),
                        'recall_score': recall_score(y, y_pred)
                    }
            except Exception as e:
                st.warning(f"Erro ao avaliar modelo {model_name}: {str(e)}")
        
        if not model_metrics:
            st.error("Não foi possível avaliar nenhum modelo.")
            return
        
        # Curvas PR e ROC
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Curvas Precision-Recall")
            fig_pr = go.Figure()
            
            for model_name, metrics in model_metrics.items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=metrics['recall'],
                        y=metrics['precision'],
                        mode='lines',
                        name=f"{model_name} (AUC={metrics['auc_pr']:.3f})"
                    )
                )
            
            fig_pr.update_layout(
                title="Curvas Precision-Recall",
                xaxis_title="Recall",
                yaxis_title="Precision"
            )
            st.plotly_chart(fig_pr, use_container_width=True)
        
        with col2:
            st.subheader("Curvas ROC")
            fig_roc = go.Figure()
            
            for model_name, metrics in model_metrics.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=metrics['fpr'],
                        y=metrics['tpr'],
                        mode='lines',
                        name=f"{model_name} (AUC={metrics['auc_roc']:.3f})"
                    )
                )
            
            # Linha diagonal
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode='lines',
                    line=dict(dash='dash', color='gray'),
                    name='Random'
                )
            )
            
            fig_roc.update_layout(
                title="Curvas ROC",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate"
            )
            st.plotly_chart(fig_roc, use_container_width=True)
        
        # Tabela de métricas
        st.subheader("Resumo de Métricas")
        metrics_df = pd.DataFrame({
            'Modelo': list(model_metrics.keys()),
            'AUC-PR': [m['auc_pr'] for m in model_metrics.values()],
            'AUC-ROC': [m['auc_roc'] for m in model_metrics.values()],
            'F1-Score': [m['f1'] for m in model_metrics.values()],
            'Precision': [m['precision_score'] for m in model_metrics.values()],
            'Recall': [m['recall_score'] for m in model_metrics.values()]
        })
        
        # Destacar melhor modelo
        def highlight_best(s):
            if s.name in ['AUC-PR', 'AUC-ROC', 'F1-Score', 'Precision', 'Recall']:
                is_max = s == s.max()
                return ['background-color: lightgreen' if v else '' for v in is_max]
            return ['' for _ in s]
        
        styled_df = metrics_df.style.apply(highlight_best, axis=0)
        st.dataframe(styled_df, use_container_width=True)
    
    except Exception as e:
        st.error(f"Erro ao exibir performance dos modelos: {str(e)}")

def show_confusion_matrix(ml_pipeline, db_manager, config_manager):
    """Exibe matriz de confusão com threshold atual."""
    st.header("🎯 Matriz de Confusão")
    
    try:
        if db_manager.treino.empty:
            st.warning("Nenhum dado de treino disponível.")
            return
        
        # Selecionar modelo
        available_models = []
        for model_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:
            if hasattr(ml_pipeline, model_name) and getattr(ml_pipeline, model_name) is not None:
                available_models.append(model_name)
        
        if not available_models:
            st.warning("Nenhum modelo treinado disponível.")
            return
        
        selected_model = st.selectbox("Selecione o modelo:", available_models)
        
        # Preparar dados
        X = db_manager.treino.drop(['id', 'falha'], axis=1, errors='ignore')
        y = db_manager.treino['falha'] if 'falha' in db_manager.treino.columns else None
        
        if y is None:
            st.error("Coluna 'falha' não encontrada nos dados de treino.")
            return
        
        # Obter threshold atual
        threshold_config = config_manager.get_threshold_config()
        current_threshold = threshold_config.threshold_parar
        
        # Fazer predições
        model = getattr(ml_pipeline, selected_model)
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= current_threshold).astype(int)
        
        # Calcular matriz de confusão
        cm = confusion_matrix(y, y_pred)
        
        # Visualizar matriz de confusão
        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title=f"Matriz de Confusão - {selected_model} (Threshold: {current_threshold:.3f})",
            labels=dict(x="Predito", y="Real", color="Contagem"),
            x=['Não Falha', 'Falha'],
            y=['Não Falha', 'Falha']
        )
        
        fig.update_layout(width=500, height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Métricas detalhadas
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Métricas")
            precision = precision_score(y, y_pred)
            recall = recall_score(y, y_pred)
            f1 = f1_score(y, y_pred)
            
            st.metric("Precision", f"{precision:.3f}")
            st.metric("Recall", f"{recall:.3f}")
            st.metric("F1-Score", f"{f1:.3f}")
        
        with col2:
            st.subheader("Detalhes da Matriz")
            tn, fp, fn, tp = cm.ravel()
            
            st.metric("True Negatives", tn)
            st.metric("False Positives", fp)
            st.metric("False Negatives", fn)
            st.metric("True Positives", tp)
        
        # Relatório de classificação
        st.subheader("Relatório de Classificação")
        report = classification_report(y, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df)
    
    except Exception as e:
        st.error(f"Erro ao exibir matriz de confusão: {str(e)}")

def show_threshold_tuning(ml_pipeline, db_manager, config_manager):
    """Interface para ajuste de threshold."""
    st.header("⚙️ Ajuste de Threshold")
    
    try:
        if db_manager.treino.empty:
            st.warning("Nenhum dado de treino disponível.")
            return
        
        # Selecionar modelo
        available_models = []
        for model_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:
            if hasattr(ml_pipeline, model_name) and getattr(ml_pipeline, model_name) is not None:
                available_models.append(model_name)
        
        if not available_models:
            st.warning("Nenhum modelo treinado disponível.")
            return
        
        selected_model = st.selectbox("Selecione o modelo:", available_models, key="threshold_model")
        
        # Preparar dados
        X = db_manager.treino.drop(['id', 'falha'], axis=1, errors='ignore')
        y = db_manager.treino['falha'] if 'falha' in db_manager.treino.columns else None
        
        if y is None:
            st.error("Coluna 'falha' não encontrada nos dados de treino.")
            return
        
        # Obter threshold atual
        threshold_config = config_manager.get_threshold_config()
        current_threshold = threshold_config.threshold_parar
        
        # Slider para threshold
        new_threshold = st.slider(
            "Threshold de Falha:",
            min_value=0.0,
            max_value=1.0,
            value=current_threshold,
            step=0.01,
            key="threshold_slider"
        )
        
        # Fazer predições
        model = getattr(ml_pipeline, selected_model)
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_proba >= new_threshold).astype(int)
        
        # Calcular métricas em tempo real
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        # Exibir métricas
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Precision", 
                f"{precision:.3f}",
                delta=f"{precision - precision_score(y, (y_proba >= current_threshold).astype(int)):.3f}"
            )
        
        with col2:
            st.metric(
                "Recall", 
                f"{recall:.3f}",
                delta=f"{recall - recall_score(y, (y_proba >= current_threshold).astype(int)):.3f}"
            )
        
        with col3:
            st.metric(
                "F1-Score", 
                f"{f1:.3f}",
                delta=f"{f1 - f1_score(y, (y_proba >= current_threshold).astype(int)):.3f}"
            )
        
        # Gráfico de métricas vs threshold
        thresholds = np.arange(0.1, 1.0, 0.01)
        precisions = []
        recalls = []
        f1_scores = []
        
        for t in thresholds:
            y_pred_t = (y_proba >= t).astype(int)
            if len(np.unique(y_pred_t)) > 1:  # Evitar divisão por zero
                precisions.append(precision_score(y, y_pred_t))
                recalls.append(recall_score(y, y_pred_t))
                f1_scores.append(f1_score(y, y_pred_t))
            else:
                precisions.append(0)
                recalls.append(0)
                f1_scores.append(0)
        
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=precisions,
                mode='lines',
                name='Precision',
                line=dict(color='blue')
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=recalls,
                mode='lines',
                name='Recall',
                line=dict(color='red')
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=f1_scores,
                mode='lines',
                name='F1-Score',
                line=dict(color='green')
            )
        )
        
        # Linha vertical para threshold atual
        fig.add_vline(
            x=new_threshold,
            line_dash="dash",
            line_color="orange",
            annotation_text=f"Threshold: {new_threshold:.3f}"
        )
        
        fig.update_layout(
            title="Métricas vs Threshold",
            xaxis_title="Threshold",
            yaxis_title="Valor da Métrica",
            yaxis=dict(range=[0, 1])
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Botão para salvar threshold
        if st.button("Salvar Novo Threshold"):
            try:
                config_manager.update_threshold_config(threshold_parar=new_threshold)
                st.success(f"Threshold atualizado para {new_threshold:.3f}")
                st.rerun()
            except Exception as e:
                st.error(f"Erro ao salvar threshold: {str(e)}")
    
    except Exception as e:
        st.error(f"Erro no ajuste de threshold: {str(e)}")

def show_feature_importance(ml_pipeline, db_manager):
    """Exibe importância das features."""
    st.header("🔍 Importância das Features")
    
    try:
        if db_manager.treino.empty:
            st.warning("Nenhum dado de treino disponível.")
            return
        
        # Selecionar modelo
        available_models = []
        for model_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:
            if hasattr(ml_pipeline, model_name) and getattr(ml_pipeline, model_name) is not None:
                available_models.append(model_name)
        
        if not available_models:
            st.warning("Nenhum modelo treinado disponível.")
            return
        
        selected_model = st.selectbox("Selecione o modelo:", available_models, key="importance_model")
        
        # Preparar dados
        X = db_manager.treino.drop(['id', 'falha'], axis=1, errors='ignore')
        feature_names = X.columns.tolist()
        
        model = getattr(ml_pipeline, selected_model)
        
        # Obter importâncias
        if hasattr(model, 'feature_importances_'):
            # Random Forest e Gradient Boosting
            importances = model.feature_importances_
            importance_type = "Feature Importance"
        elif hasattr(model, 'coef_'):
            # Logistic Regression
            importances = np.abs(model.coef_[0])
            importance_type = "Coeficientes (Valor Absoluto)"
        else:
            st.error("Modelo não suporta análise de importância.")
            return
        
        # Criar DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=True)
        
        # Gráfico de barras horizontal
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title=f"{importance_type} - {selected_model}",
            color='Importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(height=max(400, len(feature_names) * 25))
        st.plotly_chart(fig, use_container_width=True)
        
        # Tabela de importâncias
        st.subheader("Ranking de Importância")
        importance_df_sorted = importance_df.sort_values('Importance', ascending=False).reset_index(drop=True)
        importance_df_sorted.index += 1
        st.dataframe(importance_df_sorted)
        
        # Top 5 features
        st.subheader("Top 5 Features Mais Importantes")
        top_5 = importance_df_sorted.head(5)
        
        for i, row in top_5.iterrows():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**{i}. {row['Feature']}**")
            with col2:
                st.write(f"{row['Importance']:.4f}")
    
    except Exception as e:
        st.error(f"Erro ao exibir importância das features: {str(e)}")

def show_cost_simulation(ml_pipeline, db_manager, config_manager):
    """Simula impacto de custos FP/FN."""
    st.header("💰 Simulação de Custos")
    
    try:
        if db_manager.treino.empty:
            st.warning("Nenhum dado de treino disponível.")
            return
        
        # Parâmetros de custo
        col1, col2 = st.columns(2)
        
        with col1:
            cost_fp = st.number_input(
                "Custo de Falso Positivo (R$):",
                min_value=0.0,
                value=1000.0,
                step=100.0,
                help="Custo de uma manutenção desnecessária"
            )
        
        with col2:
            cost_fn = st.number_input(
                "Custo de Falso Negativo (R$):",
                min_value=0.0,
                value=10000.0,
                step=1000.0,
                help="Custo de uma falha não detectada"
            )
        
        # Selecionar modelo
        available_models = []
        for model_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:
            if hasattr(ml_pipeline, model_name) and getattr(ml_pipeline, model_name) is not None:
                available_models.append(model_name)
        
        if not available_models:
            st.warning("Nenhum modelo treinado disponível.")
            return
        
        selected_model = st.selectbox("Selecione o modelo:", available_models, key="cost_model")
        
        # Preparar dados
        X = db_manager.treino.drop(['id', 'falha'], axis=1, errors='ignore')
        y = db_manager.treino['falha'] if 'falha' in db_manager.treino.columns else None
        
        if y is None:
            st.error("Coluna 'falha' não encontrada nos dados de treino.")
            return
        
        # Fazer predições
        model = getattr(ml_pipeline, selected_model)
        y_proba = model.predict_proba(X)[:, 1]
        
        # Simular diferentes thresholds
        thresholds = np.arange(0.1, 1.0, 0.01)
        costs = []
        fps = []
        fns = []
        total_costs = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            cm = confusion_matrix(y, y_pred)
            
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                # Caso especial quando só há uma classe
                fp = fn = 0
                if len(np.unique(y_pred)) == 1:
                    if y_pred[0] == 0:
                        tn = len(y) - sum(y)
                        tp = 0
                        fn = sum(y)
                    else:
                        tp = sum(y)
                        tn = 0
                        fp = len(y) - sum(y)
            
            cost_total = fp * cost_fp + fn * cost_fn
            
            costs.append(cost_total)
            fps.append(fp)
            fns.append(fn)
            total_costs.append(cost_total)
        
        # Encontrar threshold ótimo
        optimal_idx = np.argmin(costs)
        optimal_threshold = thresholds[optimal_idx]
        optimal_cost = costs[optimal_idx]
        
        # Gráfico de custos vs threshold
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=costs,
                mode='lines',
                name='Custo Total',
                line=dict(color='red', width=3)
            )
        )
        
        # Marcar threshold ótimo
        fig.add_vline(
            x=optimal_threshold,
            line_dash="dash",
            line_color="green",
            annotation_text=f"Ótimo: {optimal_threshold:.3f}"
        )
        
        fig.add_trace(
            go.Scatter(
                x=[optimal_threshold],
                y=[optimal_cost],
                mode='markers',
                name='Threshold Ótimo',
                marker=dict(color='green', size=10)
            )
        )
        
        fig.update_layout(
            title="Custo Total vs Threshold",
            xaxis_title="Threshold",
            yaxis_title="Custo Total (R$)"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Detalhes do threshold ótimo
        st.subheader("Threshold Ótimo")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Threshold", f"{optimal_threshold:.3f}")
        
        with col2:
            st.metric("Custo Total", f"R$ {optimal_cost:,.2f}")
        
        with col3:
            st.metric("Falsos Positivos", fps[optimal_idx])
        
        with col4:
            st.metric("Falsos Negativos", fns[optimal_idx])
        
        # Comparação com threshold atual
        current_threshold = config_manager.get_threshold_config().threshold_parar
        current_idx = np.argmin(np.abs(thresholds - current_threshold))
        current_cost = costs[current_idx]
        
        st.subheader("Comparação com Threshold Atual")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "Threshold Atual",
                f"{current_threshold:.3f}",
                delta=f"{current_threshold - optimal_threshold:.3f}"
            )
        
        with col2:
            st.metric(
                "Custo Atual",
                f"R$ {current_cost:,.2f}",
                delta=f"R$ {current_cost - optimal_cost:,.2f}"
            )
        
        # Economia potencial
        savings = current_cost - optimal_cost
        if savings > 0:
            st.success(f"💰 Economia potencial: R$ {savings:,.2f} ({(savings/current_cost)*100:.1f}%)")
        elif savings < 0:
            st.warning(f"⚠️ Custo adicional: R$ {abs(savings):,.2f} ({(abs(savings)/current_cost)*100:.1f}%)")
        else:
            st.info("✅ Threshold atual já é ótimo!")
        
        # Botão para aplicar threshold ótimo
        if st.button("Aplicar Threshold Ótimo"):
            try:
                config_manager.update_threshold_config(threshold_parar=optimal_threshold)
                st.success(f"Threshold atualizado para {optimal_threshold:.3f}")
                st.rerun()
            except Exception as e:
                st.error(f"Erro ao aplicar threshold: {str(e)}")
    
    except Exception as e:
        st.error(f"Erro na simulação de custos: {str(e)}")

def main():
    """Função principal do dashboard analítico."""
    st.set_page_config(
        page_title="Dashboard Analítico - Manutenção Preditiva",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 Dashboard Analítico - Qualidade & Modelo")
    st.markdown("---")
    
    # Carregar dados
    components = load_data()
    if components is None:
        st.error("Erro ao carregar componentes do sistema.")
        return
    
    # Sidebar para navegação
    st.sidebar.title("📋 Navegação")
    
    pages = {
        "📊 Qualidade dos Dados": "quality",
        "📈 Distribuições": "distributions",
        "🎯 Performance dos Modelos": "performance",
        "🎯 Matriz de Confusão": "confusion",
        "⚙️ Ajuste de Threshold": "threshold",
        "🔍 Importância das Features": "importance",
        "💰 Simulação de Custos": "costs"
    }
    
    selected_page = st.sidebar.selectbox(
        "Selecione uma análise:",
        list(pages.keys())
    )
    
    page_key = pages[selected_page]
    
    # Exibir página selecionada
    if page_key == "quality":
        show_data_quality(components['views'])
    
    elif page_key == "distributions":
        show_data_distributions(components['db_manager'])
    
    elif page_key == "performance":
        show_model_performance(components['ml_pipeline'], components['db_manager'])
    
    elif page_key == "confusion":
        show_confusion_matrix(
            components['ml_pipeline'], 
            components['db_manager'], 
            components['config_manager']
        )
    
    elif page_key == "threshold":
        show_threshold_tuning(
            components['ml_pipeline'], 
            components['db_manager'], 
            components['config_manager']
        )
    
    elif page_key == "importance":
        show_feature_importance(components['ml_pipeline'], components['db_manager'])
    
    elif page_key == "costs":
        show_cost_simulation(
            components['ml_pipeline'], 
            components['db_manager'], 
            components['config_manager']
        )
    
    # Informações do sistema na sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ️ Informações do Sistema")
    
    try:
        # Status dos dados
        db_manager = components['db_manager']
        st.sidebar.metric("Itens", len(db_manager.itens))
        st.sidebar.metric("Medidas", len(db_manager.medidas))
        st.sidebar.metric("Dados de Treino", len(db_manager.treino))
        st.sidebar.metric("Predições", len(db_manager.predicoes))
        
        # Status dos modelos
        ml_pipeline = components['ml_pipeline']
        models_trained = 0
        for model_name in ['logistic_regression', 'random_forest', 'gradient_boosting']:
            if hasattr(ml_pipeline, model_name) and getattr(ml_pipeline, model_name) is not None:
                models_trained += 1
        
        st.sidebar.metric("Modelos Treinados", f"{models_trained}/3")
        
        # Threshold atual
        config_manager = components['config_manager']
        current_threshold = config_manager.get_threshold_config().threshold_parar
        st.sidebar.metric("Threshold Atual", f"{current_threshold:.3f}")
        
    except Exception as e:
        st.sidebar.error(f"Erro ao carregar informações: {str(e)}")

if __name__ == "__main__":
    main()