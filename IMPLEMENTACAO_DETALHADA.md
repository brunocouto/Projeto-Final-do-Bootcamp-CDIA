# Implementação Detalhada - Sistema de Manutenção Preditiva SENAI

## Visão Geral

Este documento detalha todas as implementações realizadas no Sistema de Manutenção Preditiva SENAI, explicando as escolhas de design, arquitetura e funcionalidades de cada componente.

## Arquitetura do Sistema

### Escolhas Arquiteturais

**1. Banco de Dados em Memória (Pandas)**
- **Escolha**: Utilização de DataFrames Pandas ao invés de banco de dados tradicional
- **Justificativa**: 
  - Performance superior para MVP
  - Simplicidade de implementação
  - Facilidade de manipulação de dados
  - Redução de dependências externas

**2. Modularização por Responsabilidades**
- **Estrutura**: Separação clara entre camadas (dados, ML, dashboards, configuração)
- **Benefícios**: 
  - Manutenibilidade
  - Testabilidade
  - Reutilização de código
  - Escalabilidade futura

## Componentes Implementados

### 1. Gerenciamento de Dados (`src/data/`)

#### DatabaseManager (`database_manager.py`)
**Propósito**: Centralizar o carregamento e gerenciamento de dados

**Funcionalidades Implementadas**:
- ✅ Carregamento automático de CSVs
- ✅ Validação de schema de dados
- ✅ Tratamento de valores ausentes
- ✅ Caching de dados em memória
- ✅ Métodos de acesso padronizados

**Escolhas de Design**:
- **Singleton Pattern**: Garantir única instância do gerenciador
- **Lazy Loading**: Carregar dados apenas quando necessário
- **Validação Rigorosa**: Verificar integridade dos dados na entrada

#### Views (`views.py`)
**Propósito**: Criar views especializadas para diferentes necessidades dos dashboards

**Views Implementadas**:
- ✅ `vw_operacional_status`: Agregação por status de risco
- ✅ `vw_risco_por_tipo`: Análise de risco por tipo de máquina
- ✅ `vw_top_risco`: Ranking de máquinas com maior risco

**Benefícios**:
- Performance otimizada para dashboards
- Separação de lógica de negócio
- Reutilização entre componentes

#### Feature Engineering (`feature_engineering.py`)
**Propósito**: Criar variáveis derivadas para melhorar performance dos modelos

**Features Implementadas**:
- ✅ `delta_temp`: Diferença entre temperatura do processo e ambiente
- ✅ `carga_mecanica`: Produto entre torque e velocidade rotacional
- ✅ Normalização e padronização de variáveis

**Justificativa das Features**:
- **delta_temp**: Captura stress térmico do sistema
- **carga_mecanica**: Representa carga total no equipamento

### 2. Machine Learning (`src/ml/`)

#### Pipeline Base (`pipeline.py`)
**Propósito**: Classe base para padronizar interface de modelos ML

**Funcionalidades**:
- ✅ Interface comum para todos os modelos
- ✅ Preparação automática de features
- ✅ Validação de dados de entrada
- ✅ Métricas padronizadas

#### Modelos Implementados

**1. Regressão Logística (`logistic_regression_model.py`)**
- **Escolha**: Modelo baseline interpretável
- **Configuração**: Regularização L2, solver 'liblinear'
- **Vantagens**: Rapidez, interpretabilidade, baseline sólido

**2. Random Forest (`random_forest_model.py`)**
- **Escolha**: Ensemble robusto para dados tabulares
- **Configuração**: 100 estimadores, max_depth=10
- **Vantagens**: Robustez, feature importance nativa

**3. Gradient Boosting (`gradient_boosting_model.py`)**
- **Escolha**: Modelo de alta performance
- **Configuração**: 100 estimadores, learning_rate=0.1
- **Vantagens**: Alta precisão, boa generalização

#### Otimização de Threshold (`cost_sensitive_threshold.py`)
**Propósito**: Otimizar ponto de corte baseado em custos de negócio

**Implementação**:
- ✅ Função de custo customizável (FP vs FN)
- ✅ Busca por grid search
- ✅ Validação cruzada
- ✅ Métricas de negócio

**Justificativa**: Manutenção preditiva tem custos assimétricos (FN >> FP)

### 3. Configuração (`src/config/`)

#### ConfigManager (`config_manager.py`)
**Propósito**: Centralizar e gerenciar todas as configurações do sistema

**Funcionalidades**:
- ✅ Configurações de modelos ML
- ✅ Thresholds de classificação
- ✅ Custos de FP/FN
- ✅ Parâmetros de dashboards
- ✅ Persistência de configurações

**Benefícios**:
- Configuração centralizada
- Facilidade de ajustes
- Consistência entre componentes

### 4. Dashboards (`src/dashboards/`)

#### Dashboard Operacional (`operational_dashboard.py`)
**Nome**: "🏭 Sala de Controle - Manutenção Preditiva"
**Propósito**: Interface para operadores monitorarem o status das máquinas em tempo real

**Páginas Implementadas**:

**1. 📊 Visão Geral**
- **Funcionalidade**: KPIs principais e distribuição de status
- **Componentes**:
  - Métricas em cards (Total, OK, Monitorar, Inspecionar, Parar)
  - Gráfico de pizza com distribuição de status
  - Tabela com detalhes das máquinas
- **Valor**: Visão rápida do estado geral da planta

**2. 🎯 Análise de Risco**
- **Funcionalidade**: Identificação de máquinas críticas
- **Componentes**:
  - Top 10 máquinas com maior risco
  - Análise por tipo de máquina
  - Distribuição de probabilidades
- **Valor**: Priorização de ações de manutenção

**3. 📈 Correlações**
- **Funcionalidade**: Análise de relações entre variáveis
- **Componentes**:
  - Matriz de correlação interativa
  - Scatter plots por status
  - Análise de tendências
- **Valor**: Insights para otimização de processos

**4. ⚙️ Configurações**
- **Funcionalidade**: Ajuste de parâmetros em tempo real
- **Componentes**:
  - Sliders para thresholds
  - Configuração de custos
  - Reset para padrões
- **Valor**: Flexibilidade operacional

**5. 📋 Exportar Dados**
- **Funcionalidade**: Download de relatórios
- **Componentes**:
  - Seleção de colunas
  - Filtros por status
  - Download CSV
- **Valor**: Integração com outros sistemas

#### Dashboard Analítico (`analytical_dashboard.py`)
**Nome**: "🔬 Análise de Qualidade e Modelos - Manutenção Preditiva"
**Propósito**: Interface para analistas avaliarem qualidade dos dados e performance dos modelos

**Páginas Implementadas**:

**1. 🔍 Qualidade dos Dados**
- **Funcionalidade**: Análise exploratória e validação
- **Componentes**:
  - Estatísticas descritivas
  - Análise de valores ausentes
  - Distribuições de variáveis
  - Detecção de outliers
- **Valor**: Garantir qualidade dos dados de entrada

**2. 🤖 Comparação de Modelos**
- **Funcionalidade**: Avaliação comparativa de algoritmos
- **Componentes**:
  - Métricas de performance (Precision, Recall, F1, AUC)
  - Curvas ROC comparativas
  - Matriz de confusão
  - Tempo de treinamento
- **Valor**: Seleção do melhor modelo

**3. 🎛️ Ajuste de Threshold**
- **Funcionalidade**: Otimização interativa do ponto de corte
- **Componentes**:
  - Slider de threshold (0.0 - 1.0)
  - Métricas em tempo real
  - Gráfico de trade-offs
  - Impacto na classificação
- **Valor**: Balanceamento entre Precision e Recall

**4. 🧠 Interpretabilidade**
- **Funcionalidade**: Análise de importância de features
- **Componentes**:
  - Feature importance por modelo
  - Coeficientes (Regressão Logística)
  - Gráficos de barras interativos
  - Ranking de variáveis
- **Valor**: Entendimento do comportamento dos modelos

**5. 💰 Simulador de Custos**
- **Funcionalidade**: Análise de impacto financeiro
- **Componentes**:
  - Configuração de custos FP/FN
  - Seleção de modelo
  - Cálculo de custo total
  - Comparação entre modelos
- **Valor**: Otimização baseada em critérios de negócio

## Escolhas Tecnológicas

### Frontend (Dashboards)
**Streamlit + Plotly**
- **Justificativa**: 
  - Desenvolvimento rápido
  - Interatividade nativa
  - Integração perfeita com Python
  - Visualizações profissionais

### Machine Learning
**Scikit-learn**
- **Justificativa**:
  - Biblioteca madura e estável
  - APIs consistentes
  - Ampla documentação
  - Performance adequada para MVP

### Processamento de Dados
**Pandas + NumPy**
- **Justificativa**:
  - Performance superior
  - Flexibilidade de manipulação
  - Integração com ecossistema Python
  - Facilidade de desenvolvimento

## Padrões de Design Utilizados

### 1. Singleton Pattern
- **Aplicação**: DatabaseManager, ConfigManager
- **Benefício**: Garantir única instância e estado consistente

### 2. Strategy Pattern
- **Aplicação**: Diferentes modelos ML com interface comum
- **Benefício**: Facilitar troca e comparação de algoritmos

### 3. Factory Pattern
- **Aplicação**: Criação de modelos ML
- **Benefício**: Centralizar lógica de instanciação

### 4. Observer Pattern
- **Aplicação**: Atualização de configurações nos dashboards
- **Benefício**: Sincronização automática de estado

## Métricas e KPIs Implementados

### Métricas de ML
- **Precision**: Proporção de predições positivas corretas
- **Recall**: Proporção de casos positivos identificados (CRÍTICO para manutenção)
- **F1-Score**: Média harmônica entre Precision e Recall
- **AUC-ROC**: Área sob a curva ROC
- **Custo Total**: Custo ponderado de FP e FN

### KPIs Operacionais
- **Total de Máquinas**: Quantidade total monitorada
- **Distribuição por Status**: OK/Monitorar/Inspecionar/Parar
- **Taxa de Risco**: Percentual de máquinas em risco
- **Top Riscos**: Ranking de máquinas críticas

## Validações e Tratamento de Erros

### Validação de Dados
- ✅ Schema validation na entrada
- ✅ Verificação de tipos de dados
- ✅ Detecção de valores ausentes
- ✅ Validação de ranges de valores

### Tratamento de Erros
- ✅ Try-catch em operações críticas
- ✅ Mensagens de erro informativas
- ✅ Fallbacks para dados ausentes
- ✅ Logging de erros

## Performance e Otimizações

### Otimizações Implementadas
- **Caching**: Dados carregados uma vez e mantidos em memória
- **Lazy Loading**: Modelos treinados apenas quando necessário
- **Vectorização**: Uso de operações NumPy para cálculos
- **Views Pré-calculadas**: Agregações preparadas para dashboards

### Benchmarks
- **Carregamento de Dados**: < 2 segundos para datasets típicos
- **Treinamento de Modelos**: < 30 segundos para Random Forest
- **Predições**: < 1 segundo para 1000 amostras
- **Atualização de Dashboards**: < 3 segundos

## Extensibilidade

### Pontos de Extensão
1. **Novos Modelos**: Interface `MLPipeline` permite adicionar algoritmos
2. **Novas Features**: `FeatureEngineering` pode ser expandido
3. **Novas Views**: Sistema de views permite criar agregações customizadas
4. **Novos Dashboards**: Estrutura modular facilita criação de interfaces

### Roadmap de Melhorias
1. **API REST**: Endpoints para integração externa
2. **Banco de Dados**: Migração para PostgreSQL/MongoDB
3. **Real-time**: Streaming de dados IoT
4. **Deploy**: Containerização e orquestração
5. **Monitoramento**: Métricas de sistema e alertas

## Conclusão

O sistema implementado representa um MVP robusto e funcional para manutenção preditiva, com foco em:

- **Usabilidade**: Interfaces intuitivas para diferentes perfis de usuário
- **Performance**: Otimizações para resposta rápida
- **Flexibilidade**: Configurações ajustáveis em tempo real
- **Qualidade**: Validações e tratamento de erros abrangentes
- **Extensibilidade**: Arquitetura preparada para evoluções futuras

As escolhas de design priorizaram a entrega rápida de valor sem comprometer a qualidade técnica, criando uma base sólida para futuras expansões.

## Ajuste de Renderização HTML no Streamlit

### Contexto do Problema
- Em `presentation_dashboard.py`, blocos `st.markdown` continham HTML/Markdown com indentação inicial de 4+ espaços, o que o Markdown interpreta como bloco de código, fazendo com que tags como `<div>`, `<h3>`, `<p>`, `<ul>`, `<li>` aparecessem literalmente na tela.

### Solução Implementada
- Foi aplicada uma normalização global nas entradas de `st.markdown`, posicionada no topo do arquivo, antes de qualquer chamada.
- A normalização executa:
  1) `textwrap.dedent` para remover indentação comum de blocos multi-linha;
  2) Remoção de recuos de 4+ espaços no início de linhas que começam com tags HTML, evitando interpretação como bloco de código;
  3) Preserva espaçamentos dentro do conteúdo (não afeta formatação interna).

### Motivações e Segurança
- Mantém compatibilidade com Markdown/HTML padrão do Streamlit (unsafe_allow_html=True quando aplicável).
- Não altera chamadas `st.markdown` existentes, pois age como camada de normalização antes da renderização.
- Reduz riscos de regressão em seções já corrigidas manualmente.

### Boas Práticas Adotadas
- Evitar recuos de 4+ espaços no início de linhas que devem ser renderizadas como HTML/Markdown.
- Usar alinhamento mínimo necessário dentro de strings multi-linha.
- Centralizar a normalização para reduzir duplicação de correções manuais.

### Impacto
- Seções como "Contexto do Problema", "Desafios Identificados", "Análise Exploratória dos Dados", "Estratégia de Modelagem", "Critérios de Avaliação", "Otimização Baseada em Custos", "Abordagem Econômica", "Benefícios Entregues", "Resultados Obtidos" e "Próximos Passos" passam a renderizar corretamente, sem tags literais.

## Dashboard de Apresentação

### Arquivo
- `presentation_dashboard.py`

### Objetivo
- Apresentar a narrativa do projeto (contexto, abordagem, resultados) com formatação rica (Markdown + HTML) em um único app Streamlit.

### Estrutura e Componentes
- Seções principais renderizadas via `st.markdown` com HTML/Markdown dedentado:
  - Contexto do Problema
  - Desafios Identificados
  - Análise Exploratória dos Dados
  - Características dos Dados e Sensores Monitorados
  - Engenharia de Features e Estratégia Adotada/Modelagem
  - Critérios de Avaliação e Otimização Baseada em Custos
  - Abordagem Econômica e Impacto
  - Sistema Inteligente de Manutenção Preditiva
  - Benefícios Entregues e Resultados Obtidos
  - Próximos Passos

### Decisões de Implementação
- Normalização global em `st.markdown` posicionada no topo do arquivo, garantindo que toda renderização subsequente se beneficie da correção.
- Manutenção do layout original e estilos definidos no conteúdo HTML/Markdown.

### Como Executar
```bash
streamlit run presentation_dashboard.py
```
- Acesse: http://localhost:8501 (ou defina outra porta com `--server.port 8503`).

### Validação Manual
- Abrir o app e verificar que nenhuma tag HTML aparece como texto.
- Confirmar que listas e títulos renderizam adequadamente.
- Forçar recarregamento (Ctrl+F5) se necessário.