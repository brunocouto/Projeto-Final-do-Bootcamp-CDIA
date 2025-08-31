# Sistema de Manutenção Preditiva SENAI

MVP (Produto Mínimo Viável) de manutenção preditiva desenvolvido para o projeto final do Bootcamp de Ciência de Dados e IA do SENAI.

## Descrição

Sistema inteligente para predição de falhas em máquinas industriais utilizando dados de sensores IoT. O sistema classifica o risco de falha em categorias (OK/Monitorar/Inspecionar/Parar) e identifica tipos específicos de defeitos.

### Características Principais

- **100% Python**: Implementação completa em Python
- **Banco em Memória**: Utiliza Pandas DataFrames para máxima performance
- **Dashboards Interativos**: Streamlit + Plotly para visualizações
- **API REST**: Flask para integração com outros sistemas
- **Modelos ML**: Regressão Logística, Random Forest, Gradient Boosting
- **Foco em Recall**: Prioriza detecção de falhas (Recall ≥ 0.85)

## Estrutura do Projeto

```
├── src/
│   ├── data/           # Gerenciamento de dados em memória
│   ├── ml/             # Pipeline de machine learning
│   ├── dashboards/     # Dashboards Streamlit
│   ├── api/            # API Flask
│   └── config/         # Configurações e parâmetros
├── data/               # Dados CSV de entrada (seed)
├── tests/              # Testes unitários e integração
├── notebooks/          # Análises exploratórias
├── requirements.txt    # Dependências Python
└── README.md          # Este arquivo
```

## Instalação

### Pré-requisitos

- Python 3.8 ou superior
- pip (gerenciador de pacotes Python)

### Passos de Instalação

1. **Clone ou baixe o projeto**
   ```bash
   # Se usando git
   git clone <url-do-repositorio>
   cd manutencao-preditiva-senai
   ```

2. **Crie um ambiente virtual (recomendado)**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Instale as dependências**
   ```bash
   pip install -r requirements.txt
   ```

4. **Coloque os dados CSV na pasta data/**
   - Copie os arquivos CSV fornecidos para a pasta `data/`
   - Os arquivos devem seguir o formato especificado no projeto

## Uso Completo da Aplicação

### Passo 1: Preparação dos Dados

1. **Coloque os arquivos CSV na pasta raiz do projeto:**
   - `bootcamp_train.csv` - Dados de treinamento
   - `bootcamp_test.csv` - Dados de teste
   
2. **Verifique se os arquivos estão no formato correto:**
   - Colunas obrigatórias: temperatura_ar, temperatura_processo, umidade_relativa, velocidade_rotacional, torque, desgaste_da_ferramenta
   - Para dados de treino: coluna 'falha' (0/1)

### Passo 2: Executar os Dashboards

#### Dashboard Operacional (Sala de Controle)
```bash
streamlit run dashboard_app.py
```
Acesse: http://localhost:8501 (porta padrão)

**Funcionalidades disponíveis:**
- 📊 **KPIs em Tempo Real**: Total de itens, distribuição por status (OK/Monitorar/Inspecionar/Parar)
- 🎯 **Priorização**: Lista das máquinas com maior risco de falha
- 📈 **Análises Operacionais**: Correlações entre variáveis e status de risco
- 📋 **Exportação**: Download de predições em formato CSV
- ⚙️ **Configurações**: Ajuste de thresholds e parâmetros em tempo real

#### Dashboard Analítico (Qualidade & Modelo)
```bash
streamlit run analytical_dashboard_app.py
```
Se estiver executando os dois dashboards simultaneamente, use uma porta diferente, por exemplo: `streamlit run analytical_dashboard_app.py --server.port 8502` e acesse http://localhost:8502.

**Funcionalidades disponíveis:**
- 🔍 **Qualidade dos Dados**: Análise de valores ausentes, distribuições, estatísticas
- 🤖 **Comparação de Modelos**: Performance de Regressão Logística, Random Forest e Gradient Boosting
- 🎛️ **Ajuste de Threshold**: Slider interativo com métricas em tempo real
- 🧠 **Interpretabilidade**: Importância de features e análise de coeficientes
- 💰 **Simulador de Custos**: Análise de trade-offs entre falsos positivos e falsos negativos

### Passo 3: Usar a API (Quando Implementada)

```bash
# Iniciar API Flask
python src/api/app.py
```

**Nota**: A API Flask ainda não foi implementada. Consulte a seção "Status de Implementação" abaixo.

### Passo 4: Navegação nos Dashboards

#### No Dashboard Operacional:
1. **Página Principal**: Visualize KPIs e status geral
2. **Análise de Risco**: Identifique máquinas críticas
3. **Correlações**: Analise relações entre variáveis
4. **Configurações**: Ajuste thresholds conforme necessário
5. **Exportar**: Baixe relatórios em CSV

#### No Dashboard Analítico:
1. **Qualidade dos Dados**: Verifique integridade dos dados
2. **Modelos**: Compare performance dos algoritmos
3. **Threshold Tuning**: Otimize ponto de corte
4. **Feature Importance**: Entenda quais variáveis são mais importantes
5. **Simulação de Custos**: Analise impacto financeiro das decisões

### Exemplo de Uso da API (Futuro):

```python
import requests

# Dados de exemplo
data = {
    "temperatura_ar": 25.0,
    "temperatura_processo": 85.0,
    "umidade_relativa": 60.0,
    "velocidade_rotacional": 1500,
    "torque": 45.2,
    "desgaste_da_ferramenta": 120
}

# Fazer predição
response = requests.post('http://localhost:5000/predict', json=data)
result = response.json()
print(result)
```

## Status de Implementação

### ✅ Componentes Implementados

- **✅ Gerenciamento de Dados**: `DatabaseManager` com carregamento de CSVs e validação
- **✅ Feature Engineering**: Cálculo de variáveis derivadas (delta_temp, carga_mecanica)
- **✅ Views de Dados**: Views especializadas para dashboards
- **✅ Pipeline ML**: Classe base `MLPipeline` para gerenciamento de modelos
- **✅ Modelos ML**: Regressão Logística, Random Forest, Gradient Boosting
- **✅ Configuração**: `ConfigManager` para gestão centralizada de parâmetros
- **✅ Dashboard Operacional**: Interface completa para sala de controle
- **✅ Dashboard Analítico**: Interface para análise de qualidade e modelos
- **✅ Ajuste de Threshold**: Ferramenta interativa com métricas em tempo real
- **✅ Interpretabilidade**: Análise de importância de features
- **✅ Simulador de Custos**: Análise de trade-offs FP/FN

### ⏳ Componentes Pendentes

- **⏳ API Flask**: Endpoints de inferência (`/predict`, `/health`, `/model/info`)
- **⏳ Aplicação Principal**: Script `main.py` para integração completa
- **⏳ Testes**: Testes unitários e de integração

### 🚀 Como Usar Agora

**Para usar o sistema atualmente implementado:**
1. Execute o Dashboard Operacional para monitoramento em tempo real
2. Execute o Dashboard Analítico para análise de modelos e qualidade
3. Use as ferramentas de configuração para ajustar thresholds
4. Exporte relatórios através do dashboard operacional

## Configuração

### Thresholds de Classificação

O sistema utiliza os seguintes thresholds padrão:

- **Parar**: Probabilidade ≥ 0.60
- **Inspecionar**: Probabilidade 0.50-0.59
- **Monitorar**: Probabilidade 0.40-0.49
- **OK**: Probabilidade < 0.40

Estes valores podem ser ajustados através dos dashboards ou da configuração.

### Custos de Falsos Positivos/Negativos

- **Custo FP (Falso Positivo)**: 100.0
- **Custo FN (Falso Negativo)**: 1000.0

## Dados de Entrada

### Formato dos CSVs

Os dados devem conter as seguintes colunas:

- `id`: Identificador único da máquina
- `id_produto`: Identificador do produto/família
- `tipo`: Tipo/categoria da máquina
- `temperatura_ar`: Temperatura ambiente (°C)
- `temperatura_processo`: Temperatura do processo (°C)
- `umidade_relativa`: Umidade relativa (%)
- `velocidade_rotacional`: Velocidade de rotação (RPM)
- `torque`: Torque aplicado (Nm)
- `desgaste_da_ferramenta`: Desgaste da ferramenta (ciclos)
- `falha`: Indicador de falha (0/1) - para treino
- `falha_A`, `falha_B`, etc.: Tipos específicos de falha (0/1) - opcional

### Variáveis Derivadas

O sistema calcula automaticamente:

- `delta_temp = temperatura_processo - temperatura_ar`
- `carga_mecanica = torque × velocidade_rotacional`

## Métricas e Avaliação

### Métricas Prioritárias

- **Recall**: ≥ 0.85 (meta principal)
- **F1-Score**: Balanceamento entre Precision e Recall
- **AUC-ROC**: Capacidade de discriminação
- **AUC-PR**: Performance em dados desbalanceados

### Validação

- Holdout estratificado (70% treino, 15% validação, 15% teste)
- Validação cruzada 5-fold para seleção de modelo
- Validação temporal quando aplicável

## Troubleshooting

### Problemas Comuns

1. **Erro de memória**
   - Reduza o tamanho dos dados ou use amostragem
   - Verifique se há vazamentos de memória

2. **Modelos não convergem**
   - Verifique qualidade dos dados
   - Ajuste hiperparâmetros
   - Considere normalização adicional

3. **Dashboard não carrega**
   - Verifique se os dados estão na pasta correta
   - Confirme se todas as dependências estão instaladas
   - Verifique logs de erro no terminal

4. **API retorna erro 500**
   - Verifique se o modelo foi treinado
   - Confirme formato dos dados de entrada
   - Consulte logs da aplicação

5. **HTML renderizado como texto (tags aparecendo literalmente)**
   - Certifique-se de estar executando a versão atual do `presentation_dashboard.py`
   - Foi aplicada uma normalização em `st.markdown` para remover indentação comum e recuos de 4+ espaços no início de linhas que começam com tags HTML, evitando que o Markdown interprete como bloco de código
   - Limpe o cache do navegador e recarregue a página
   - Evite recuos de 4+ espaços no início de linhas quando escrever Markdown puro

### Logs

Os logs do sistema são exibidos no terminal. Para debug detalhado, execute:

```bash
# Com logs detalhados
python src/main.py --mode train --verbose
```

## Desenvolvimento

### Executar Testes

```bash
# Todos os testes
pytest

# Apenas testes unitários
pytest tests/unit/

# Com cobertura
pytest --cov=src tests/
```

### Estrutura de Desenvolvimento

- **src/data/**: Classes para gerenciamento de dados
- **src/ml/**: Pipeline de ML e modelos
- **src/dashboards/**: Interfaces Streamlit
- **src/api/**: Endpoints Flask
- **src/config/**: Configurações e parâmetros

## Entrega SENAI

### Arquivos de Submissão

O sistema gera automaticamente arquivos CSV no formato requerido:

- `id, prob_falha` (classificação binária)
- `id, prob_falha_A, prob_falha_B, ...` (multirrótulo)

### Critérios de Avaliação

- ✅ Repositório organizado com código Python documentado
- ✅ Pipeline reprodutível de treino/validação/teste
- ✅ API para visualização de métricas e predições
- ✅ Instruções claras de execução
- ✅ Tratamento adequado de desbalanceamento
- ✅ Métricas apropriadas para o problema

## Arquivos de Documentação

### Documentos Criados

- **`README.md`**: Instruções completas de uso (este arquivo)
- **`IMPLEMENTACAO_DETALHADA.md`**: Documentação técnica detalhada
  - Arquitetura e escolhas de design
  - Funcionalidades implementadas
  - Explicação dos dashboards
  - Padrões de código utilizados
- **`ProjetoFinal/tasks.md`**: Lista de tarefas com status atualizado
- **`ProjetoFinal/design.md`**: Especificação da arquitetura
- **`ProjetoFinal/requirements.md`**: Requisitos do sistema

### Para Apresentação

**Consulte o arquivo `IMPLEMENTACAO_DETALHADA.md` para:**
- Entender as escolhas de design e arquitetura
- Conhecer todas as funcionalidades implementadas
- Saber como cada dashboard funciona
- Compreender os padrões de código utilizados
- Ver métricas de performance e benchmarks

## Próximos Passos

### Componentes Pendentes (Para Futuras Versões)

1. **API Flask de Inferência**
   - Endpoints `/predict`, `/health`, `/model/info`
   - Integração com sistemas externos

2. **Aplicação Principal Integradora**
   - Script `main.py` para inicialização completa
   - Pipeline reprodutível automatizado

3. **Testes Automatizados**
   - Testes unitários e de integração
   - Validação de métricas de performance

### Como Contribuir

1. Implemente os componentes pendentes
2. Adicione novos modelos ML seguindo a interface `MLPipeline`
3. Crie novas views de dados especializadas
4. Expanda os dashboards com novas funcionalidades

## Tecnologias Utilizadas

- **Python 3.8+**
- **Pandas & NumPy**: Processamento de dados
- **scikit-learn**: Machine learning
- **Streamlit**: Dashboards interativos
- **Plotly**: Visualizações
- **Flask**: API REST
- **pytest**: Testes

## Contato e Suporte

Para dúvidas sobre o projeto, consulte:

1. Documentação inline no código
2. Comentários nos notebooks de análise
3. Issues do repositório (se aplicável)
4. Documentação do SENAI sobre o projeto

---

**Desenvolvido para o Bootcamp de Ciência de Dados e IA - SENAI**