# Guia de Testes - Sistema de Manutenção Preditiva SENAI

## 📋 Pré-requisitos

### 1. Verificar Python
```bash
python --version
# Deve retornar Python 3.8 ou superior
```

### 2. Verificar se está no diretório correto
```bash
cd "d:\Residencia IA\Projeto final - Copia - Kiro2"
pwd
```

## 🚀 Configuração Inicial

### 1. Ativar o Ambiente Virtual

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.venv\Scripts\activate.bat
```

**Verificar se ativou corretamente:**
- O prompt deve mostrar `(.venv)` no início

### 2. Verificar Dependências
```bash
pip list
# Verificar se streamlit, pandas, scikit-learn, plotly estão instalados
```

**Se necessário, instalar dependências:**
```bash
pip install -r requirements.txt
```

### 3. Verificar Dados
**Confirmar que os arquivos CSV estão presentes:**
- `bootcamp_train.csv` ✅
- `bootcamp_test.csv` ✅

## 🎯 Testes dos Dashboards

### Dashboard Operacional

#### 1. Executar o Dashboard
```bash
streamlit run dashboard_app.py
```

#### 2. Acessar no Navegador
- URL: `http://localhost:8501`
- O dashboard deve carregar automaticamente

#### 3. Testes a Realizar

**📊 Seção: Visão Geral**
- [ ] Verificar se os KPIs são exibidos (Total de Equipamentos, Alertas Ativos, etc.)
- [ ] Confirmar se os números fazem sentido
- [ ] Testar atualização clicando no botão "Atualizar Dados"

**📈 Seção: Distribuição de Status**
- [ ] Verificar gráfico de pizza com status dos equipamentos
- [ ] Confirmar cores diferentes para cada status
- [ ] Testar interatividade (hover sobre fatias)

**🔍 Seção: Top Equipamentos Críticos**
- [ ] Verificar lista dos equipamentos com maior risco
- [ ] Confirmar ordenação por probabilidade de falha
- [ ] Testar diferentes números de equipamentos (slider)

**📋 Seção: Análise de Correlações**
- [ ] Verificar matriz de correlação
- [ ] Testar seleção de diferentes variáveis
- [ ] Confirmar que cores representam correlações

**💾 Seção: Exportação**
- [ ] Testar download de relatório CSV
- [ ] Verificar se arquivo é baixado corretamente
- [ ] Confirmar conteúdo do arquivo exportado

### Dashboard Analítico

#### 1. Executar o Dashboard
```bash
streamlit run analytical_dashboard_app.py
```

#### 2. Acessar no Navegador
- URL: `http://localhost:8502` (porta diferente ao executar simultaneamente)
- O dashboard deve carregar automaticamente

#### 3. Testes a Realizar

**📊 Seção: Qualidade dos Dados**
- [ ] Verificar estatísticas descritivas
- [ ] Confirmar detecção de valores ausentes
- [ ] Testar visualização de outliers
- [ ] Verificar distribuições das variáveis

**🤖 Seção: Comparação de Modelos**
- [ ] Verificar métricas de performance (Accuracy, Precision, Recall, F1)
- [ ] Confirmar que Recall ≥ 0.85 para todos os modelos
- [ ] Testar visualização de matriz de confusão
- [ ] Verificar curvas ROC

**⚙️ Seção: Ajuste de Threshold**
- [ ] Testar slider de threshold (0.1 a 0.9)
- [ ] Verificar atualização automática das métricas
- [ ] Confirmar impacto nos custos de FP/FN
- [ ] Testar diferentes custos de falsos positivos/negativos

**🔍 Seção: Interpretabilidade**
- [ ] Verificar importância das features
- [ ] Testar diferentes modelos
- [ ] Confirmar ranking de variáveis mais importantes
- [ ] Verificar gráficos de feature importance

**💰 Seção: Simulador de Custos**
- [ ] Testar diferentes cenários de custo
- [ ] Verificar cálculo de economia potencial
- [ ] Confirmar simulação de políticas de manutenção
- [ ] Testar impacto de diferentes thresholds nos custos

## 🧪 Testes de Funcionalidades Específicas

### Teste 1: Carregamento de Dados
```python
# Execute no terminal Python
python -c "
from src.data.database_manager import DatabaseManager
db = DatabaseManager()
print('Dados carregados:', db.get_data_summary())
"
```

### Teste 2: Treinamento de Modelos
```python
# Execute no terminal Python
python -c "
from src.ml.pipeline import MLPipeline
from src.data.database_manager import DatabaseManager
db = DatabaseManager()
ml = MLPipeline(db)
results = ml.train_all_models()
print('Modelos treinados:', list(results.keys()))
"
```

### Teste 3: Configurações
```python
# Execute no terminal Python
python -c "
from src.config.settings import ConfigManager
config = ConfigManager()
print('Configurações:', config.get_all_settings())
"
```

## 🐛 Solução de Problemas

### Problema: Dashboard não carrega
**Soluções:**
1. Verificar se o ambiente virtual está ativo
2. Reinstalar dependências: `pip install -r requirements.txt`
3. Verificar se a porta não está em uso
4. Tentar porta diferente: `streamlit run dashboard_app.py --server.port 8503`

### Problema: HTML renderizado como texto no dashboard de apresentação
**Soluções:**
1. Garanta que está usando a versão atualizada de `presentation_dashboard.py`
2. A correção aplica `dedent` e remove recuos de 4+ espaços no início de linhas que começam com tags HTML, evitando interpretação de bloco de código
3. Evite inserir Markdown com recuo de 4+ espaços não intencional
4. Limpe o cache e recarregue o navegador

### Problema: Erro de importação ("ModuleNotFoundError" ou "ImportError")
**Soluções:**
1. Verificar se está no diretório correto
2. Adicionar ao PYTHONPATH: `set PYTHONPATH=%PYTHONPATH%;.`
3. Verificar se `__init__.py` existem nas pastas
4. ✅ **Correção Aplicada**: O sistema agora possui tratamento automático para problemas de importação
   - O arquivo `dashboard_app.py` foi atualizado com importação alternativa
   - Em caso de erro, tenta automaticamente um caminho de importação diferente
   - Isso resolve a maioria dos problemas de "cannot import name 'main'"

### Problema: Dados não carregam
**Soluções:**
1. Verificar se arquivos CSV estão na raiz do projeto
2. Confirmar nomes dos arquivos: `bootcamp_train.csv` e `bootcamp_test.csv`
3. Verificar permissões de leitura dos arquivos

### Problema: Modelos não treinam
**Soluções:**
1. Verificar se há dados suficientes
2. Confirmar se colunas necessárias existem
3. Verificar logs de erro no terminal

## ✅ Checklist de Testes Completos

### Configuração
- [ ] Ambiente virtual ativado
- [ ] Dependências instaladas
- [ ] Dados CSV presentes
- [ ] Diretório correto

### Dashboard Operacional
- [ ] Carrega sem erros
- [ ] KPIs exibidos corretamente
- [ ] Gráficos interativos funcionam
- [ ] Exportação funciona
- [ ] Atualização de dados funciona

### Dashboard Analítico
- [ ] Carrega sem erros
- [ ] Qualidade de dados exibida
- [ ] Comparação de modelos funciona
- [ ] Ajuste de threshold responsivo
- [ ] Interpretabilidade exibida
- [ ] Simulador de custos funciona

### Funcionalidades Core
- [ ] Carregamento de dados
- [ ] Treinamento de modelos
- [ ] Configurações acessíveis
- [ ] Feature engineering
- [ ] Predições funcionam

## 📝 Relatório de Testes

**Após completar os testes, documente:**

1. **Funcionalidades Testadas:** ✅/❌
2. **Problemas Encontrados:** Descrever
3. **Performance:** Tempo de carregamento
4. **Usabilidade:** Facilidade de uso
5. **Sugestões:** Melhorias possíveis

## 🎯 Próximos Passos

Após completar todos os testes:
1. Documentar resultados
2. Reportar bugs encontrados
3. Sugerir melhorias
4. Testar em diferentes navegadores
5. Validar com dados reais

---

**📞 Suporte:** Se encontrar problemas, verifique os logs no terminal onde executou o Streamlit.