# Apresentação e Dicionário de Dados

Este documento explica, em linguagem simples, para que serve cada dado do projeto, de onde esses dados vêm, o que significam as variáveis criadas no código e o motivo de valores como 1000, 400 e 300 aparecerem nos gráficos. Também descreve o uso de blocos <div> (HTML) dentro do dashboard para apresentação.

## 1) De onde vêm os dados
- Arquivos CSV do bootcamp: quando presentes na raiz do projeto, os dados reais são carregados dos arquivos:
  - bootcamp_train.csv (treino)
  - bootcamp_test.csv (teste)
- Carregamento: feito pelo gerenciador de dados do sistema (classe DatabaseManager), que lê os CSVs e organiza em tabelas em memória.
- Caso não haja CSV: o dashboard de apresentação gera dados simulados (amostras sintéticas) apenas para demonstração visual. Por isso, em modo demo você verá valores arredondados e números “bonitos” (ex.: 42K registros, 8 variáveis, 5 tipos) para ilustrar a narrativa.

Resumo prático:
- Com CSVs presentes: tudo reflete seus dados de verdade (quantidades, distribuições, métricas). 
- Sem CSVs: o dashboard usa dados simulados para que você consiga navegar e entender a solução.

## 2) Dicionário de dados (colunas originais)
As colunas esperadas nos CSVs reais (nomes em português):
- id: identificador único da máquina/item.
- id_produto: identificador do produto/família.
- tipo: tipo/categoria da máquina.
- temperatura_ar: temperatura ambiente (°C).
- temperatura_processo: temperatura do processo (°C).
- umidade_relativa: umidade relativa do ar (%).
- velocidade_rotacional: rotações por minuto (RPM).
- torque: torque aplicado (Newton·metro, Nm).
- desgaste_da_ferramenta: desgaste/tempo de uso (ciclos ou minutos, conforme a origem do dado).
- falha: rótulo binário 0/1 indicando se houve falha (usado para treino).
- falha_A, falha_B, … (opcional): rótulos binários para tipos específicos de falha.

Observação sobre dados simulados (modo apresentação):
- Quando não há CSV, são geradas colunas equivalentes em inglês e com unidades típicas de um dataset de manutenção preditiva (por exemplo: Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min], Machine failure, e as classes TWF/HDF/PWF/OSF/RNF). Isso é apenas para a demonstração ficar completa quando não existem dados reais.

## 3) Rótulos de falha (classes)
- falha (0/1) ou Machine failure (0/1): indicador principal de falha.
- Em modo apresentação podem aparecer as classes abaixo para fins educativos:
  - TWF (Tool Wear Failure): falha por desgaste da ferramenta.
  - HDF (Heat Dissipation Failure): falha por dissipação de calor inadequada.
  - PWF (Power Failure): falha de alimentação/energia.
  - OSF (Overstrain Failure): falha por sobre-esforço.
  - RNF (Random Failure): falha aleatória.

Essas classes são comuns em bases de demonstração de manutenção preditiva e servem para ilustrar diferentes causas.

## 4) Variáveis derivadas criadas pelo sistema (features)
O código cria automaticamente variáveis que ajudam o modelo a aprender melhor. Principais exemplos e por que elas existem:
- delta_temp = temperatura_processo − temperatura_ar
  - Para medir o gradiente térmico (stress por aquecimento). Quanto maior, maior a chance de desgaste/acúmulo de calor.
- carga_mecanica = torque × velocidade_rotacional
  - Uma proxy do esforço mecânico total: torque alto e RPM alto indicam maior carga no equipamento.
- razao_temp = temperatura_processo / temperatura_ar (com proteção para evitar divisão por zero)
  - Relação útil para normalizar o efeito do ambiente sobre o processo.
- intensidade_uso = (desgaste_da_ferramenta × velocidade_rotacional) / 1000
  - Por que “/1000”? É uma normalização de escala. O produto desgaste×RPM pode ficar muito grande; dividir por 1000 traz a variável para uma faixa numérica comparável às demais, ajudando visualizações e alguns modelos.
- stress_termico = delta_temp × (1 + umidade_relativa/100)
  - A umidade potencializa efeitos de temperatura; a combinação captura esse efeito.
- eficiencia_energetica = torque / velocidade_rotacional (com proteção para RPM=0)
  - Relação simples para entender consumo/entrega de força por rotação.

Também são criadas variáveis categóricas (discretizações) úteis para leitura por pessoas e, às vezes, por modelos:
- categoria_temp (Baixa, Normal, Alta, Crítica) com limites típicos (ex.: 0–50–100–150–∞ °C).
- categoria_velocidade (Baixa, Normal, Alta, Muito_Alta) com faixas de RPM (ex.: 0–1000–2000–3000–∞). Essas quebras (1000, 2000, 3000) são pontos de referência práticos para interpretar regimes de operação em muitos equipamentos.
- categoria_desgaste (Novo, Pouco_Usado, Usado, Muito_Usado) com faixas crescentes.

Em presença de timestamp, o sistema ainda extrai:
- hora, dia_semana, mes, turno (Manhã/Tarde/Noite) e versões senóide/cosseno para capturar periodicidades (ciclicidade diária/semanal).

## 5) Por que aparecem os valores 1000, 400 e 300?
Esses valores aparecem no gráfico “Comparação de Custos por Hora” do dashboard de apresentação e representam custos estimados (em R$) por hora de parada em três estratégias de manutenção:
- Manutenção Corretiva: R$ 1000/h
- Manutenção Preventiva: R$ 400/h
- Manutenção Preditiva: R$ 300/h

Importante:
- São parâmetros de demonstração (didáticos), para comparar ordens de grandeza entre estratégias.
- Você pode ajustar esses números no código do dashboard de apresentação caso queira refletir sua realidade.

Outros 1000 relevantes no projeto:
- Custo de Falso Negativo (FN) padrão = 1000.0 (usado no simulador de custos e no ajuste de threshold). Esse valor reforça que perder uma falha real costuma ser muito mais caro do que gerar um alarme desnecessário.

## 6) Como interpretar os números “42K, 8, 5” mostrados no dataset
- Registros: 42K — número de linhas (amostras). Em modo apresentação, é ilustrativo.
- Variáveis: 8 — quantidade de atributos principais dos sensores.
- Tipos: 5 — número de classes/estados exemplificados na visão (por exemplo, tipos de falha ou status). 
Quando você usar seus CSVs reais, essas contagens passam a refletir seus dados de verdade.

## 7) Uso de <div> (HTML) no dashboard
- O dashboard usa st.markdown com unsafe_allow_html=True para permitir HTML básico (ex.: <div>, <h3>, <ul>). Esses <div> servem somente para estilização (caixas, cards, destaques), não são “componentes web” independentes.
- Existe uma normalização de texto no código para evitar que indentação de 4+ espaços faça o Streamlit interpretar as tags como bloco de código. É por isso que os <div> agora renderizam como caixas/estilos ao invés de aparecerem como texto literal.

## 8) Onde alterar valores/categorias (para sua realidade)
- Custos (1000, 400, 300): ajuste no dashboard de apresentação (gráfico de comparação de custos por hora).
- Custos de negócio (FP/FN): ajuste nas configurações/parametrizações do projeto.
- Quebras de categorias (ex.: 1000/2000/3000 RPM): ajuste nas discretizações de velocidade.
- Fórmulas de features: ajuste na etapa de engenharia de atributos.

## 9) Conclusão
- Os dados vêm dos seus CSVs; na falta deles, o sistema entra em modo demonstração com dados sintéticos.
- Cada variável tem um papel concreto ligado a fenômenos físicos (temperatura, carga, desgaste, umidade, rotação), e as features derivadas ampliam a capacidade preditiva do modelo.
- Os números 1000, 400 e 300 no gráfico são parâmetros didáticos para comparar estratégias de manutenção; podem (e devem) ser personalizados para o seu contexto.

Se quiser, posso personalizar este documento para o seu dataset específico (com suas faixas reais, unidades e custos).