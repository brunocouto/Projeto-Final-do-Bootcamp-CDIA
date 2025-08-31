"""Aplicação Principal do Dashboard de Manutenção Preditiva

Este arquivo serve como ponto de entrada para executar o dashboard operacional
do sistema de manutenção preditiva.

Para executar:
    streamlit run dashboard_app.py
"""

import sys
import os

# Adicionar o diretório src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from dashboards.operational_dashboard import main
except ImportError as e:
    print(f"Erro de importação: {e}")
    print("Tentando importação alternativa...")
    
    # Importação alternativa direta
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'dashboards'))
    from operational_dashboard import main

if __name__ == "__main__":
    main()