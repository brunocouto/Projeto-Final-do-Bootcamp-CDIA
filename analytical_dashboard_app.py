#!/usr/bin/env python3
"""
Dashboard Analítico - Manutenção Preditiva

Este arquivo serve como ponto de entrada para o dashboard analítico
do sistema de manutenção preditiva.

Para executar:
    streamlit run analytical_dashboard_app.py
"""

import sys
import os

# Adicionar src ao path para importações
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

# Importar e executar o dashboard
from dashboards.analytical_dashboard import main

if __name__ == "__main__":
    main()