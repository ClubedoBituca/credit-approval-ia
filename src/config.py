"""Configurações centrais do projeto.

Concentra constantes (caminhos, nomes de colunas, tipos de atributos e
hiperparâmetros gerais) para que o notebook e os demais módulos compartilhem a
mesma fonte de verdade. Alterar parâmetros de experimento aqui propaga para
todo o pipeline.
"""

from __future__ import annotations

from pathlib import Path

# Raiz do projeto (um nível acima da pasta ``src``).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Caminho do arquivo principal de dados (UCI Credit Approval).
DATA_PATH = PROJECT_ROOT / "credit+approval" / "crx.data"

# Nomes das colunas: o arquivo crx.data não possui cabeçalho. A coluna alvo
# original (A16) é renomeada para ``target``.
COLUMN_NAMES = [f"A{i}" for i in range(1, 16)] + ["target"]

# Coluna alvo.
TARGET_COLUMN = "target"

# Tipos de atributos conforme a documentação do dataset (crx.names).
CATEGORICAL_COLUMNS = ["A1", "A4", "A5", "A6", "A7", "A9", "A10", "A12", "A13"]
NUMERIC_COLUMNS = ["A2", "A3", "A8", "A11", "A14", "A15"]

# Atributos categóricos removidos para gerar a versão modificada do dataset.
# Configurável: basta alterar esta lista para testar outras remoções.
DROP_CATEGORICAL_COLUMNS = ["A1", "A4"]

# Reprodutibilidade e divisão treino/teste.
RANDOM_STATE = 42
TEST_SIZE = 0.3

# Diretórios de saída para figuras e tabelas de métricas.
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"


def ensure_output_dirs() -> None:
    """Garante a existência dos diretórios de saída."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
