"""Carregamento e limpeza inicial do dataset Credit Approval."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load_credit_approval_data(path=config.DATA_PATH) -> pd.DataFrame:
    """Carrega o arquivo crx.data como DataFrame.

    O arquivo é um CSV separado por vírgula, sem cabeçalho, com valores
    ausentes representados por ``?``. Aplicamos os nomes de colunas definidos
    em :data:`config.COLUMN_NAMES` e tratamos ``?`` como ``NaN`` já na leitura.
    """
    df = pd.read_csv(
        path,
        header=None,
        names=config.COLUMN_NAMES,
        na_values="?",
        skipinitialspace=True,
    )
    return df


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza valores ausentes e tipos de colunas.

    1. Substitui qualquer ``?`` remanescente por ``np.nan``.
    2. Converte as colunas numéricas com ``pd.to_numeric`` (valores inválidos
       viram ``NaN`` e serão imputados depois no pipeline).
    """
    df = df.copy()
    df = df.replace("?", np.nan)

    for col in config.NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def split_features_target(df: pd.DataFrame):
    """Separa atributos (X) e alvo (y).

    A coluna alvo é mapeada de ``+`` para 1 (aprovado) e ``-`` para 0
    (reprovado).
    """
    X = df.drop(columns=[config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN].map({"+": 1, "-": 0}).astype(int)
    return X, y
