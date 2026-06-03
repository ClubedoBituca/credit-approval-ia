"""Pré-processamento: tipos de colunas, ColumnTransformer e dataset modificado."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def get_column_types(df: pd.DataFrame):
    """Retorna as colunas categóricas e numéricas presentes no DataFrame.

    Faz a intersecção com as listas de :mod:`config`, garantindo que a versão
    modificada do dataset (com colunas removidas) seja tratada corretamente.
    A coluna alvo é ignorada.
    """
    categorical = [c for c in config.CATEGORICAL_COLUMNS if c in df.columns]
    numeric = [c for c in config.NUMERIC_COLUMNS if c in df.columns]
    return categorical, numeric


def build_preprocessor(categorical_columns, numeric_columns) -> ColumnTransformer:
    """Constrói o ColumnTransformer com os pipelines numérico e categórico.

    - Numérico: imputação pela mediana + padronização (StandardScaler).
    - Categórico: imputação pela moda + One-Hot Encoding.

    Encapsular tudo em ``Pipeline``/``ColumnTransformer`` evita vazamento de
    dados: o ajuste (fit) ocorre apenas no treino e é reaplicado ao teste.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    return preprocessor


def create_modified_dataset(df: pd.DataFrame, columns_to_drop=None) -> pd.DataFrame:
    """Cria a versão modificada do dataset removendo atributos categóricos.

    Valida que todas as colunas a remover existem antes de removê-las; caso
    contrário, levanta ``ValueError`` com uma mensagem clara.
    """
    if columns_to_drop is None:
        columns_to_drop = config.DROP_CATEGORICAL_COLUMNS

    missing = [c for c in columns_to_drop if c not in df.columns]
    if missing:
        raise ValueError(
            f"Não é possível remover colunas inexistentes: {missing}. "
            f"Colunas disponíveis: {list(df.columns)}"
        )

    return df.drop(columns=list(columns_to_drop)).copy()
