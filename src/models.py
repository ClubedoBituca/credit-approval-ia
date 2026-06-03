"""Construtores dos modelos de classificação e agrupamento.

As funções retornam estimadores com a configuração inicial definida no
trabalho. Ajustar hiperparâmetros para novos testes deve ser feito aqui.
"""

from __future__ import annotations

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from . import config


def build_random_forest() -> RandomForestClassifier:
    """Random Forest com a configuração inicial do trabalho."""
    return RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=config.RANDOM_STATE,
        class_weight=None,
    )


def build_mlp() -> MLPClassifier:
    """Rede neural MLP com a configuração inicial do trabalho."""
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=1000,
        random_state=config.RANDOM_STATE,
        early_stopping=True,
    )


def build_kmeans(n_clusters: int = 2) -> KMeans:
    """K-Means com a configuração inicial do trabalho.

    ``n_clusters=2`` por padrão, pois o problema possui duas classes reais
    (aprovado e reprovado).
    """
    return KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=config.RANDOM_STATE,
    )
