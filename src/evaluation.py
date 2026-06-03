"""Funções de avaliação para classificação e agrupamento."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    silhouette_score,
    adjusted_rand_score,
)
from sklearn.pipeline import Pipeline

from . import config
from .preprocessing import build_preprocessor, get_column_types


# ---------------------------------------------------------------------------
# Classificação
# ---------------------------------------------------------------------------
def evaluate_classifier(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    model_name: str,
    dataset_version: str,
):
    """Treina e avalia um classificador dentro de um Pipeline com pré-processamento.

    O ``ColumnTransformer`` é montado a partir das colunas presentes em
    ``X_train`` e encadeado ao modelo num ``Pipeline``. Assim o ajuste do
    pré-processamento ocorre apenas no treino (sem vazamento de dados) e é
    reaplicado ao teste.

    Retorna um dicionário com as métricas principais, o ``y_pred`` e o
    relatório de classificação em texto.
    """
    categorical, numeric = get_column_types(X_train)
    preprocessor = build_preprocessor(categorical, numeric)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    report_dict = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )
    report_text = classification_report(y_test, y_pred, zero_division=0)

    metrics = {
        "dataset_version": dataset_version,
        "model": model_name,
        "accuracy": report_dict["accuracy"],
        "precision_macro": report_dict["macro avg"]["precision"],
        "recall_macro": report_dict["macro avg"]["recall"],
        "f1_macro": report_dict["macro avg"]["f1-score"],
        "precision_weighted": report_dict["weighted avg"]["precision"],
        "recall_weighted": report_dict["weighted avg"]["recall"],
        "f1_weighted": report_dict["weighted avg"]["f1-score"],
    }

    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "y_test": y_test,
        "report_text": report_text,
        "pipeline": pipeline,
    }


def plot_confusion_matrix(y_true, y_pred, title: str, save: bool = True):
    """Plota a matriz de confusão com seaborn heatmap.

    Eixos rotulados como Reprovado (0) e Aprovado (1). Opcionalmente salva a
    figura em ``outputs/figures``.
    """
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Reprovado (0)", "Aprovado (1)"]

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
    fig.tight_layout()

    if save:
        config.ensure_output_dirs()
        slug = title.lower().replace(" ", "_").replace("+", "").replace("__", "_")
        fig.savefig(config.FIGURES_DIR / f"confusion_{slug}.png", dpi=120)

    return fig, ax


# ---------------------------------------------------------------------------
# Agrupamento
# ---------------------------------------------------------------------------
def evaluate_kmeans(model, X_processed, y_true, dataset_version: str):
    """Executa o K-Means sobre X já pré-processado (sem usar o alvo).

    O alvo (``y_true``) entra apenas DEPOIS, como métrica externa de
    comparação via Adjusted Rand Index. Coleta também a inertia do modelo e o
    Silhouette Score.
    """
    cluster_labels = model.fit_predict(X_processed)

    inertia = model.inertia_
    silhouette = silhouette_score(X_processed, cluster_labels)
    ari = adjusted_rand_score(y_true, cluster_labels)

    metrics = {
        "dataset_version": dataset_version,
        "model": "KMeans",
        "n_clusters": model.n_clusters,
        "inertia": inertia,
        "silhouette_score": silhouette,
        "adjusted_rand_index": ari,
    }

    return {"metrics": metrics, "cluster_labels": cluster_labels}


def preprocess_for_clustering(X):
    """Pré-processa X para o agrupamento (sem alvo).

    Como o K-Means não é supervisionado e não há divisão treino/teste, o
    ColumnTransformer é ajustado em todo o X. Retorna a matriz densa.
    """
    categorical, numeric = get_column_types(X)
    preprocessor = build_preprocessor(categorical, numeric)
    X_processed = preprocessor.fit_transform(X)

    # OneHotEncoder pode devolver matriz esparsa; densificamos para PCA/KMeans.
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()
    return np.asarray(X_processed)


def plot_clusters_pca(X_processed, cluster_labels, title: str, save: bool = True):
    """Reduz X para 2 componentes via PCA e plota os clusters."""
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X_processed)
    var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=cluster_labels,
        cmap="viridis",
        alpha=0.7,
        edgecolors="k",
        linewidths=0.3,
    )
    ax.set_xlabel(f"Componente Principal 1 ({var[0]:.1%} var.)")
    ax.set_ylabel(f"Componente Principal 2 ({var[1]:.1%} var.)")
    ax.set_title(title)
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    fig.tight_layout()

    if save:
        config.ensure_output_dirs()
        slug = title.lower().replace(" ", "_").replace("+", "").replace("__", "_")
        fig.savefig(config.FIGURES_DIR / f"pca_{slug}.png", dpi=120)

    return fig, ax
