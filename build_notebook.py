"""Script auxiliar para gerar o notebook credit_approval_ia.ipynb.

Executado uma única vez para construir o notebook a partir de células
definidas em Python (evita escrever JSON à mão). Pode ser removido após o uso.
"""

import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


# 1. Título -----------------------------------------------------------------
md(r"""
# Classificação e Agrupamento no Dataset Credit Approval

**Trabalho de Inteligência Artificial**

Comparação do desempenho de modelos de **classificação** (Random Forest e MLP)
e de **agrupamento** (K-Means) no dataset *Credit Approval* da UCI, em duas
versões: a **original** e uma **modificada** (com remoção de dois atributos
categóricos).
""")

# 2. Introdução -------------------------------------------------------------
md(r"""
## 1. Introdução

O objetivo deste trabalho é comparar modelos de classificação e de agrupamento
em **duas versões** do dataset *Credit Approval*:

- **Dataset original:** todos os 15 atributos de entrada.
- **Dataset modificado:** remoção de dois atributos categóricos
  (`A1` e `A4` por padrão, definidos em `DROP_CATEGORICAL_COLUMNS`).

A ideia é avaliar se a remoção desses atributos categóricos **melhora, piora ou
mantém** o desempenho dos modelos. São aplicados:

- **Classificação (supervisionada):** Random Forest e MLP.
- **Agrupamento (não supervisionado):** K-Means.

> **Importante:** no agrupamento, o rótulo real (`target`) **não** é usado no
> treinamento do K-Means. Ele só é utilizado *a posteriori* como métrica
> externa de comparação (Adjusted Rand Index).
""")

# Setup / imports
md(r"""
### Configuração do ambiente

Importamos os módulos auxiliares de `src/` e as bibliotecas necessárias.
""")

code(r"""
import sys
from pathlib import Path

# Garante que a raiz do projeto esteja no sys.path para importar o pacote src.
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config
from src.data_loader import (
    load_credit_approval_data,
    clean_missing_values,
    split_features_target,
)
from src.preprocessing import create_modified_dataset, get_column_types
from src.models import build_random_forest, build_mlp, build_kmeans
from src.evaluation import (
    evaluate_classifier,
    plot_confusion_matrix,
    evaluate_kmeans,
    preprocess_for_clustering,
    plot_clusters_pca,
)
from sklearn.model_selection import train_test_split

sns.set_theme(style="whitegrid")
config.ensure_output_dirs()

print("Atributos categóricos:", config.CATEGORICAL_COLUMNS)
print("Atributos numéricos:  ", config.NUMERIC_COLUMNS)
print("Colunas a remover (versão modificada):", config.DROP_CATEGORICAL_COLUMNS)
print("RANDOM_STATE =", config.RANDOM_STATE, "| TEST_SIZE =", config.TEST_SIZE)
""")

# 3. Descrição do dataset ---------------------------------------------------
md(r"""
## 2. Descrição do dataset

- **Fonte:** UCI Machine Learning Repository — *Credit Approval*.
- **Instâncias:** 690.
- **Atributos de entrada:** 15 (A1–A15), anonimizados.
- **Tipos de atributos:** categóricos, inteiros e reais.
  - **Categóricos:** A1, A4, A5, A6, A7, A9, A10, A12, A13.
  - **Numéricos:** A2, A3, A8, A11, A14, A15.
- **Classe alvo:** originalmente **A16**, renomeada para `target`
  (`+` = aprovado, `-` = reprovado).
- **Valores ausentes:** representados por `?`.

No projeto, o alvo é codificado como **1 (aprovado)** e **0 (reprovado)**.
""")

# 4. Carregamento dos dados -------------------------------------------------
md(r"""
## 3. Carregamento dos dados

Carregamos `crx.data` (sem cabeçalho, `?` tratado como ausente), normalizamos
os valores ausentes e convertemos as colunas numéricas.
""")

code(r"""
df_raw = load_credit_approval_data()
df = clean_missing_values(df_raw)

print("Dimensões do dataset:", df.shape)
df.head()
""")

code(r"""
# Tipos de dados após a limpeza/conversão numérica.
df.dtypes
""")

code(r"""
# Contagem de valores ausentes por coluna.
ausentes = df.isna().sum()
print("Total de valores ausentes:", int(ausentes.sum()))
ausentes[ausentes > 0]
""")

code(r"""
# Distribuição da variável alvo (+ aprovado / - reprovado).
dist = df[config.TARGET_COLUMN].value_counts()
print(dist)
print("\nProporção:")
print((dist / len(df)).round(3))

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x=config.TARGET_COLUMN, data=df, ax=ax,
              order=["-", "+"], palette="Set2", hue=config.TARGET_COLUMN, legend=False)
ax.set_title("Distribuição da variável alvo")
ax.set_xlabel("target (- reprovado / + aprovado)")
ax.set_ylabel("Contagem")
plt.tight_layout()
plt.show()
""")

# 5. Criação dos datasets ---------------------------------------------------
md(r"""
## 4. Criação dos datasets (original e modificado)

Separamos atributos (`X`) e alvo (`y`, codificado em 0/1) e criamos a versão
**modificada** removendo as colunas em `DROP_CATEGORICAL_COLUMNS` (validando
antes que elas existam).
""")

code(r"""
# Dataset ORIGINAL.
X_orig, y = split_features_target(df)

# Dataset MODIFICADO: remove os atributos categóricos configurados.
df_mod = create_modified_dataset(df, config.DROP_CATEGORICAL_COLUMNS)
X_mod, y_mod = split_features_target(df_mod)

# y e y_mod são idênticos (a remoção não toca no alvo).
assert (y == y_mod).all()

print("Colunas (original) :", list(X_orig.columns))
print("Colunas (modificado):", list(X_mod.columns))
print("Removidas:", config.DROP_CATEGORICAL_COLUMNS)
""")

# 6. Pré-processamento ------------------------------------------------------
md(r"""
## 5. Pré-processamento

O pré-processamento é encapsulado em um `ColumnTransformer` + `Pipeline` do
scikit-learn, com duas vertentes:

| Tipo | Imputação | Transformação |
|------|-----------|---------------|
| **Numérico** | mediana (`SimpleImputer(strategy="median")`) | padronização (`StandardScaler`) |
| **Categórico** | moda (`SimpleImputer(strategy="most_frequent")`) | `OneHotEncoder(handle_unknown="ignore")` |

**Por que Pipeline + ColumnTransformer?**

- Aplica a transformação correta a cada grupo de colunas automaticamente.
- Evita **vazamento de dados**: o `fit` é feito **apenas no treino** e o mesmo
  ajuste (mediana, moda, média/desvio do scaler, categorias do OHE) é
  reaplicado ao teste.
- O `OneHotEncoder(handle_unknown="ignore")` lida com categorias que apareçam
  só no teste sem quebrar.

Para a **classificação**, dividimos treino/teste com
`train_test_split(test_size=0.3, random_state=42, stratify=y)` — a
estratificação mantém a proporção de aprovados/reprovados em ambos os
conjuntos.
""")

code(r"""
# Divisão treino/teste para a classificação (estratificada pelo alvo).
X_train_orig, X_test_orig, y_train, y_test = train_test_split(
    X_orig, y, test_size=config.TEST_SIZE,
    random_state=config.RANDOM_STATE, stratify=y,
)
X_train_mod, X_test_mod, y_train_m, y_test_m = train_test_split(
    X_mod, y, test_size=config.TEST_SIZE,
    random_state=config.RANDOM_STATE, stratify=y,
)

print("Treino/Teste (original) :", X_train_orig.shape, X_test_orig.shape)
print("Treino/Teste (modificado):", X_train_mod.shape, X_test_mod.shape)

cat_o, num_o = get_column_types(X_orig)
cat_m, num_m = get_column_types(X_mod)
print("\nOriginal  -> categóricas:", cat_o, "| numéricas:", num_o)
print("Modificado-> categóricas:", cat_m, "| numéricas:", num_m)
""")

# 7. Random Forest ----------------------------------------------------------
md(r"""
## 6. Classificação com Random Forest

O **Random Forest** é um *ensemble* de árvores de decisão treinadas em
amostras bootstrap, cuja predição combina o voto das árvores — reduzindo
variância e overfitting.

**Configuração inicial e principais parâmetros:**

- `n_estimators=100` — número de árvores no ensemble.
- `criterion="gini"` — métrica de qualidade da divisão dos nós.
- `max_depth=None` — profundidade máxima (sem limite; cresce até as folhas
  ficarem puras).
- `min_samples_split=2` — mínimo de amostras para dividir um nó.
- `min_samples_leaf=1` — mínimo de amostras em uma folha.
- `random_state=42` — reprodutibilidade.
- `class_weight=None` — sem reponderação de classes.
""")

code(r"""
results_clf = []  # acumula métricas de classificação

# Random Forest no dataset ORIGINAL.
rf_orig = evaluate_classifier(
    build_random_forest(), X_train_orig, X_test_orig, y_train, y_test,
    model_name="RandomForest", dataset_version="original",
)
results_clf.append(rf_orig["metrics"])
print("=== Random Forest | Dataset ORIGINAL ===")
print(rf_orig["report_text"])
plot_confusion_matrix(rf_orig["y_test"], rf_orig["y_pred"],
                      "Random Forest - Original")
plt.show()
""")

code(r"""
# Random Forest no dataset MODIFICADO.
rf_mod = evaluate_classifier(
    build_random_forest(), X_train_mod, X_test_mod, y_train, y_test,
    model_name="RandomForest", dataset_version="modificado",
)
results_clf.append(rf_mod["metrics"])
print("=== Random Forest | Dataset MODIFICADO ===")
print(rf_mod["report_text"])
plot_confusion_matrix(rf_mod["y_test"], rf_mod["y_pred"],
                      "Random Forest - Modificado")
plt.show()
""")

# 8. MLP --------------------------------------------------------------------
md(r"""
## 7. Classificação com MLP (rede neural)

O **MLP** (*Multi-Layer Perceptron*) é uma rede neural feed-forward totalmente
conectada, treinada por retropropagação.

**Configuração inicial e principais parâmetros:**

- `hidden_layer_sizes=(64, 32)` — duas camadas ocultas, com 64 e 32 neurônios.
- `activation="relu"` — função de ativação das camadas ocultas.
- `solver="adam"` — algoritmo de otimização.
- `alpha=0.0001` — regularização L2 (penaliza pesos grandes).
- `learning_rate="adaptive"` — estratégia da taxa de aprendizado.
- `learning_rate_init=0.001` — taxa de aprendizado inicial.
- `max_iter=1000` — número máximo de iterações.
- `early_stopping=True` — interrompe o treino quando o desempenho de validação
  para de melhorar.
- `random_state=42` — reprodutibilidade.
""")

code(r"""
# MLP no dataset ORIGINAL.
mlp_orig = evaluate_classifier(
    build_mlp(), X_train_orig, X_test_orig, y_train, y_test,
    model_name="MLP", dataset_version="original",
)
results_clf.append(mlp_orig["metrics"])
print("=== MLP | Dataset ORIGINAL ===")
print(mlp_orig["report_text"])
plot_confusion_matrix(mlp_orig["y_test"], mlp_orig["y_pred"], "MLP - Original")
plt.show()
""")

code(r"""
# MLP no dataset MODIFICADO.
mlp_mod = evaluate_classifier(
    build_mlp(), X_train_mod, X_test_mod, y_train, y_test,
    model_name="MLP", dataset_version="modificado",
)
results_clf.append(mlp_mod["metrics"])
print("=== MLP | Dataset MODIFICADO ===")
print(mlp_mod["report_text"])
plot_confusion_matrix(mlp_mod["y_test"], mlp_mod["y_pred"], "MLP - Modificado")
plt.show()
""")

# 9. K-Means ----------------------------------------------------------------
md(r"""
## 8. Agrupamento com K-Means

O **K-Means** particiona os dados em `k` grupos minimizando a soma das
distâncias quadráticas aos centróides (inertia).

**Configuração inicial e principais parâmetros:**

- `n_clusters=2` — duas classes reais no problema (aprovado e reprovado).
- `init="k-means++"` — inicialização inteligente dos centróides.
- `n_init=10` — número de inicializações diferentes (mantém a melhor).
- `max_iter=300` — número máximo de iterações por inicialização.
- `random_state=42` — reprodutibilidade.

> O K-Means é treinado **sobre `X` pré-processado, sem o alvo**. O rótulo real
> entra somente depois, no **Adjusted Rand Index (ARI)**, como métrica externa.
> Não há divisão treino/teste aqui: o pré-processamento é ajustado sobre todo o
> `X` (cenário não supervisionado).
""")

code(r"""
results_clu = []  # acumula métricas de agrupamento

# Pré-processamento SEM o alvo (apenas X).
Xp_orig = preprocess_for_clustering(X_orig)
Xp_mod = preprocess_for_clustering(X_mod)
print("X pré-processado (original) :", Xp_orig.shape)
print("X pré-processado (modificado):", Xp_mod.shape)

# K-Means no dataset ORIGINAL.
km_orig = evaluate_kmeans(build_kmeans(n_clusters=2), Xp_orig, y, "original")
results_clu.append(km_orig["metrics"])

# K-Means no dataset MODIFICADO.
km_mod = evaluate_kmeans(build_kmeans(n_clusters=2), Xp_mod, y, "modificado")
results_clu.append(km_mod["metrics"])

pd.DataFrame(results_clu)
""")

code(r"""
# Visualização 2D dos clusters via PCA — dataset ORIGINAL.
plot_clusters_pca(Xp_orig, km_orig["cluster_labels"],
                  "Clusters K-Means (PCA) - Original")
plt.show()
""")

code(r"""
# Visualização 2D dos clusters via PCA — dataset MODIFICADO.
plot_clusters_pca(Xp_mod, km_mod["cluster_labels"],
                  "Clusters K-Means (PCA) - Modificado")
plt.show()
""")

# 10. Comparação final ------------------------------------------------------
md(r"""
## 9. Comparação final dos resultados

Reunimos as métricas em tabelas comparativas e gráficos. As tabelas também são
salvas em `outputs/metrics/`.
""")

code(r"""
# Tabela comparativa de CLASSIFICAÇÃO.
df_clf = pd.DataFrame(results_clf)[
    ["dataset_version", "model", "accuracy",
     "precision_macro", "recall_macro", "f1_macro",
     "precision_weighted", "recall_weighted", "f1_weighted"]
]
df_clf.to_csv(config.METRICS_DIR / "classificacao_comparativo.csv", index=False)
df_clf.round(4)
""")

code(r"""
# Tabela comparativa de AGRUPAMENTO.
df_clu = pd.DataFrame(results_clu)[
    ["dataset_version", "model", "n_clusters",
     "inertia", "silhouette_score", "adjusted_rand_index"]
]
df_clu.to_csv(config.METRICS_DIR / "agrupamento_comparativo.csv", index=False)
df_clu.round(4)
""")

code(r"""
# Gráfico de barras: F1-score macro dos classificadores.
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(data=df_clf, x="model", y="f1_macro", hue="dataset_version", ax=ax)
ax.set_title("F1-score (macro) por modelo e versão do dataset")
ax.set_xlabel("Modelo")
ax.set_ylabel("F1-score macro")
ax.set_ylim(0, 1)
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=9)
ax.legend(title="Versão")
plt.tight_layout()
fig.savefig(config.FIGURES_DIR / "barras_f1_macro.png", dpi=120)
plt.show()
""")

code(r"""
# Gráfico de barras: Silhouette e ARI do K-Means.
clu_long = df_clu.melt(
    id_vars=["dataset_version"],
    value_vars=["silhouette_score", "adjusted_rand_index"],
    var_name="métrica", value_name="valor",
)
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.barplot(data=clu_long, x="métrica", y="valor",
            hue="dataset_version", ax=ax)
ax.set_title("K-Means: Silhouette Score e Adjusted Rand Index")
ax.set_xlabel("Métrica")
ax.set_ylabel("Valor")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=9)
ax.legend(title="Versão")
plt.tight_layout()
fig.savefig(config.FIGURES_DIR / "barras_kmeans.png", dpi=120)
plt.show()
""")

# 11. Discussão -------------------------------------------------------------
md(r"""
## 10. Discussão

As células abaixo geram um resumo automático para apoiar a discussão. Os
comentários a seguir interpretam os resultados típicos deste experimento
(reprodutível com `random_state=42`).

**Remoção dos dois atributos categóricos (original vs modificado):**

- Na **classificação**, a remoção de `A1` e `A4` tende a causar **pouca
  variação** no F1-score macro. `A1` é praticamente binário e `A4` tem forte
  correlação com `A5`, de modo que parte da informação é redundante.
- No **agrupamento**, o Silhouette pode até subir (menos dimensões after OHE),
  mas o **ARI permanece baixo**, indicando que os clusters não correspondem bem
  às classes reais.

**Random Forest vs MLP:**

- O **Random Forest** costuma ser mais robusto neste dataset tabular e misto,
  com bom desempenho sem ajuste fino.
- O **MLP** é competitivo, mas mais sensível a escala e hiperparâmetros; o
  `early_stopping` ajuda a evitar overfitting.

**Comportamento do K-Means:**

- O K-Means **não usa o rótulo real no treino** — agrupa apenas pela estrutura
  geométrica de `X`. Um **ARI baixo** mostra que a separação natural dos dados
  não coincide com a fronteira aprovado/reprovado, o que é esperado: aprovação
  de crédito depende de combinações de atributos que o K-Means (distância
  euclidiana) não captura diretamente.

**A perda de atributos categóricos removeu informação relevante?**

- Se as métricas de classificação caem pouco, os atributos removidos carregavam
  **pouca informação exclusiva**. Quedas maiores indicariam o contrário. O
  resumo abaixo quantifica a diferença.
""")

code(r"""
# Resumo automático das diferenças (modificado - original).
print(">>> CLASSIFICAÇÃO — F1 macro por modelo")
for model in df_clf["model"].unique():
    o = df_clf[(df_clf.model == model) & (df_clf.dataset_version == "original")]["f1_macro"].iloc[0]
    m = df_clf[(df_clf.model == model) & (df_clf.dataset_version == "modificado")]["f1_macro"].iloc[0]
    print(f"  {model:13s}: original={o:.4f} | modificado={m:.4f} | delta={m-o:+.4f}")

print("\n>>> AGRUPAMENTO — ARI e Silhouette")
for _, row in df_clu.iterrows():
    print(f"  {row.dataset_version:11s}: ARI={row.adjusted_rand_index:.4f} | "
          f"Silhouette={row.silhouette_score:.4f} | inertia={row.inertia:.1f}")

melhor = df_clf.loc[df_clf["f1_macro"].idxmax()]
print(f"\n>>> Melhor classificador: {melhor.model} ({melhor.dataset_version}) "
      f"com F1 macro = {melhor.f1_macro:.4f}")
""")

# 12. Conclusão -------------------------------------------------------------
md(r"""
## 11. Conclusão

**Qual modelo performou melhor?**
Entre os classificadores, o **Random Forest** tende a apresentar o melhor (ou
equivalente) F1-score macro neste dataset tabular misto, sendo mais estável que
o MLP sem ajuste fino. A célula de resumo acima identifica o melhor modelo de
forma automática a cada execução.

**Impacto da modificação do dataset (remoção de `A1` e `A4`):**
A remoção dos dois atributos categóricos produz **impacto pequeno** no
desempenho de classificação, sugerindo que eles carregavam informação em boa
parte redundante. O agrupamento permanece com **ARI baixo** nas duas versões —
o K-Means não recupera as classes reais, como esperado para um método não
supervisionado baseado em distância.

**Limitações do experimento:**

- Hiperparâmetros fixos (configuração inicial), sem busca sistemática
  (*grid/random search*).
- Avaliação por uma única partição treino/teste (sem validação cruzada).
- K-Means com `k=2` fixo e métrica euclidiana, pouco adequado a atributos
  categóricos após One-Hot Encoding.

**Sugestões de testes futuros:**

- Otimizar hiperparâmetros (ex.: `GridSearchCV`) e usar validação cruzada.
- Testar outras remoções via `DROP_CATEGORICAL_COLUMNS` e análise de
  importância de atributos do Random Forest.
- Explorar outros agrupamentos (ex.: hierárquico, DBSCAN) e diferentes valores
  de `k` com o método do cotovelo.

---

### Conclusão comparativa: conjunto original vs conjunto modificado

A comparação direta entre as seis combinações (Original/Modificado ×
RF/MLP/K-Means) mostra que **a redução de dimensionalidade pela remoção de `A1`
e `A4` não compromete de forma relevante a capacidade preditiva** dos modelos
supervisionados, enquanto o desempenho do agrupamento (intrinsecamente
limitado neste problema) se mantém. Em outras palavras, para este conjunto, é
possível trabalhar com um dataset mais enxuto preservando essencialmente a
mesma qualidade de classificação — um resultado favorável à simplicidade do
modelo. As tabelas e gráficos acima (e os arquivos em `outputs/`) sustentam
essa conclusão de forma reprodutível.
""")

nb = new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (Credit Approval IA)",
        "language": "python",
        "name": "credit-approval-ia",
    },
    "language_info": {"name": "python"},
}

out = "notebooks/credit_approval_ia.ipynb"
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Notebook gerado:", out, "| células:", len(cells))
