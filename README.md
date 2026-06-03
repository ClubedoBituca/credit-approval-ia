# Classificação e Agrupamento no Dataset Credit Approval

Trabalho acadêmico de Inteligência Artificial que compara o desempenho de
modelos de **classificação** (Random Forest e MLP) e de **agrupamento**
(K-Means) em duas versões do dataset *Credit Approval* da UCI: a versão
**original** e uma versão **modificada** com a remoção de dois atributos
categóricos.

## 1. Tema do trabalho

Avaliar como a remoção de atributos categóricos afeta o desempenho de modelos
supervisionados (classificação) e não supervisionados (agrupamento) no
problema de aprovação de crédito. As comparações cobrem:

- Dataset original + Random Forest
- Dataset modificado + Random Forest
- Dataset original + MLP
- Dataset modificado + MLP
- Dataset original + K-Means
- Dataset modificado + K-Means

## 2. Dataset

- **Fonte:** UCI Machine Learning Repository — *Credit Approval*.
- **Arquivo principal:** `credit+approval/crx.data`.
- **Instâncias:** 690.
- **Atributos de entrada:** 15 (A1–A15), anonimizados, com tipos categóricos,
  inteiros e reais.
- **Classe alvo:** originalmente A16 (`+` aprovado / `-` reprovado), renomeada
  para `target` e codificada como `1` (aprovado) e `0` (reprovado).
- **Valores ausentes:** representados por `?` (tratados como `NaN`).

Tipos de atributos usados no projeto:

- **Categóricos:** A1, A4, A5, A6, A7, A9, A10, A12, A13
- **Numéricos:** A2, A3, A8, A11, A14, A15

## 3. Como criar o ambiente

```bash
python -m venv .venv
```

Ativar o ambiente:

- **Windows:**
  ```bat
  .venv\Scripts\activate
  ```
- **Linux/macOS:**
  ```bash
  source .venv/bin/activate
  ```

## 4. Como instalar as dependências

```bash
pip install -r requirements.txt
python -m ipykernel install --user --name credit-approval-ia --display-name "Python (Credit Approval IA)"
```

As dependências principais são: `numpy`, `pandas`, `scikit-learn`,
`matplotlib`, `seaborn`, `jupyter` e `ipykernel`.

## 5. Como abrir o notebook

```bash
jupyter notebook
```

Abra `notebooks/credit_approval_ia.ipynb` e selecione o kernel
**"Python (Credit Approval IA)"**. Execute as células de cima para baixo
(*Run All*). As tabelas e figuras geradas também são salvas em `outputs/`.

## 6. Modelos aplicados

| Modelo | Tipo | Implementação |
|--------|------|---------------|
| Random Forest | Classificação | `sklearn.ensemble.RandomForestClassifier` |
| MLP (rede neural) | Classificação | `sklearn.neural_network.MLPClassifier` |
| K-Means | Agrupamento | `sklearn.cluster.KMeans` |

O pré-processamento (imputação, padronização e One-Hot Encoding) é encapsulado
em um `Pipeline`/`ColumnTransformer` do scikit-learn, ajustado **apenas no
treino** para evitar vazamento de dados. O K-Means é treinado **sem** a
variável alvo; o rótulo real só é usado depois como métrica externa.

## 7. Métricas usadas

- **Classificação:** `classification_report`, matriz de confusão, acurácia,
  precision, recall e F1-score (macro e weighted).
- **Agrupamento:** inertia do K-Means, Silhouette Score e Adjusted Rand Index
  (ARI, comparando clusters com o rótulo real).

## 8. Como alterar os parâmetros para novos testes

Toda a configuração fica centralizada:

- **`src/config.py`** — caminhos, nomes/tipos de colunas, `RANDOM_STATE`,
  `TEST_SIZE` e, principalmente, `DROP_CATEGORICAL_COLUMNS` (lista de atributos
  categóricos removidos na versão modificada; padrão `["A1", "A4"]`).
- **`src/models.py`** — hiperparâmetros de `build_random_forest()`,
  `build_mlp()` e `build_kmeans()`.

Basta editar essas constantes/funções e reexecutar o notebook para rodar novos
experimentos de forma reprodutível (`random_state=42`).

## Estrutura do projeto

```
.
├── credit+approval/              # dataset UCI (crx.data, crx.names, ...)
├── notebooks/
│   └── credit_approval_ia.ipynb  # notebook principal documentado
├── src/
│   ├── config.py                 # constantes e configuração
│   ├── data_loader.py            # carregamento e limpeza
│   ├── preprocessing.py          # ColumnTransformer e dataset modificado
│   ├── models.py                 # construtores dos modelos
│   └── evaluation.py             # avaliação e gráficos
├── outputs/
│   ├── figures/                  # matrizes de confusão, PCA, barras
│   └── metrics/                  # tabelas comparativas (CSV)
├── requirements.txt
└── README.md
```
