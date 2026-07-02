# Guia de Modelagem e Treinamento

Este documento descreve a arquitetura, a estratégia de validação e os modelos implementados para a previsão de vendas das lojas Rossmann.

---

## 1. Estratégia de Validação

Para garantir uma avaliação robusta e evitar o overfitting, foi adotada a técnica de **Validação Cruzada K-Fold com 5 folds (5-Fold CV)** baseada na métrica de coeficiente de determinação ($R^2$):

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$

Essa estratégia divide os dados de treinamento em 5 partes iguais, treinando o modelo em 4 partes e validando na parte restante de forma rotativa. O desempenho do modelo é reportado como a média aritmética e o desvio padrão dos scores obtidos nos 5 folds.

---

## 2. Modelos Implementados

### 2.1 Regressão Linear (Baseline)
- **Tipo**: Modelo paramétrico linear simples.
- **Função**: Atua como o baseline do projeto para estabelecer um limite inferior de performance aceitável.
- **Vantagens**: Rápido para treinar, altamente interpretável.
- **Limitações**: Assume relações estritamente lineares entre as variáveis explicativas e a variável alvo.

### 2.2 Random Forest Regressor
- **Tipo**: Algoritmo de aprendizado baseado em Bagging (Bootstrap Aggregating) com árvores de decisão.
- **Hiperparâmetros**:
  - `n_estimators=100`: Número de árvores na floresta.
  - `max_depth=20`: Profundidade máxima de cada árvore para evitar complexidade excessiva e overfitting.
  - `random_state=42`: Semente de inicialização para garantir reprodutibilidade.
- **Vantagens**: Robusto a outliers e a relações não-lineares complexas.

### 2.3 XGBoost Regressor
- **Tipo**: Algoritmo de Boosting de Gradiente Extremo (eXtreme Gradient Boosting).
- **Hiperparâmetros**:
  - `n_estimators=100`: Número de árvores de decisão sequenciais.
  - `learning_rate=0.1`: Taxa de aprendizado (shrinkage) aplicada a cada árvore durante o boosting.
  - `max_depth=6`: Profundidade máxima das árvores.
  - `random_state=42`: Semente de inicialização para garantir reprodutibilidade.
- **Vantagens**: Alta performance preditiva, regularização embutida ($L_1$ e $L_2$) para evitar overfitting.

### 2.4 LightGBM Regressor
- **Tipo**: Algoritmo de Boosting de Gradiente Leve e de alta performance.
- **Hiperparâmetros**:
  - `n_estimators=100`: Número de árvores de decisão.
  - `learning_rate=0.1`: Taxa de aprendizado.
  - `max_depth=6`: Profundidade máxima das árvores.
  - `random_state=42`: Semente de inicialização.
- **Vantagens**: Treinamento extremamente rápido, suporte nativo para variáveis categóricas, eficiente em termos de uso de memória.

---

## 3. Fluxo de Execução e Ciclo de Vida dos Modelos

### 3.1 Salvamento de Modelos
Todos os modelos treinados são serializados e salvos no diretório `models_saved/` utilizando a biblioteca `joblib` no formato `.pkl`:
- `models_saved/linear_regression.pkl`
- `models_saved/random_forest.pkl`
- `models_saved/xgboost.pkl`
- `models_saved/lightgbm.pkl`

### 3.2 Como Executar o Treinamento de Modelos
Uma vez que o pipeline de pré-processamento e o DataLoader estejam integrados por completo, você pode disparar o treinamento chamando diretamente o arquivo python:

```bash
python -m src.models.model_trainer
```

Isso executará a função `train_pipeline` que:
1. Carrega os dados processados.
2. Treina todos os quatro modelos.
3. Avalia o $R^2$ via cross-validation.
4. Salva as instâncias no disco.
