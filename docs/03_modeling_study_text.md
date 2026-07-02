# Material de Estudo - Fase 3: Modelagem e Treinamento de Modelos

Este guia de estudos detalha os conceitos teóricos e práticos abordados na **Fase 3** do projeto Rossmann Sales Regression, combinando o conteúdo dos slides criados e a base teórica de Machine Learning do projeto.

---

## 1. O Problema de Regressão no Varejo
No varejo, a previsão de vendas é um problema clássico de **Regressão** (predição de uma variável contínua, no caso, o valor em euros da receita diária de uma loja). 

Diferente da classificação (que prediz classes discretas como "venda alta" ou "venda baixa"), a regressão tenta traçar a curva matemática exata que descreve o comportamento de vendas sob diversas variáveis exógenas e endógenas (promoções, feriados, fluxo de clientes, sazonalidade e concorrência).

---

## 2. A Estratégia de Validação Cruzada (5-Fold Cross Validation)

Para garantir que o modelo não esteja simplesmente memorizando os dados de treino (**overfitting**) mas sim aprendendo padrões genéricos (**generalização**), adotamos a técnica de **Validação Cruzada K-Fold com 5 Folds**:

```text
Dados de Treinamento Totais
┌───────────┬───────────┬───────────┬───────────┬───────────┐
│  Fold 1   │  Fold 2   │  Fold 3   │  Fold 4   │  Fold 5   │
└───────────┴───────────┴───────────┴───────────┴───────────┘
 Iteração 1:  [ VALIDA ]  [ Treino  ]  [ Treino  ]  [ Treino  ]  [ Treino  ]
 Iteração 2:  [ Treino  ]  [ VALIDA ]  [ Treino  ]  [ Treino  ]  [ Treino  ]
 Iteração 3:  [ Treino  ]  [ Treino  ]  [ VALIDA ]  [ Treino  ]  [ Treino  ]
 Iteração 4:  [ Treino  ]  [ Treino  ]  [ Treino  ]  [ VALIDA ]  [ Treino  ]
 Iteração 5:  [ Treino  ]  [ Treino  ]  [ Treino  ]  [ Treino  ]  [ VALIDA ]
```

### Por que usar 5-Fold CV?
1. **Robustez Estatística**: Reduz a variância da estimativa de erro. Reportamos a média e o desvio padrão dos scores.
2. **Uso Eficiente dos Dados**: Toda amostra é usada para treino e validação exatamente uma vez.
3. **Mapeamento de Desempenho Real**: Ajuda a estimar a performance do modelo em produção sem precisar gastar o conjunto final de teste antecipadamente.

### Métrica $R^2$ (Coeficiente de Determinação)
A métrica principal de avaliação do nosso pipeline é o $R^2$:
* Representa a proporção da variância da variável alvo (Sales) que é explicável pelas variáveis preditoras.
* **Interpretação**:
  * $R^2 = 1.0$: Previsão perfeita.
  * $R^2 = 0.0$: O modelo é equivalente a prever sempre a média simples das vendas.
  * No nosso projeto, modelos com $R^2 \ge 0.85$ indicam excelente poder preditivo para a flutuação diária de mercado.

---

## 3. Análise Profunda dos Algoritmos Utilizados

### 3.1 Regressão Linear (O Baseline)
* **Conceito**: Encontra uma combinação linear das variáveis de entrada $X$ para aproximar a variável $y$.
* **Fórmula**: 
  $$y = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_n x_n$$
* **Prós**:
  * Extremamente rápido para treinar e computacionalmente leve.
  * Altamente interpretável: o sinal e o valor dos pesos $w$ indicam diretamente o impacto e a importância de cada feature.
* **Contras**:
  * Assume linearidade estrita. Falha ao capturar interações complexas (por exemplo, a variação de vendas no Natal em lojas de sortimento estendido que fazem promoção).

### 3.2 Random Forest Regressor
* **Conceito**: Algoritmo de **Bagging** (Bootstrap Aggregating) que treina centenas de árvores de decisão em paralelo sobre partições aleatórias dos dados e das colunas. A predição final é a média das predições de todas as árvores.
* **Prós**:
  * Excelente captura de interações complexas e limites não-lineares.
  * Robusto a outliers (pois valores extremos são atenuados pela média das árvores).
  * Menos propício a sofrer overfitting severo quando configurado com a profundidade correta.
* **Contras**:
  * Consumo de memória e processamento alto para armazenar e percorrer centenas de árvores complexas.
  * Pode ser lento para inferência em produção se a floresta for muito grande.

### 3.3 XGBoost e LightGBM (Gradient Boosting)
* **Conceito**: Algoritmos de **Boosting**. Ao invés de treinar árvores de forma independente (Bagging), as árvores são construídas **sequencialmente**. Cada nova árvore tenta prever e corrigir os **erros residuais** cometidos pelas árvores anteriores.
* **Mecânica de Funcionamento**:
  $$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(x_i)$$
  Onde $\eta$ é a taxa de aprendizado (*learning rate*) e $f_t$ é a nova árvore sendo ajustada sobre o gradiente da função de perda.
* **XGBoost (eXtreme Gradient Boosting)**:
  * Implementa regularizações $L_1$ (Lasso) e $L_2$ (Ridge) integradas na função objetivo para evitar overfitting.
  * Cresce árvores nível por nível (*level-wise*).
* **LightGBM (Light Gradient Boosting Machine)**:
  * Desenvolvido pela Microsoft, cresce árvores folha por folha (*leaf-wise*), priorizando a folha que oferece a maior redução de perda.
  * Utiliza algoritmos baseados em histogramas para agrupar features contínuas, reduzindo drasticamente o tempo de ordenação de dados na busca por splits.
  * **Vantagem em Produção**: Velocidade de treinamento até 10x maior e muito menor consumo de RAM que o XGBoost.

---

## 4. O Ajuste de Hiperparâmetros (Hyperparameter Tuning)

Diferente dos parâmetros internos aprendidos durante o treinamento (como pesos de regressão ou splits de árvores), os **hiperparâmetros** são as configurações externas que definimos antes do treino começar.

### Principais Hiperparâmetros Ajustados no Projeto:
1. `n_estimators`: Número de árvores no modelo. Valores maiores aumentam a capacidade do modelo, mas elevam o custo computacional.
2. `max_depth`: Profundidade máxima de cada árvore. Árvores muito profundas causam overfitting (decoram o treino); muito rasas causam sob-ajuste (*underfitting*).
3. `learning_rate` ($\eta$): Velocidade de aprendizado do boosting. Uma taxa menor requer mais estimadores (treinamento mais lento), mas gera melhor poder de generalização.

---

## 5. Como os Módulos se Conectam

Em produção (dentro da nossa API Flask), o fluxo segue a seguinte arquitetura modular:

```text
Fase 1 (DataLoader) -> Mescla tabelas e trata nulos brutos
      ↓
Fase 2 (FeatureEngineer) -> Cria Lags, Rolling Means e IsWeekend
      ↓
Fase 2 (DataPreprocessor) -> Executa Label Encoding e StandardScaler (fit=False)
      ↓
Fase 3 (ModelTrainer) -> Executa inferência usando o melhor modelo salvo (.pkl)
```

No pipeline de treinamento, salvamos o objeto do preprocessor ajustado e o melhor modelo em arquivos serializados `.pkl` utilizando a biblioteca `joblib`. Isso garante a reprodutibilidade exata das transformações matemáticas antes de aplicar a predição na API.
