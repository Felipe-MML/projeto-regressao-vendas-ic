# Guia de Pré-processamento e Engenharia de Features

**Módulo:** `src.preprocessing` e `src.features`  
**Responsável:** Pessoa 2

Este documento detalha as transformações aplicadas aos dados brutos e as novas variáveis criadas para o modelo de previsão de vendas da rede Rossmann. O objetivo desta etapa é enriquecer a base de dados com inteligência temporal e adequá-la matematicamente para o treinamento dos modelos de regressão.

---

## 1. Engenharia de Features (`FeatureEngineer`)

A classe `FeatureEngineer` extrai padrões de sazonalidade e tendências de curto/médio prazo. Como o número de vendas diárias depende do histórico recente, criamos mais de 20 novas variáveis.

### 1.1 Features Temporais
*   **`Quarter`**: Trimestre do ano (1 a 4). Captura a sazonalidade macro do varejo.
*   **`IsWeekend`**: Flag binária (0 ou 1) indicando se a data cai no final de semana.

### 1.2 Features de Defasagem (Lags)
*   **`Sales_Lag_1` a `Sales_Lag_7`**: Volume exato de vendas da mesma loja nos 7 dias anteriores. Crucial para o modelo entender o momento atual de fluxo da loja.

### 1.3 Features de Janela Móvel (Rolling)
Calculadas para suavizar ruídos diários e capturar a tendência geral:
*   **`Sales_Rolling_Mean_7`, `14`, `30`**: Média de vendas nos últimos 7, 14 e 30 dias.
*   **`Sales_Rolling_Std_7`, `14`, `30`**: Desvio padrão das vendas, medindo a volatilidade e instabilidade recente do fluxo.

### 1.4 Features de Interação
Cruzamentos lógicos para potencializar o sinal das variáveis originais:
*   **`Promo_StoreType`**: Multiplicação da flag de promoção pelo código numérico do tipo de loja. Permite ao modelo aprender se promoções têm pesos diferentes dependendo do formato da loja.
*   **`Customers_Promo`**: Multiplicação do volume de clientes pela flag de promoção.
*   **`Open_StateHoliday`**: Identifica anomalias, como lojas que registraram operação e vendas durante um feriado estadual.

---

## 2. Pré-processamento (`DataPreprocessor`)

A classe `DataPreprocessor` prepara os dados para o consumo dos algoritmos de Machine Learning, garantindo que não haja problemas de escala ou tipos de dados incompatíveis.

### 2.1 Tratamento de Nulos Induzidos
A criação de Lags e Rolling Features inevitavelmente gera valores nulos (`NaN`) nos primeiros dias do histórico de cada loja. Esses valores foram tratados substituindo-os por `0` imediatamente antes da etapa de normalização, prevenindo a quebra de algoritmos como Regressão Linear e Random Forest.

### 2.2 Codificação de Variáveis Categóricas
Utilizamos o `LabelEncoder` do `scikit-learn` para transformar variáveis categóricas (como `StoreType`, `Assortment`, `StateHoliday`) em números inteiros sequenciais (0, 1, 2...).

### 2.3 Normalização Numérica
Todas as variáveis contínuas passaram pelo `StandardScaler`, que remove a média e escala os dados para a variância unitária. Isso garante que variáveis com grandezas diferentes (ex: `Customers` variando em milhares e `IsWeekend` variando de 0 a 1) não dominem injustamente o aprendizado do modelo. A variável alvo (`Sales`) não foi escalonada.

### 2.4 Split de Treino e Teste
A base final foi dividida respeitando a proporção de 80% para treino e 20% para teste, garantindo a validação correta da modelagem na próxima etapa do pipeline. Os transformadores ajustados foram salvos no arquivo `models_saved/preprocessor.pkl` para o uso futuro da API em produção.