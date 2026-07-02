# Projeto de Previsão de Vendas Rossmann

## 1. Objetivo do Projeto

Este projeto acadêmico implementa um sistema completo de **regressão para previsão de vendas** em lojas da rede Rossmann. O objetivo é desenvolver modelos de machine learning que prevejam o volume de vendas diárias com base em características das lojas, dados históricos e fatores externos como promoções e feriados.

O projeto segue rigorosamente a estrutura de diretórios especificada pelo Instituto Federal de Alagoas e inclui uma API documentada em Swagger para fazer previsões em tempo real.

## 2. Explicação do Problema

### 2.1 Contexto

A rede Rossmann opera mais de 3.000 lojas em diversos países. Prever vendas com precisão é fundamental para otimizar estoque, planejamento de pessoal e estratégias de marketing. O desafio consiste em lidar com múltiplos fatores que influenciam as vendas: sazonalidade, feriados estaduais, promoções, características das lojas e comportamento de clientes.

### 2.2 Tipo de Problema

Este é um **problema de regressão**, onde o objetivo é prever um valor contínuo (volume de vendas) em vez de uma classe discreta. O modelo deve aprender a relação entre as variáveis de entrada (features) e o alvo (Sales).

### 2.3 Desafios Principais

- **Sazonalidade:** Vendas variam significativamente por dia da semana, mês e período do ano
- **Feriados:** Feriados estaduais e escolares afetam padrões de vendas
- **Promoções:** Promoções têm impacto variável dependendo do tipo de loja
- **Dados Faltantes:** Algumas lojas têm informações incompletas sobre competição
- **Heterogeneidade:** Diferentes tipos de lojas têm padrões de vendas distintos

## 3. Dados Utilizados

### 3.1 Fonte dos Dados

Os dados são provenientes do **Kaggle - Rossmann Store Sales** e consistem em dois arquivos CSV principais:

| Arquivo       | Descrição                                           | Registros |
| ------------- | --------------------------------------------------- | --------- |
| **train.csv** | Dados históricos de vendas com variáveis de entrada | 1.017.209 |
| **store.csv** | Informações características de cada loja            | 1.115     |

### 3.2 Variáveis Disponíveis

**Dados de Vendas (train.csv):**

- **Store:** Identificador único da loja (1-1115)
- **DayOfWeek:** Dia da semana (1=Segunda, 7=Domingo)
- **Date:** Data da venda
- **Sales:** Volume de vendas (alvo - o que queremos prever)
- **Customers:** Número de clientes no dia
- **Open:** Indicador se loja estava aberta (0=fechada, 1=aberta)
- **Promo:** Indicador de promoção no dia (0=não, 1=sim)
- **StateHoliday:** Feriado estadual (a=feriado público, b=Páscoa, c=Natal, 0=nenhum)
- **SchoolHoliday:** Indicador de férias escolares (0=não, 1=sim)

**Informações das Lojas (store.csv):**

- **Store:** Identificador da loja
- **StoreType:** Tipo de loja (a, b, c, d)
- **Assortment:** Nível de sortimento (a=básico, b=extra, c=estendido)
- **CompetitionDistance:** Distância em metros até loja concorrente mais próxima
- **CompetitionOpenSince[Month/Year]:** Quando concorrente abriu
- **Promo2:** Participação em promoção contínua (0=não, 1=sim)
- **Promo2Since[Year/Week]:** Quando começou promoção contínua
- **PromoInterval:** Meses em que promoção contínua é renovada

## 4. Estrutura do Projeto

```
projeto_rossmann/
├── data/
│   ├── raw/                    # Dados brutos (train.csv, store.csv)
│   ├── processed/              # Dados após pré-processamento
│   └── external/               # Dados externos (se houver)
├── notebooks/                  # Jupyter notebooks para análise
│   ├── 01_eda.ipynb           # Análise exploratória
│   ├── 02_preprocessing.ipynb # Pré-processamento
│   └── 03_modeling.ipynb      # Modelagem
├── src/                        # Código fonte
│   ├── ingestion/             # Carregamento de dados
│   │   ├── data_loader.py
│   │   └── eda.py
│   ├── preprocessing/         # Pré-processamento
│   │   └── preprocessor.py
│   ├── features/              # Engenharia de features
│   │   └── feature_engineering.py
│   ├── models/                # Modelos de ML
│   │   ├── model_trainer.py
│   │   ├── linear_model.py
│   │   └── ensemble_models.py
│   ├── evaluation/            # Avaliação de modelos
│   │   └── metrics.py
│   └── utils/                 # Funções utilitárias
├── tests/                      # Testes unitários
├── metrics/                    # Resultados de métricas
├── models_saved/              # Modelos treinados salvos
├── main.py                    # API Flask com Swagger
├── requirements.txt           # Dependências do projeto
├── README.md                  # Este arquivo
├── EXECUTION_GUIDE.md         # Guia de execução
├── STUDY_GUIDE.md             # Guia de estudo
├── .gitignore                 # Arquivo de exclusão Git
└── todo.md                    # Tarefas do projeto
```

## 5. Instruções de Execução

### 5.1 Pré-requisitos

- Python 3.10 ou superior
- pip ou conda para gerenciar pacotes
- Git para controle de versão

### 5.2 Instalação do Ambiente

```bash
# Clonar repositório
git clone <url-do-repositorio>
cd projeto_rossmann

# Criar ambiente virtual
python -m venv venv

# Ativar ambiente virtual
# No Windows:
venv\Scripts\activate
# No Linux/Mac:
source venv/bin/activate

# Instalar dependências
pip install -r requirements.txt
```

### 5.3 Preparação dos Dados

```bash
# Colocar train.csv e store.csv em data/raw/
cp caminho/para/train.csv data/raw/
cp caminho/para/store.csv data/raw/
```

### 5.4 Executar Pipeline Completo

```bash
# Executar pipeline de ponta a ponta
python -c "
from src.ingestion.data_loader import load_all_data
from src.preprocessing.preprocessor import preprocess_pipeline
from src.models.model_trainer import train_pipeline
from src.evaluation.metrics import evaluate_pipeline

# Carregar dados
df = load_all_data()

# Pré-processar
X_train, X_test, y_train, y_test = preprocess_pipeline(df)

# Treinar modelos
models, scores = train_pipeline(X_train, y_train)

# Avaliar
results, best_model = evaluate_pipeline(models, X_test, y_test)

print(f'✓ Pipeline concluído! Melhor modelo: {best_model}')
"
```

### 5.5 Iniciar API

```bash
# Iniciar servidor Flask
python main.py

# API estará disponível em: http://localhost:5000
# Swagger em: http://localhost:5000/apidocs
```

### 5.6 Fazer Previsões via API

```bash
# Exemplo de previsão
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Store": 1,
    "DayOfWeek": 5,
    "Customers": 555,
    "Open": 1,
    "Promo": 1,
    "StateHoliday": "0",
    "SchoolHoliday": 1,
    "StoreType": "c",
    "Assortment": "a",
    "CompetitionDistance": 1270
  }'
```

## 6. Bibliotecas Utilizadas

| Biblioteca   | Versão  | Propósito                   |
| ------------ | ------- | --------------------------- |
| pandas       | 2.0.3   | Manipulação de dados        |
| numpy        | 1.24.3  | Operações numéricas         |
| scikit-learn | 1.3.0   | Modelos e pré-processamento |
| xgboost      | 2.0.0   | Gradient Boosting           |
| lightgbm     | 4.0.0   | Light Gradient Boosting     |
| tensorflow   | 2.13.0  | Redes Neurais               |
| matplotlib   | 3.7.2   | Visualizações estáticas     |
| seaborn      | 0.12.2  | Visualizações estatísticas  |
| plotly       | 5.15.0  | Visualizações interativas   |
| flask        | 2.3.2   | Framework web               |
| flasgger     | 0.9.7.1 | Documentação Swagger        |

## 7. Resultados Esperados

### 7.1 Métricas de Avaliação

O projeto calcula as seguintes métricas para cada modelo:

- **MAE (Mean Absolute Error):** Erro absoluto médio em unidades de vendas
- **RMSE (Root Mean Squared Error):** Raiz do erro quadrático médio
- **MAPE (Mean Absolute Percentage Error):** Erro percentual absoluto médio
- **R² (Coeficiente de Determinação):** Proporção de variância explicada (0-1)

### 7.2 Modelos Implementados

O projeto treina e compara os seguintes modelos:

1. **Linear Regression:** Baseline simples para comparação
2. **Random Forest:** Ensemble de árvores de decisão
3. **XGBoost:** Gradient Boosting otimizado
4. **LightGBM:** Light Gradient Boosting Machine

### 7.3 Saída Esperada

Após execução completa, o projeto gera:

- Visualizações em `notebooks/` (distribuições, correlações, vendas ao longo do tempo)
- Modelos treinados em `models_saved/`
- Comparação de métricas em `metrics/model_comparison.json`
- API funcional com Swagger documentado

## 8. Padrões de Commit Git

O projeto utiliza commits estruturados para melhor rastreabilidade:

```
feat: adiciona modelo XGBoost ao pipeline
fix: corrige tratamento de valores ausentes em CompetitionDistance
refactor: reorganiza estrutura de preprocessing
docs: atualiza README com instruções de execução
test: adiciona testes para feature engineering
```

## 9. Estrutura de Diretórios Detalhada

### src/ingestion/

Responsável pelo carregamento e exploração inicial dos dados. Implementa a classe `DataLoader` para carregar CSV e fazer merge, e a classe `EDAAnalyzer` para análise exploratória com visualizações.

### src/preprocessing/

Implementa a classe `DataPreprocessor` que trata valores ausentes, normaliza variáveis numéricas e codifica variáveis categóricas. Separa dados em treino/teste e salva o preprocessador para uso posterior.

### src/features/

Implementa a classe `FeatureEngineer` que cria features temporais (ano, mês, trimestre, dia da semana), features de lag (vendas anteriores), features de rolling (média móvel) e features de interação entre variáveis.

### src/models/

Implementa a classe `ModelTrainer` que treina múltiplos modelos (Linear Regression, Random Forest, XGBoost, LightGBM) com validação cruzada e salva os modelos treinados.

### src/evaluation/

Implementa as classes `MetricsCalculator` (cálculo de MAE, RMSE, MAPE, R²) e `ModelComparison` (comparação entre modelos e seleção do melhor).

## 10. Próximos Passos

Para melhorias futuras, considere:

- Implementar ajuste de hiperparâmetros com Bayesian Optimization
- Adicionar modelos de ensemble (stacking, voting)
- Implementar validação temporal (time series split)
- Adicionar análise de resíduos e detecção de anomalias
- Implementar retrainamento automático do modelo
- Adicionar autenticação na API

## 11. Suporte e Contato

Para dúvidas ou problemas, consulte a documentação técnica em `STUDY_GUIDE.md` ou o guia de execução em `EXECUTION_GUIDE.md`.

---
