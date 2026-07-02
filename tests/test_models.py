import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import os
from src.models.model_trainer import ModelTrainer, train_pipeline

# Configurar diretório temporário para salvar modelos de teste
TEST_MODELS_DIR = "test_models_saved"


@pytest.fixture(scope="module")
def synthetic_data():
    """Gera dados sintéticos para testes."""
    np.random.seed(42)
    n_samples = 100
    
    # Criando features numéricas
    X = pd.DataFrame({
        "feature1": np.random.randn(n_samples),
        "feature2": np.random.randn(n_samples),
        "feature3": np.random.randint(0, 2, n_samples)
    })
    
    # Target linear simples com ruído
    y = pd.Series(2.5 * X["feature1"] - 1.2 * X["feature2"] + np.random.randn(n_samples))
    
    return X, y


@pytest.fixture(autouse=True)
def cleanup():
    """Garante limpeza do diretório de modelos de teste antes e depois de cada teste."""
    if os.path.exists(TEST_MODELS_DIR):
        shutil.rmtree(TEST_MODELS_DIR)
    yield
    if os.path.exists(TEST_MODELS_DIR):
        shutil.rmtree(TEST_MODELS_DIR)


def test_model_trainer_init():
    """Testa inicialização do ModelTrainer."""
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    assert trainer.models_dir == Path(TEST_MODELS_DIR)
    assert os.path.exists(TEST_MODELS_DIR)
    assert trainer.trained_models == {}
    assert trainer.model_scores == {}


def test_train_linear_regression(synthetic_data):
    """Testa o treinamento da Regressão Linear."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    model = trainer.train_linear_regression(X, y)
    
    assert "linear_regression" in trainer.trained_models
    assert "linear_regression" in trainer.model_scores
    assert "cv_mean" in trainer.model_scores["linear_regression"]
    assert "cv_std" in trainer.model_scores["linear_regression"]
    assert hasattr(model, "coef_")


def test_train_random_forest(synthetic_data):
    """Testa o treinamento do Random Forest."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    model = trainer.train_random_forest(X, y, n_estimators=10, max_depth=5)
    
    assert "random_forest" in trainer.trained_models
    assert "random_forest" in trainer.model_scores
    assert hasattr(model, "estimators_")


def test_train_xgboost(synthetic_data):
    """Testa o treinamento do XGBoost."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    model = trainer.train_xgboost(X, y, n_estimators=10, learning_rate=0.1)
    
    assert "xgboost" in trainer.trained_models
    assert "xgboost" in trainer.model_scores
    assert hasattr(model, "predict")


def test_train_lightgbm(synthetic_data):
    """Testa o treinamento do LightGBM."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    model = trainer.train_lightgbm(X, y, n_estimators=10, learning_rate=0.1)
    
    assert "lightgbm" in trainer.trained_models
    assert "lightgbm" in trainer.model_scores
    assert hasattr(model, "predict")


def test_train_all_models(synthetic_data):
    """Testa o treinamento de todos os modelos sequencialmente."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    # Sobrescrevendo os parâmetros de treinamento para acelerar os testes
    # usando dummy wrappers ou valores pequenos
    trainer.train_linear_regression(X, y)
    trainer.train_random_forest(X, y, n_estimators=5, max_depth=3)
    trainer.train_xgboost(X, y, n_estimators=5)
    trainer.train_lightgbm(X, y, n_estimators=5)
    
    assert len(trainer.trained_models) == 4
    assert len(trainer.model_scores) == 4


def test_save_and_load_model(synthetic_data):
    """Testa o salvamento e carregamento de modelos."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    model = trainer.train_linear_regression(X, y)
    trainer.save_model("test_lr", model)
    
    model_path = Path(TEST_MODELS_DIR) / "test_lr.pkl"
    assert model_path.exists()
    
    # Carregar modelo usando outro trainer
    new_trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    loaded_model = new_trainer.load_model("test_lr")
    
    # Testar que as previsões coincidem
    original_pred = model.predict(X[:5])
    loaded_pred = loaded_model.predict(X[:5])
    np.testing.assert_array_almost_equal(original_pred, loaded_pred)


def test_get_best_model(synthetic_data):
    """Testa a lógica de seleção do melhor modelo."""
    X, y = synthetic_data
    trainer = ModelTrainer(models_dir=TEST_MODELS_DIR)
    
    trainer.train_linear_regression(X, y)
    trainer.train_random_forest(X, y, n_estimators=5, max_depth=3)
    
    best_name, best_model = trainer.get_best_model()
    
    assert best_name in ["linear_regression", "random_forest"]
    assert best_model is not None


def test_train_pipeline(synthetic_data):
    """Testa a função do pipeline geral de treinamento."""
    X, y = synthetic_data
    
    # Temporariamente mockar a pasta padrão de salvamento alterando o construtor ou movendo os arquivos depois
    # Para isolar, vamos inicializar um ModelTrainer padrão mas mockar sua pasta
    import src.models.model_trainer
    original_init = src.models.model_trainer.ModelTrainer.__init__
    
    def mock_init(self, models_dir="models_saved"):
        original_init(self, models_dir=TEST_MODELS_DIR)
        
    src.models.model_trainer.ModelTrainer.__init__ = mock_init
    
    try:
        models, scores = train_pipeline(X, y)
        assert len(models) == 4
        assert len(scores) == 4
        for m in ["linear_regression", "random_forest", "xgboost", "lightgbm"]:
            assert m in models
            assert (Path(TEST_MODELS_DIR) / f"{m}.pkl").exists()
    finally:
        # Restaurar construtor original
        src.models.model_trainer.ModelTrainer.__init__ = original_init
