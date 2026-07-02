"""
Módulo de Treinamento de Modelos.

Este módulo fornece funcionalidades para treinar e salvar modelos de regressão.

Autor: Pessoa 3 - Modelagem & Treinamento
Data: 2026
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import logging
import joblib
from pathlib import Path
from typing import Dict, Tuple, Any
from src.ingestion.data_loader import load_all_data
from src.features.feature_engineering import engineer_all_features
from src.preprocessing.preprocessor import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Classe para treinar e gerenciar modelos."""
    
    def __init__(self, models_dir: str = "models_saved"):
        """
        Inicializar o treinador de modelos.
        
        Args:
            models_dir: Diretório para salvar modelos
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.trained_models = {}
        self.model_scores = {}
    
    def train_linear_regression(self, X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
        """
        Treinar modelo Linear Regression.
        
        Args:
            X_train: Features de treinamento
            y_train: Target de treinamento
            
        Returns:
            Modelo treinado
        """
        logger.info("Treinando Linear Regression...")
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        self.trained_models["linear_regression"] = model
        
        # Validação cruzada
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        self.model_scores["linear_regression"] = {
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std()
        }
        
        logger.info(f"✓ Linear Regression: R² = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return model
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                           n_estimators: int = 100, max_depth: int = 20) -> RandomForestRegressor:
        """
        Treinar modelo Random Forest.
        
        Args:
            X_train: Features de treinamento
            y_train: Target de treinamento
            n_estimators: Número de árvores
            max_depth: Profundidade máxima
            
        Returns:
            Modelo treinado
        """
        logger.info("Treinando Random Forest...")
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        self.trained_models["random_forest"] = model
        
        # Validação cruzada
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        self.model_scores["random_forest"] = {
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std()
        }
        
        logger.info(f"✓ Random Forest: R² = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return model
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                      n_estimators: int = 100, learning_rate: float = 0.1) -> xgb.XGBRegressor:
        """
        Treinar modelo XGBoost.
        
        Args:
            X_train: Features de treinamento
            y_train: Target de treinamento
            n_estimators: Número de estimadores
            learning_rate: Taxa de aprendizado
            
        Returns:
            Modelo treinado
        """
        logger.info("Treinando XGBoost...")
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        model.fit(X_train, y_train)
        
        self.trained_models["xgboost"] = model
        
        # Validação cruzada
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        self.model_scores["xgboost"] = {
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std()
        }
        
        logger.info(f"✓ XGBoost: R² = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return model
    
    def train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                       n_estimators: int = 100, learning_rate: float = 0.1) -> lgb.LGBMRegressor:
        """
        Treinar modelo LightGBM.
        
        Args:
            X_train: Features de treinamento
            y_train: Target de treinamento
            n_estimators: Número de estimadores
            learning_rate: Taxa de aprendizado
            
        Returns:
            Modelo treinado
        """
        logger.info("Treinando LightGBM...")
        
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        model.fit(X_train, y_train)
        
        self.trained_models["lightgbm"] = model
        
        # Validação cruzada
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        self.model_scores["lightgbm"] = {
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std()
        }
        
        logger.info(f"✓ LightGBM: R² = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return model
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """
        Treinar todos os modelos.
        
        Args:
            X_train: Features de treinamento
            y_train: Target de treinamento
            
        Returns:
            Dicionário com modelos treinados
        """
        logger.info("Treinando todos os modelos...")
        
        self.train_linear_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        self.train_lightgbm(X_train, y_train)
        
        logger.info(f"✓ {len(self.trained_models)} modelos treinados")
        
        return self.trained_models
    
    def save_model(self, model_name: str, model: Any) -> None:
        """
        Salvar modelo treinado.
        
        Args:
            model_name: Nome do modelo
            model: Modelo a salvar
        """
        filepath = self.models_dir / f"{model_name}.pkl"
        joblib.dump(model, filepath)
        logger.info(f"Modelo salvo: {filepath}")
    
    def load_model(self, model_name: str) -> Any:
        """
        Carregar modelo treinado.
        
        Args:
            model_name: Nome do modelo
            
        Returns:
            Modelo carregado
        """
        filepath = self.models_dir / f"{model_name}.pkl"
        model = joblib.load(filepath)
        logger.info(f"Modelo carregado: {filepath}")
        return model
    
    def save_all_models(self) -> None:
        """Salvar todos os modelos treinados."""
        for model_name, model in self.trained_models.items():
            self.save_model(model_name, model)
    
    def get_model_scores(self) -> Dict[str, Dict]:
        """
        Obter scores dos modelos.
        
        Returns:
            Dicionário com scores
        """
        return self.model_scores
    
    def get_best_model(self) -> Tuple[str, Any]:
        """
        Obter melhor modelo baseado em R² CV.
        
        Returns:
            Tupla (nome_modelo, modelo)
        """
        best_model_name = max(self.model_scores, key=lambda x: self.model_scores[x]["cv_mean"])
        best_model = self.trained_models[best_model_name]
        
        logger.info(f"Melhor modelo: {best_model_name}")
        
        return best_model_name, best_model


def train_pipeline(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[Dict, Dict]:
    """
    Executar pipeline completo de treinamento.
    
    Args:
        X_train: Features de treinamento
        y_train: Target de treinamento
        
    Returns:
        Tupla (modelos_treinados, scores)
    """
    trainer = ModelTrainer()
    trainer.train_all_models(X_train, y_train)
    trainer.save_all_models()
    
    return trainer.trained_models, trainer.get_model_scores()


if __name__ == "__main__":
    try:
        df = load_all_data()
        df_engineered = engineer_all_features(df)
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess(df_engineered)
        X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(X, y)
        preprocessor.save_preprocessor()
        
        models, scores = train_pipeline(X_train, y_train)
        print("✓ Treinamento concluído com sucesso!")
    except Exception as e:
        print(f"Erro no pipeline de execução: {str(e)}")
