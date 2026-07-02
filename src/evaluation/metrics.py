"""
Módulo de Avaliação e Métricas.

Este módulo fornece funcionalidades para calcular métricas de desempenho
e comparar modelos de regressão.

Autor: Pessoa 4 - Avaliação, API & Documentação
Data: 2024
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging
from typing import Dict, Tuple, Any
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsCalculator:
    
    @staticmethod
    def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
      
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        
        mse = mean_squared_error(y_true, y_pred)
        return np.sqrt(mse)
    
    @staticmethod
    def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
      
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def calculate_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
       
        return mean_squared_error(y_true, y_pred)
    
    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        
        metrics = {
            "mae": MetricsCalculator.calculate_mae(y_true, y_pred),
            "rmse": MetricsCalculator.calculate_rmse(y_true, y_pred),
            "mse": MetricsCalculator.calculate_mse(y_true, y_pred),
            "mape": MetricsCalculator.calculate_mape(y_true, y_pred),
            "r2": MetricsCalculator.calculate_r2(y_true, y_pred),
        }
        
        return metrics


class ModelComparison:
    
    def __init__(self):
        self.results = {}
    
    def evaluate_model(self, model_name: str, model: Any, 
                      X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
      
        logger.info(f"Avaliando {model_name}...")
        
        y_pred = model.predict(X_test)
        
        metrics = MetricsCalculator.calculate_all_metrics(y_test.values, y_pred)
        
        self.results[model_name] = metrics
        
        logger.info(f"  MAE: {metrics['mae']:.4f}")
        logger.info(f"  RMSE: {metrics['rmse']:.4f}")
        logger.info(f"  MAPE: {metrics['mape']:.4f}%")
        logger.info(f"  R²: {metrics['r2']:.4f}")
        
        return metrics
    
    def evaluate_all_models(self, models: Dict[str, Any], 
                           X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
     
        logger.info(f"Avaliando {len(models)} modelos...")
        
        for model_name, model in models.items():
            self.evaluate_model(model_name, model, X_test, y_test)
        
        return self.results
    
    def get_comparison_dataframe(self) -> pd.DataFrame:
        
        df = pd.DataFrame(self.results).T
        df = df.sort_values("r2", ascending=False)
        
        return df
    
    def get_best_model(self) -> Tuple[str, Dict]:
      
        best_model = max(self.results, key=lambda x: self.results[x]["r2"])
        
        logger.info(f"✓ Melhor modelo: {best_model} (R² = {self.results[best_model]['r2']:.4f})")
        
        return best_model, self.results[best_model]
    
    def save_results(self, filepath: str = "metrics/model_comparison.json") -> None:
       
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
      
        results_serializable = {
            model: {k: float(v) for k, v in metrics.items()}
            for model, metrics in self.results.items()
        }
        
        with open(filepath, "w") as f:
            json.dump(results_serializable, f, indent=4)
        
        logger.info(f"Resultados salvos em: {filepath}")
    
    def print_comparison(self) -> None:
        df = self.get_comparison_dataframe()
        
        print("\n" + "="*80)
        print("COMPARAÇÃO DE MODELOS")
        print("="*80)
        print(df.to_string())
        print("="*80 + "\n")


def evaluate_pipeline(models: Dict[str, Any], 
                     X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Dict, str]:
    
    comparator = ModelComparison()
    comparator.evaluate_all_models(models, X_test, y_test)
    comparator.print_comparison()
    comparator.save_results()
    
    best_model, _ = comparator.get_best_model()
    
    return comparator.results, best_model


if __name__ == "__main__":
    from src.models.model_trainer import train_pipeline
    from src.preprocessing.preprocessor import preprocess_pipeline
    from src.ingestion.data_loader import load_all_data
    
    try:
        df = load_all_data()
        X_train, X_test, y_train, y_test = preprocess_pipeline(df)
        models, _ = train_pipeline(X_train, y_train)
        results, best_model = evaluate_pipeline(models, X_test, y_test)
        print("✓ Avaliação concluída com sucesso!")
    except Exception as e:
        print(f"Erro: {str(e)}")