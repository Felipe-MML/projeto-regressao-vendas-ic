import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import logging
import joblib
from pathlib import Path
from typing import Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Classe para pré-processamento de dados (Escalonamento e Codificação)."""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.categorical_features = []
        self.numeric_features = []
        
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Codifica variáveis categóricas usando LabelEncoder."""
        df_encoded = df.copy()
        
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        
        if 'Date' in categorical_cols:
            categorical_cols.remove('Date')
            
        logger.info(f"Codificando {len(categorical_cols)} variáveis categóricas...")
        
        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col].astype(str))
            else:
                if col in self.label_encoders:
                    df_encoded[col] = self.label_encoders[col].transform(df_encoded[col].astype(str))
                    
        if fit:
            self.categorical_features = categorical_cols
            
        return df_encoded

    def normalize_numeric_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Normaliza variáveis numéricas usando StandardScaler."""
        df_normalized = df.copy()
        
        numeric_cols = df_normalized.select_dtypes(include=[np.number]).columns.tolist()
        
        exclude_cols = ['Sales', 'Store', 'Date']
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        df_normalized[numeric_cols] = df_normalized[numeric_cols].fillna(0)
        
        logger.info(f"Normalizando {len(numeric_cols)} variáveis numéricas...")
        
        if fit:
            df_normalized[numeric_cols] = self.scaler.fit_transform(df_normalized[numeric_cols])
            self.numeric_features = numeric_cols
        else:
            df_normalized[numeric_cols] = self.scaler.transform(df_normalized[numeric_cols])
            
        return df_normalized

    def preprocess(self, df: pd.DataFrame, target_col: str = "Sales", fit: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """Executa o pipeline completo de pré-processamento."""
        logger.info("Iniciando pré-processamento...")
        df_processed = df.copy()
        
        df_processed = self.encode_categorical_features(df_processed, fit=fit)
        df_processed = self.normalize_numeric_features(df_processed, fit=fit)
        
        if target_col not in df_processed.columns:
            raise ValueError(f"Coluna alvo '{target_col}' não encontrada.")
            
        y = df_processed[target_col].copy()
        X = df_processed.drop(columns=[target_col])
        
        logger.info(f"Pré-processamento concluído: Features={X.shape}, Target={y.shape}")
        return X, y

    def train_test_split_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple:
        """Separa os dados em treino e teste."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        logger.info(f"Dados separados -> Treino: {X_train.shape[0]} linhas | Teste: {X_test.shape[0]} linhas")
        return X_train, X_test, y_train, y_test

    def save_preprocessor(self, filepath: str = "models_saved/preprocessor.pkl") -> None:
        """Salva os transformadores ajustados para uso em produção."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "scaler": self.scaler,
            "label_encoders": self.label_encoders,
            "categorical_features": self.categorical_features,
            "numeric_features": self.numeric_features
        }, filepath)
        logger.info(f"Preprocessador salvo com sucesso em: {filepath}")