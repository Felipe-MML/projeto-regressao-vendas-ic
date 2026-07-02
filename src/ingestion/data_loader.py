import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.train_df = None
        self.store_df = None
        self.merged_df = None
    
    def load_train_data(self, filename: str = "train.csv") -> pd.DataFrame:
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
        
        try:
            self.train_df = pd.read_csv(filepath, parse_dates=['Date'])
            logger.info(f"Dados de treinamento carregados: {self.train_df.shape}")
            
            if self.train_df.empty:
                raise ValueError("Arquivo de treinamento está vazio")
            
            return self.train_df
        except Exception as e:
            logger.error(f"Erro ao carregar train.csv: {str(e)}")
            raise
    
    def load_store_data(self, filename: str = "store.csv") -> pd.DataFrame:
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
        
        try:
            self.store_df = pd.read_csv(filepath)
            logger.info(f"Dados de lojas carregados: {self.store_df.shape}")
            
            if self.store_df.empty:
                raise ValueError("Arquivo de lojas está vazio")
            
            return self.store_df
        except Exception as e:
            logger.error(f"Erro ao carregar store.csv: {str(e)}")
            raise
    
    def merge_data(self) -> pd.DataFrame:
        if self.train_df is None or self.store_df is None:
            raise ValueError("Dados não foram carregados. Execute load_train_data() e load_store_data() primeiro.")
        
        try:
            self.merged_df = pd.merge(
                self.train_df,
                self.store_df,
                on="Store",
                how="left"
            )
            logger.info(f"Dados mesclados: {self.merged_df.shape}")
            return self.merged_df
        except Exception as e:
            logger.error(f"Erro ao fazer merge: {str(e)}")
            raise

    def transform_data(self) -> pd.DataFrame:
        if self.merged_df is None:
            raise ValueError("Dados não foram mesclados. Execute merge_data() primeiro.")

        try:
            self.merged_df['CompetitionDistance'] = self.merged_df['CompetitionDistance'].fillna(200000.0)

            cols_with_na_to_zero = [
                'CompetitionOpenSinceMonth', 
                'CompetitionOpenSinceYear', 
                'Promo2SinceWeek', 
                'Promo2SinceYear'
            ]
            self.merged_df[cols_with_na_to_zero] = self.merged_df[cols_with_na_to_zero].fillna(0).astype('int64')
            self.merged_df['PromoInterval'] = self.merged_df['PromoInterval'].fillna('0')

            boolean_features = ['Open', 'Promo', 'SchoolHoliday', 'Promo2']
            for col in boolean_features:
                self.merged_df[col] = pd.to_numeric(self.merged_df[col], errors='coerce').fillna(0).astype(bool)

            self.merged_df['SaleYear'] = self.merged_df['Date'].dt.year
            self.merged_df['SaleMonth'] = self.merged_df['Date'].dt.month
            self.merged_df['SaleDay'] = self.merged_df['Date'].dt.day
            self.merged_df['SaleWeekOfYear'] = self.merged_df['Date'].dt.isocalendar().week.astype('int64')

            self.merged_df['StateHoliday'] = self.merged_df['StateHoliday'].astype(str)
            categorical_features = ['StoreType', 'Assortment', 'StateHoliday', 'PromoInterval']
            for col in categorical_features:
                self.merged_df[col] = self.merged_df[col].astype('category')

            month_dictionary = {
                1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun', 
                7: 'Jul', 8: 'Aug', 9: 'Sept', 10: 'Oct', 11: 'Nov', 12: 'Dec'
            }
            self.merged_df['MonthInitials'] = self.merged_df['Date'].dt.month.map(month_dictionary)

            self.merged_df['IsActivePromo'] = self.merged_df.apply(
                lambda x: True if x['PromoInterval'] != '0' and x['MonthInitials'] in str(x['PromoInterval']).split(',') else False,
                axis=1
            )

            self.merged_df = self.merged_df.drop(columns=['MonthInitials'])

            logger.info("Transformações e tratativas aplicadas com sucesso.")
            return self.merged_df

        except Exception as e:
            logger.error(f"Erro ao transformar dados: {str(e)}")
            raise
    
    def validate_data(self) -> bool:
        if self.merged_df is None:
            logger.warning("Dados não foram mesclados/processados.")
            return False
        
        checks = {
            "Sem linhas": len(self.merged_df) > 0,
            "Sem colunas": len(self.merged_df.columns) > 0,
            "Store válido": self.merged_df["Store"].notna().all(),
            "Date válido": pd.to_datetime(self.merged_df["Date"], errors="coerce").notna().sum() == len(self.merged_df),
            "Sales válido": (self.merged_df["Sales"] >= 0).all() if "Sales" in self.merged_df.columns else True,
        }
        
        all_valid = all(checks.values())
        
        for check_name, result in checks.items():
            status = "✓" if result else "✗"
            logger.info(f"{status} {check_name}")
        
        return all_valid
    
    def get_data_info(self) -> Dict[str, Any]:
        if self.merged_df is None:
            return {}
        
        return {
            "shape": self.merged_df.shape,
            "columns": list(self.merged_df.columns),
            "dtypes": self.merged_df.dtypes.to_dict(),
            "missing_values": self.merged_df.isnull().sum().to_dict(),
            "stores_count": self.merged_df["Store"].nunique(),
            "date_range": {
                "start": str(self.merged_df["Date"].min()),
                "end": str(self.merged_df["Date"].max())
            }
        }
    
    def save_processed_data(self, output_dir: str = "data/processed", filename: str = "merged_data.csv") -> None:
        if self.merged_df is None:
            raise ValueError("Não há dados para salvar.")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        filepath = output_path / filename
        self.merged_df.to_csv(filepath, index=False)
        logger.info(f"Dados salvos com sucesso em: {filepath}")

    def load_processed_data(self, data_dir: str = "data/processed", filename: str = "merged_data.csv") -> pd.DataFrame:
        filepath = Path(data_dir) / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
        
        try:
            processed_df = pd.read_csv(filepath, parse_dates=['Date'])
            logger.info(f"Dados processados lidos com sucesso de: {filepath} ({processed_df.shape})")
            return processed_df
        except Exception as e:
            logger.error(f"Erro ao carregar dados processados: {str(e)}")
            raise


def load_all_data(train_path: str = "train.csv", 
                  store_path: str = "store.csv",
                  processed_dir: str = "data/processed",
                  processed_filename: str = "merged_data.csv") -> pd.DataFrame:
    loader = DataLoader("data/raw")
    
    loader.load_train_data(train_path)
    loader.load_store_data(store_path)
    
    loader.merge_data()
    loader.transform_data()
    
    if loader.validate_data():
        logger.info("Dados validados com sucesso")
    else:
        logger.warning("Dados contêm inconsistências")
    
    loader.save_processed_data(output_dir=processed_dir, filename=processed_filename)
    final_df = loader.load_processed_data(data_dir=processed_dir, filename=processed_filename)
    
    return final_df


if __name__ == "__main__":
    try:
        df_final = load_all_data()
        
        print("\nFluxo completo concluído com sucesso!")
        print("\nInformações do DataFrame Final:")
        print(df_final.info())
        
        print("\nPrimeiras linhas do DataFrame Final:")
        pd.set_option('display.max_columns', None)
        print(df_final.head())
        
    except Exception as e:
        print(f"Erro fatal na execução do pipeline: {str(e)}")