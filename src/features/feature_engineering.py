import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.new_features = []

    def create_temporal_features(self) -> pd.DataFrame:
        if "Date" not in self.df.columns:
            return self.df

        self.df["Date"] = pd.to_datetime(self.df["Date"])
        self.df["Quarter"] = self.df["Date"].dt.quarter
        self.df["IsWeekend"] = (self.df["Date"].dt.dayofweek >= 5).astype(int)
        
        self.new_features.extend(["Quarter", "IsWeekend"])
        return self.df

    def create_lag_features(self, lag_days: int = 7) -> pd.DataFrame:
        if "Date" not in self.df.columns or "Sales" not in self.df.columns:
            return self.df

        self.df = self.df.sort_values(["Store", "Date"]).reset_index(drop=True)

        for lag in range(1, lag_days + 1):
            col_name = f"Sales_Lag_{lag}"
            self.df[col_name] = self.df.groupby("Store")["Sales"].shift(lag)
            self.new_features.append(col_name)

        return self.df

    def create_rolling_features(self, windows: list = [7, 14, 30]) -> pd.DataFrame:
        if "Date" not in self.df.columns or "Sales" not in self.df.columns:
            return self.df

        self.df = self.df.sort_values(["Store", "Date"]).reset_index(drop=True)

        for window in windows:
            mean_col = f"Sales_Rolling_Mean_{window}"
            std_col = f"Sales_Rolling_Std_{window}"
            
            self.df[mean_col] = self.df.groupby("Store")["Sales"].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            self.df[std_col] = self.df.groupby("Store")["Sales"].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
            self.new_features.extend([mean_col, std_col])

        return self.df

    def create_interaction_features(self) -> pd.DataFrame:
        if "Promo" in self.df.columns and "StoreType" in self.df.columns:
            if self.df["StoreType"].dtype.name == "category" or self.df["StoreType"].dtype == "O":
                store_type_codes = self.df["StoreType"].astype("category").cat.codes
            else:
                store_type_codes = self.df["StoreType"]
            self.df["Promo_StoreType"] = self.df["Promo"].astype(int) * store_type_codes
            self.new_features.append("Promo_StoreType")

        if "Customers" in self.df.columns and "Promo" in self.df.columns:
            self.df["Customers_Promo"] = self.df["Customers"] * self.df["Promo"].astype(int)
            self.new_features.append("Customers_Promo")

        if "Open" in self.df.columns and "StateHoliday" in self.df.columns:
            holiday_mask = (self.df["StateHoliday"] != "0").astype(int)
            self.df["Open_StateHoliday"] = self.df["Open"].astype(int) * holiday_mask
            self.new_features.append("Open_StateHoliday")

        return self.df

    def select_best_features(self, X: pd.DataFrame, y: pd.Series, k: int = 20) -> pd.DataFrame:
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols]
        
        selector = SelectKBest(f_regression, k=min(k, len(numeric_cols)))
        selector.fit(X_numeric, y)
        
        best_features = X_numeric.columns[selector.get_support()].tolist()
        return X[best_features]

    def engineer_features(self) -> pd.DataFrame:
        self.create_temporal_features()
        self.create_lag_features(lag_days=7)
        self.create_rolling_features(windows=[7, 14, 30])
        self.create_interaction_features()
        return self.df

    def get_feature_importance_info(self) -> dict:
        return {
            "total_features": len(self.df.columns),
            "new_features": len(self.new_features),
            "new_features_list": self.new_features
        }

def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    engineer = FeatureEngineer(df)
    df_engineered = engineer.engineer_features()
    return df_engineered