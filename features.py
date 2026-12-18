import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-specific real estate features from raw inputs."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # Safely fill missing numeric bases before summing
        gr_liv = df["GrLivArea"].fillna(0)
        bsmt_sf = df["TotalBsmtSF"].fillna(0)
        full_bath = df["FullBath"].fillna(0)
        half_bath = df["HalfBath"].fillna(0)
        garage_cars = df["GarageCars"].fillna(0)

        df["TotalSF"] = gr_liv + bsmt_sf
        df["TotalBath"] = full_bath + 0.5 * half_bath
        df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
        df["YearsSinceRemodel"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
        df["HasBasement"] = (bsmt_sf > 0).astype(int)
        df["HasGarage"] = (garage_cars > 0).astype(int)

        # Drop raw year columns now represented by Age & YearsSinceRemodel
        return df.drop(columns=["YearBuilt", "YearRemodAdd", "YrSold"])