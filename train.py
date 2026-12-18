import json
import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from features import HouseFeatureEngineer

# Curated raw features used by both training and the Streamlit UI
SELECTED_FEATURES = [
    "Neighborhood",
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenQual",
    "Fireplaces",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
]


def main():
    print("Loading Ames Housing dataset...")
    housing = fetch_openml(name="house_prices", as_frame=True, parser="auto")
    df = housing.frame.copy()

    # Remove extreme outliers discovered in EDA
    df = df[~((df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000))].copy()

    X = df[SELECTED_FEATURES]
    y = df["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Columns available AFTER HouseFeatureEngineer runs
    numeric_features = [
        "OverallQual",
        "GrLivArea",
        "TotalBsmtSF",
        "GarageCars",
        "FullBath",
        "HalfBath",
        "BedroomAbvGr",
        "Fireplaces",
        "TotalSF",
        "TotalBath",
        "HouseAge",
        "YearsSinceRemodel",
        "HasBasement",
        "HasGarage",
    ]
    ordinal_features = ["KitchenQual"]
    nominal_features = ["Neighborhood"]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    ordinal_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                categories=[["Po", "Fa", "TA", "Gd", "Ex"]],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
        ("scaler", StandardScaler()),
    ])

    nominal_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("ord", ordinal_transformer, ordinal_features),
        ("nom", nominal_transformer, nominal_features),
    ])

    # Full end-to-end Pipeline
    model_pipeline = Pipeline([
        ("feature_eng", HouseFeatureEngineer()),
        ("preprocessor", preprocessor),
        (
            "regressor",
            TransformedTargetRegressor(
                regressor=RidgeCV(alphas=np.logspace(-2, 3, 50)),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
        ),
    ])

    print("Training pipeline...")
    model_pipeline.fit(X_train, y_train)

    # Evaluate
    preds = model_pipeline.predict(X_test)
    rmse = root_mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"Test RMSE: ${rmse:,.0f}")
    print(f"Test MAE:  ${mae:,.0f}")
    print(f"Test R²:   {r2:.4f}")

    # Save trained pipeline
    joblib.dump(model_pipeline, "model.joblib")

    # Save metadata for the Streamlit UI
    metadata = {
        "neighborhoods": sorted(df["Neighborhood"].dropna().unique().tolist()),
        "metrics": {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)},
        "reference_year": int(df["YrSold"].max()),
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Saved model.joblib and model_metadata.json successfully!")


if __name__ == "__main__":
    main()