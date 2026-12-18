# 🏠 House Price Predictor & Renovation ROI Simulator

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)

An end-to-end Machine Learning project that predicts residential property prices and simulates the **Return on Investment (ROI)** of home renovations. Built to demonstrate clean **data preprocessing, domain-driven feature engineering, regularized linear regression (Ridge & Lasso), residual diagnostics, and production Scikit-Learn pipelines** deployed as an interactive web application.

🔗 **Live Demo:** https://home-value-insight.streamlit.app/

---

## ✨ Key Features

- **Real-Time Home Valuation:** Predicts market value based on 13 high-impact structural, quality, and neighborhood features, displaying an expected valuation range ($\pm \text{MAE}$).
- **Interactive Renovation ROI Simulator:** Lets homeowners test upgrades—such as adding living space, renovating a kitchen, adding a bathroom, or expanding a garage—and calculates **Value Added ($)**, **Net Profit/Loss**, and **ROI (%)** against estimated renovation costs.
- **Single-Upgrade Impact Breakdown:** Automatically compares 6 common renovations side-by-side using an interactive Plotly bar chart to identify which upgrade yields the highest value boost for a specific property.
- **Leakage-Free Production Pipeline:** Encapsulates custom feature engineering, missing-value imputation, scaling, encoding, and log-target transformation inside a single serialized Scikit-Learn `Pipeline` (`model.joblib`).

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python |
| **Data Manipulation** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn` (`Pipeline`, `ColumnTransformer`, `RidgeCV`, `LassoCV`, `TransformedTargetRegressor`) |
| **Visualization** | `matplotlib`, `seaborn`, `plotly` |
| **Web App & Deployment** | `streamlit`, `joblib`, Streamlit Community Cloud |
| **Exploration** | Jupyter Notebook |

---

## 📁 Project Structure

```text
house-price-predictor/
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # Exploratory analysis, Ridge vs. Lasso, & residual plots
├── features.py                    # Custom HouseFeatureEngineer transformer class
├── train.py                       # Production training script & evaluation metrics export
├── app.py                         # Interactive Streamlit web app & ROI simulator
├── model.joblib                   # Serialized Scikit-Learn Pipeline
├── model_metadata.json            # Stored neighborhoods, reference year, & test metrics
├── requirements.txt               # Project dependencies
├── .gitignore                     # Excludes virtual environments & cache files
└── README.md                      # Project documentation
```

---

## 🧠 Machine Learning Workflow

### 1. Dataset & Exploratory Data Analysis (EDA)
- **Dataset:** [Ames Housing Dataset](https://www.openml.org/d/42165) (1,460 residential property sales, 79 raw features), loaded via `sklearn.datasets.fetch_openml`.
- **Target Transformation:** Raw `SalePrice` exhibits strong positive skewness. Wrapping the regressor in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` normalizes the target distribution during training and automatically converts predictions back into dollars.
- **Outlier Removal:** Removed extreme leverage outliers (`GrLivArea > 4000` sq. ft. sold for `< $300,000`) identified through scatter analysis to prevent skewing linear regression coefficients.

### 2. Feature Engineering (`features.py`)
Using domain knowledge and Lasso coefficient analysis from the exploratory notebook, raw inputs are transformed into stronger predictive signals via `HouseFeatureEngineer`:
- **`TotalSF`**: Combined living area and basement square footage (`GrLivArea + TotalBsmtSF`)
- **`TotalBath`**: Weighted bathroom count (`FullBath + 0.5 * HalfBath`)
- **`HouseAge`**: Property age at time of sale (`YrSold - YearBuilt`)
- **`YearsSinceRemodel`**: Years elapsed since the last remodel (`YrSold - YearRemodAdd`)
- **`HasBasement` & `HasGarage`**: Binary availability flags

### 3. Preprocessing Pipeline (`train.py`)
All preprocessing runs inside a `ColumnTransformer` fitted strictly on the training split (80/20 split) to guarantee zero data leakage:
- **Numeric Features:** Median imputation (`SimpleImputer`) $\rightarrow$ `StandardScaler`
- **Ordinal Feature (`KitchenQual`):** Most-frequent imputation $\rightarrow$ `OrdinalEncoder` (`Po < Fa < TA < Gd < Ex`) $\rightarrow$ `StandardScaler`
- **Nominal Feature (`Neighborhood`):** Most-frequent imputation $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")`

### 4. Modeling & Diagnostics
- **Notebook Benchmark:** Compared `RidgeCV` (L2 regularization) and `LassoCV` (L1 regularization) across all 79 features to identify top predictors and simplify user inputs for deployment.
- **Production Model:** `RidgeCV` tuned across 50 log-spaced `alpha` values to handle multicollinearity among correlated housing features (e.g., `TotalSF`, `GrLivArea`, and `OverallQual`).
- **Residual Diagnostics:** Verified homoscedasticity and approximate normality of errors via *Residuals vs. Predicted* scatter plots and residual histograms in `01_eda_and_modeling.ipynb`.

---

## 📊 Model Performance (Test Set)

Evaluated on the held-out 20% test split using the 13 curated production features:

| Metric | Score | Description |
| :--- | :--- | :--- |
| **RMSE** | `[$24,273]` | Root Mean Squared Error (penalizes large errors) |
| **MAE** | `[$18,003]` | Mean Absolute Error (typical prediction margin) |
| **$R^2$ Score** | `[0.8933]` | Proportion of price variance explained by the model |

---

## 🚀 Getting Started Locally

### 1. Clone the repository
```bash
git clone https://github.com/<YOUR_USERNAME>/house-price-predictor.git
cd house-price-predictor
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Train the pipeline *(Optional — `model.joblib` is already included)*
```bash
python train.py
```
This trains the pipeline from scratch, prints test metrics, and regenerates `model.joblib` and `model_metadata.json`.

### 4. Run the Streamlit App
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501` to use the estimator and simulator.

---

## 🔮 Future Improvements

- [ ] **Prediction Intervals:** Implement `QuantileRegressor` or Conformal Prediction (`MAPIE`) for statistically backed lower/upper confidence bounds.
- [ ] **Explainability (SHAP):** Add per-prediction waterfall charts explaining exactly how each feature adds or subtracts from a specific home's baseline price.
- [ ] **Model Comparison Tab:** Benchmark Ridge Regression against XGBoost / LightGBM directly inside the app.
- [ ] **Inflation Adjustment:** Adjust historical Ames sale prices (2006–2010) to current market dollars using a regional Housing Price Index (HPI).

---

## 👤 Author

**Vritika**
- GitHub: [@vritmak](https://github.com/vritmak)