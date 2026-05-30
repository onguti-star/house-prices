# house-prices
# 🏠 House Price Prediction using Random Forest Regressor

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=flat-square&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)
![Author](https://img.shields.io/badge/Author-Samwel%20Morara-purple?style=flat-square)

---

## 📌 Project Overview

This project builds a **Random Forest Regression model** to predict house sale prices based on lot area. The study follows a full data science pipeline — from loading and exploring the data, through feature scaling and model training, to systematic hyperparameter tuning using **GridSearchCV**.

The goal is to understand how strongly lot area predicts sale price and to optimise a Random Forest model through exhaustive parameter search across multiple configurations.

---

## 📂 Dataset

| Property | Detail |
|---|---|
| Source | Explore AI Public Data (GitHub) |
| URL | `https://raw.githubusercontent.com/Explore-AI/Public-Data/master/house_price_by_area.csv` |
| Records | 500 properties |
| Feature | `LotArea` (lot size in square units) |
| Target | `SalePrice` (property sale price) |

### Descriptive Statistics

| Statistic | LotArea | SalePrice |
|---|---|---|
| Mean | 794.5 | 2,450,961 |
| Std Dev | 356.7 | 760,951 |
| Min | 138 | 550,200 |
| Max | 2,376 | 5,142,116 |
| 25th Percentile | 503 | 1,878,424 |
| 75th Percentile | 1,056 | 2,953,876 |

---

## 🔬 Methodology

### Step 1 — Exploratory Data Analysis (EDA)

- Loaded the dataset and inspected shape, data types, and descriptive statistics
- Visualised the relationship between `LotArea` and `SalePrice` using a scatter plot
- Confirmed **no missing values** across all 500 records
- Observed a **positive but noisy** relationship between lot area and sale price — indicating that lot area alone has some predictive power but is not the sole driver of price

### Step 2 — Feature Definition

```python
X = df[['LotArea']]   # Feature — lot size
y = df['SalePrice']   # Target — sale price
```

### Step 3 — Feature Scaling (StandardScaler)

Applied `StandardScaler` to normalise the feature before modelling:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Scaling transforms the data to **mean = 0, std = 1**, which:
- Prevents features with larger ranges from dominating the model
- Improves convergence and comparability across features
- Is especially important when combining with distance-based or gradient-based algorithms

### Step 4 — Train/Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=6
)
```

| Split | Records |
|---|---|
| Training set (80%) | 400 |
| Test set (20%) | 100 |

### Step 5 — Baseline Random Forest Model

```python
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(random_state=6)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
```

### Step 6 — Hyperparameter Tuning (GridSearchCV)

Performed an exhaustive search across **36 parameter combinations** with **5-fold cross-validation**, totalling **180 fits**:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators':      [50, 100, 200],
    'max_depth':         [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf':  [1, 2]
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=6),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
```

---

## 📊 Results

### Best Hyperparameters Found

| Parameter | Best Value |
|---|---|
| `n_estimators` | 50 |
| `max_depth` | 10 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 2 |

### Model Performance

| Metric | Value |
|---|---|
| R² Score (test set) | 0.50 |
| Mean Squared Error (MSE) | 56.56 |

### Model Comparison

| Model | R² Score |
|---|---|
| Linear Regression | **0.96** ✅ Best |
| Random Forest (tuned) | 0.50 |
| Decision Tree | 0.34 |

---

## 💡 Key Insights

**Why does Linear Regression outperform Random Forest here?**

This is an important and instructive finding. When the relationship between a feature and target is largely **linear**, a simple Linear Regression model will almost always beat a complex ensemble like Random Forest. Random Forest is designed to capture **non-linear, complex patterns** — when those don't exist strongly in the data, it adds unnecessary complexity without benefit.

In this case:
- `LotArea` has a fairly linear relationship with `SalePrice`
- The dataset has only 500 records — too small for Random Forest to generalise well
- Random Forest risks **overfitting to noise** in small, single-feature datasets

**Key takeaway:** Model complexity should match data complexity. Always compare multiple models and let the data, not assumptions, guide the choice.

**What GridSearchCV taught us:**
- A shallower tree (`max_depth=10`) with more conservative leaf settings (`min_samples_leaf=2`, `min_samples_split=5`) prevented overfitting better than deeper, unconstrained trees
- Fewer trees (`n_estimators=50`) were sufficient — adding more trees didn't improve generalisation on this small dataset

---

## 📈 Visualisations Produced

| Plot | Purpose |
|---|---|
| Scatter plot — LotArea vs SalePrice | Shows the raw positive relationship between variables |
| Actual vs Predicted (scatter) | Points near the diagonal = accurate predictions; spread = prediction error |
| Residuals distribution (histogram + KDE) | Checks if errors are randomly distributed (good model) or show a pattern (bad model) |

---

## 🔮 Future Improvements

- [ ] Add more features — number of bedrooms, bathrooms, neighbourhood, year built, garage size
- [ ] Compare with XGBoost and LightGBM on a richer dataset
- [ ] Apply SHAP values to explain individual predictions
- [ ] Use a larger dataset (e.g. Kaggle House Prices: Advanced Regression Techniques)
- [ ] Build a simple web app using Flask where users can input lot area and get a predicted price
- [ ] Apply polynomial regression to capture any non-linearity in the lot area — sale price relationship

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Scatter plots and result visualisation |
| Scikit-Learn | StandardScaler, RandomForestRegressor, GridSearchCV, train_test_split |
| Jupyter Notebook | Interactive development environment |

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/onguti-star/data-science-projects.git
cd data-science-projects/house-prices
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the notebook
```bash
jupyter notebook random_forest.ipynb
```

### requirements.txt
```
pandas
numpy
matplotlib
scikit-learn
jupyter
```

---

## 📁 Project Structure

```
house-prices/
│
├── random_forest.ipynb     ← Main notebook (EDA + scaling + model + GridSearchCV)
├── README.md               ← This file
└── requirements.txt        ← Python dependencies
```

---

## 👤 Author

**Samwel Morara Onguti**
- 📧 Email: ongutimorara776@gmail.com
- 🌐 Portfolio: [manuallabor.gt.tc](https://manuallabor.gt.tc)
- 💼 GitHub: [github.com/onguti-star](https://github.com/onguti-star)
- 📍 Nairobi, Kenya
- 🎓 B.Sc. Mathematics & Computer Science — Multimedia University of Kenya (Expected 2027)
- 📜 ALX Africa Certified Data Scientist (2025–2026)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

*Built as part of ALX Africa Data Scientist certification — 2025/2026*
