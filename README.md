# House Price Predictor

A machine learning project that estimates the sale price of a house based on its size, quality, location, and other physical attributes. Built and tested using both a synthetic dataset and the real Ames Housing dataset (2,928 properties).

## What This Project Does

You give the model details about a property and it returns an estimated sale price in dollars. This is a regression problem — the model predicts a continuous number rather than a category.

For example, a house with 1,800 sq ft, 3 bedrooms, a location score of 7.5, and 10 years of age gets an estimated price of **$307,964**.

Three models are trained and compared: Linear Regression, Random Forest, and Gradient Boosting. The best model is then tuned using GridSearchCV.

## Project Structure

```
ml_house_price_predictor/
│
├── house_price_predictor.ipynb   # Full notebook with all sections
├── ames_dataset/
│   └── AmesHousing.csv           # Ames Housing dataset
├── requirements.txt
└── README.md
```

## How to Run It

**Option 1 — Google Colab**

1. Upload the notebook and the `ames_dataset` folder to [colab.research.google.com](https://colab.research.google.com)
2. Run all cells from top to bottom

**Option 2 — Local (VS Code or Jupyter)**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
jupyter notebook house_price_predictor.ipynb
```

## Datasets

**Phase 1 — Synthetic dataset**

300 house records generated with NumPy. Each record has size, bedrooms, location score, and house age. The price is derived from a weighted formula with added noise to simulate realistic variation.

| Column | Description |
|---|---|
| `size_sqft` | Floor area in square feet (500–3500) |
| `bedrooms` | Number of bedrooms (1–6) |
| `location_score` | Neighborhood desirability rating (1–10) |
| `house_age` | Age of the property in years (1–50) |
| `price` | Sale price in dollars (target) |

**Phase 2 — Ames Housing dataset**

Real sale records for 2,928 residential properties in Ames, Iowa, USA. Source: [Kaggle — Ames Housing Dataset](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset). Originally published for use in data science education as a modern alternative to the Boston Housing dataset.

Features used after selection and engineering:

| Column | Description |
|---|---|
| `size_sqft` | Above-ground living area in sq ft |
| `bedrooms` | Bedrooms above ground |
| `bathrooms` | Full bathrooms |
| `quality_score` | Overall material and finish quality (1–10) |
| `garage_cars` | Garage capacity in car spaces |
| `basement_sqft` | Total basement area in sq ft |
| `house_age` | Derived from year built (2010 − year_built) |

## Results

**Phase 1 — Synthetic dataset (Gradient Boosting):**

| Metric | Value |
|---|---|
| MAE | $16,240 |
| RMSE | $19,428 |
| R² | 0.9594 |

Feature importance showed that `size_sqft` was by far the strongest predictor (0.88), with `location_score` and `house_age` contributing far less — consistent with how the synthetic data was designed.

**Phase 2 — Model comparison on Ames Housing data:**

| Model | MAE | R² |
|---|---|---|
| Linear Regression | $25,546 | 0.8003 |
| Random Forest | $20,112 | 0.8513 |
| Gradient Boosting | $18,857 | 0.8607 |

Gradient Boosting performed best across both metrics.

**After tuning with GridSearchCV:**

Best parameters found: `learning_rate=0.05`, `max_depth=3`, `n_estimators=200`

| Metric | Value |
|---|---|
| MAE | $19,186 |
| R² (cross-validated) | 0.8834 |
| R² (test set) | 0.8695 |

The tuned model explains 87% of the variation in house prices on unseen data, with an average prediction error of about $19,000 on properties ranging from $12,789 to $755,000.

## What I Learned

- How regression differs from classification and when to use each
- How to use `StandardScaler` to normalize features for Linear Regression
- How to interpret MAE, RMSE, and R² as evaluation metrics
- How to engineer new features from existing columns (house age from year built)
- How to compare multiple models fairly on the same dataset
- How GridSearchCV searches for better hyperparameters using cross-validation

## Libraries Used

- [pandas](https://pandas.pydata.org/) — data handling
- [NumPy](https://numpy.org/) — dataset generation
- [scikit-learn](https://scikit-learn.org/) — model training, evaluation, and tuning
- [matplotlib](https://matplotlib.org/) — plotting
- [seaborn](https://seaborn.pydata.org/) — visualizations

## License

This project is open source and free to use.