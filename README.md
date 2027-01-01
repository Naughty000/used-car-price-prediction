# Used Car Price Prediction: End-to-End Machine Learning Project

This is my submission for Task 03 of the Devixo Solutions AI/ML Internship Program. I took a real used car dataset, prepared it, compared six models, tuned the best ones and saved the winner, to answer a simple question: what price should a used car sell for?

Notebook: [src/used_car_price_prediction.ipynb](src/used_car_price_prediction.ipynb) (you can also [open it in Colab](https://colab.research.google.com/github/Naughty000/used-car-price-prediction/blob/main/src/used_car_price_prediction.ipynb))
Report: [view online](https://docs.google.com/viewer?url=https://github.com/Naughty000/used-car-price-prediction/raw/main/report/Task_03_Report.pdf) | [download PDF](https://github.com/Naughty000/used-car-price-prediction/raw/main/report/Task_03_Report.pdf)
Live app: [used-car-price-prediction-by-arooj.streamlit.app](https://used-car-price-prediction-by-arooj.streamlit.app/) (code: [app/app.py](app/app.py))


## Demo Vedio
https://github.com/user-attachments/assets/79767c82-4c04-435e-a88c-bdc9c4bd5ccb

## At a glance

| | |
|---|---|
| Dataset | Vehicle dataset from CarDekho (Kaggle) |
| Size | 8,128 listings in the raw file, 6,718 after cleaning |
| Target | `selling_price` in Indian rupees (regression) |
| Best model | Tuned XGBoost |
| Test R2 | 0.907 |
| Mean absolute error | Rs 70,790 |
| Predictions within 20% of the real price | 73.9% |
| Tools | Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib, Pickle, Streamlit, Plotly |

## Contents

1. [Dataset](#dataset)
2. [Workflow](#workflow)
3. [Data preparation](#data-preparation)
4. [Model development](#model-development)
5. [Model optimization](#model-optimization)
6. [Model selection](#model-selection)
7. [Results](#results)
8. [Prediction app](#prediction-app)
9. [Limitations](#limitations)
10. [Future improvements](#future-improvements)
11. [Running it](#running-it)
12. [What is in the repository](#what-is-in-the-repository)

## Dataset

I used the [Vehicle dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho), file `Car details v3.csv`. It has 8,128 rows and 13 columns, well above the 3,000-row minimum. Each row is one used car listing.

<details>
<summary>Columns</summary>

| Column | Meaning |
|---|---|
| name | Full car name |
| year | Year of manufacture |
| selling_price | Listed price in rupees (target) |
| km_driven | Kilometres driven |
| fuel | Diesel, Petrol, CNG or LPG |
| seller_type | Individual, Dealer or Trustmark Dealer |
| transmission | Manual or Automatic |
| owner | Owner history |
| mileage | kmpl, or km/kg for CNG and LPG |
| engine | Engine size in CC |
| max_power | Maximum power in bhp |
| torque | Torque, in Nm or kgm |
| seats | Number of seats |

</details>

## Workflow

`load -> remove duplicates -> clean -> engineer features -> split -> pipeline (impute, scale, encode, select) -> train -> tune -> cross-validate -> save -> app`

## Data preparation

| Problem | What I did | Why |
|---|---|---|
| 1,202 duplicate rows (14.8%) | Removed them | A copy in both training and test sets would inflate the score |
| Units stored inside text | Extracted the numbers | Models need numbers |
| Torque written in Nm, kgm or both | Converted to Nm | One unit for the column |
| Mileage or power of 0 | Treated as missing | 0 means unknown |
| 208 rows with every specification missing | Removed them | Nothing to estimate from |
| 17 values still missing | Median, inside the pipeline | Learned from training rows only |

**Feature engineering:** `brand`, `car_age`, `km_per_year`, `bhp_per_litre` and `owner_rank`.

**Feature selection:** no two numeric features had a correlation of 0.85 or more. Mutual information was highest for maximum power, torque and power per litre. The number of features was also tuned with `SelectKBest`, and all tuned models kept all 38 encoded features.

**Scaling:** numeric columns use `StandardScaler` and categories are one-hot encoded. The data was split 80/20 (5,374 and 1,344 rows) before anything was fitted.

The price is heavily skewed, so the models predict its logarithm.

<table>
<tr>
<td><img src="images/price_distribution.png" width="440"><br>Price before and after the log transform</td>
<td><img src="images/missing_values.png" width="440"><br>Missing values in the raw data</td>
</tr>
<tr>
<td><img src="images/engineered_features.png" width="440"><br>Price against age and brand</td>
<td><img src="images/feature_correlation.png" width="440"><br>Correlation between numeric features</td>
</tr>
<tr>
<td colspan="2"><img src="images/feature_selection_mi.png" width="600"><br>Mutual information with log price</td>
</tr>
</table>

## Model development

Six models, all in the same pipeline. Linear Regression is there as a simple reference.

| Model | Test R2 | MAE (Rs) | RMSE (Rs) | Median % error | CV R2 |
|---|---|---|---|---|---|
| XGBoost | 0.905 | 69,803 | 129,234 | 11.1 | 0.907 |
| Random Forest | 0.886 | 73,416 | 141,853 | 11.6 | 0.905 |
| Gradient Boosting | 0.895 | 73,445 | 136,098 | 11.7 | 0.904 |
| Linear Regression | 0.864 | 89,638 | 154,640 | 15.5 | 0.879 |
| SVM (SVR) | 0.889 | 76,430 | 139,750 | 12.6 | 0.841 |
| Decision Tree | 0.843 | 88,701 | 166,360 | 14.0 | 0.834 |

<table>
<tr>
<td><img src="images/model_comparison.png" width="440"><br>R2 and error by model</td>
<td><img src="images/actual_vs_predicted.png" width="440"><br>Actual against predicted price</td>
</tr>
</table>

## Model optimization

**Hyperparameter tuning** used `RandomizedSearchCV` (12 combinations per model, 5-fold).

| Model | Test R2 before / after | MAE before / after (Rs) | CV R2 after |
|---|---|---|---|
| Random Forest | 0.886 / 0.885 | 73,416 / 73,243 | 0.905 |
| Gradient Boosting | 0.895 / 0.901 | 73,445 / 71,639 | 0.908 |
| XGBoost | 0.905 / 0.907 | 69,803 / 70,790 | 0.911 |

The gains are small. For XGBoost, R2 improved slightly while the average error became about Rs 1,000 worse.

**Cross-validation** of the final model with a new shuffle gave R2 of 0.905 ± 0.040 (folds from 0.828 to 0.938).

**Feature importance:** shuffling `car_age` lowers test R2 by 0.480, `max_power` by 0.219 and `torque_nm` by 0.170.

<table>
<tr>
<td><img src="images/tuning_comparison.png" width="440"><br>Before and after tuning</td>
<td><img src="images/error_distribution.png" width="440"><br>Percentage error (XGBoost before tuning)</td>
</tr>
<tr>
<td><img src="images/feature_importance.png" width="440"><br>Features the model used most</td>
<td><img src="images/permutation_importance.png" width="440"><br>Permutation importance</td>
</tr>
</table>

## Model selection

I chose the tuned **XGBoost** by its cross-validated R2, so the test set did not decide. It also has the best test scores of the tuned models. The lead is narrow: before tuning, the three tree ensembles were within 0.003 of each other.

Best settings: `n_estimators=500`, `learning_rate=0.1`, `max_depth=3`, `subsample=0.85`, `colsample_bytree=0.8`, `min_child_weight=3`.

The whole pipeline is saved as `models/best_model.joblib` and `models/best_model.pkl`, so it takes car details and returns a price.

## Results

| Measure (test set) | Value |
|---|---|
| R2 | 0.907 |
| Mean absolute error | Rs 70,790 |
| Root mean squared error | Rs 128,336 |
| Median percentage error | 11.4% |
| Within 20% of the real price | 73.9% |

## Prediction app

Live app: [open it here](https://used-car-price-prediction-by-arooj.streamlit.app/). Free apps go to sleep when unused, so the first load can take a little while.

The Streamlit app has three tabs: **Estimate a price**, **Model performance** and **How it works**.

<img src="images/app_estimate.png" width="800"><br>Estimate a price: the input form

<img src="images/code_streamlit_app.png" width="800"><br>The result, with charts for year and kilometres

<table>
<tr>
<td><img src="images/app_model_performance.png" width="440"><br>Model performance</td>
<td><img src="images/app_how_it_works.png" width="440"><br>How it works</td>
</tr>
</table>

## Limitations

- Listings go up to model year 2020 and car age is counted from 2021, so prices today may be quite different.
- The data is from one Indian marketplace and should not be used to price cars elsewhere.
- Condition, accident history, colour and exact variant are not used.
- Predictions do not always behave logically. The estimate sometimes goes up when the kilometres increase.
- Only exact duplicates were removed, so near-identical listings may remain.
- One train/test split and a small hyperparameter search.

## Future improvements

- Train on newer and local listings.
- Use the model name or variant, not only the brand.
- Keep similar listings together when splitting the data.
- Add monotonic constraints so more kilometres cannot raise the price.
- Run a larger search, and add a prediction interval.

## Running it

To use the notebook, open it in Colab with the link at the top and choose *Runtime, Run all*. Tuning is the slow step.

You can use the [live app](https://used-car-price-prediction-by-arooj.streamlit.app/) without installing anything. To run it on your own machine (the models were trained with Python 3.13):

```bash
git clone https://github.com/Naughty000/used-car-price-prediction.git
cd used-car-price-prediction
pip install -r app/requirements.txt xgboost-cpu==3.4.1
streamlit run app/app.py
```


## What is in the repository

```
used-car-price-prediction/
  dataset/    car_details_v3.csv
  src/        used_car_price_prediction.ipynb and car_features.py
  images/     charts and screenshots
  results/    result tables (CSV and JSON)
  models/     saved models and metadata
  app/        app.py and requirements.txt
  report/     Task_03_Report.pdf
  README.md
```

## Author

Arooj Abbas, AI/ML internship at Devixo Solutions
GitHub: [Naughty000](https://github.com/Naughty000)
