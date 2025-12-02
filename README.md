# Credit Card Default Prediction

A machine learning project for predicting credit card default risk using ensemble methods.

## 📊 Project Overview

This project builds and compares various machine learning models to predict whether a credit card holder will default on their payment next month. The analysis includes feature engineering, model training, and ensemble methods comparison.

## 🎯 Key Results

- **Best Model**: Stacking Ensemble
- **ROC-AUC Score**: 0.7680
- **Baseline (Gradient Boosting)**: 0.7696
- **Dataset**: 30,000 credit card holders with 23 features

### Model Performance Comparison

| Model | ROC-AUC Score |
|-------|---------------|
| Stacking Ensemble | 0.7680 |
| Gradient Boosting | 0.7696 |
| Voting Ensemble | 0.7393 |
| Weighted Average | 0.7393 |
| Simple Average | 0.7378 |
| Logistic Regression | 0.7049 |

## 📁 Project Structure

```
credit-default-prediction/
│
├── data/
│   └── credit_default.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_ensemble_methods.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── ensemble_methods.py
│
├── results/
│   ├── ensemble_comparison.png
│   └── model_metrics.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip or conda

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/credit-default-prediction.git
cd credit-default-prediction
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download the dataset and place it in the `data/` folder

### Usage

Run the Jupyter notebooks in order:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

Or run the complete pipeline:

```bash
python src/model_training.py
```

## 📈 Features

### Original Features
- Credit limit (LIMIT_BAL)
- Demographics: Sex, Education, Marriage, Age
- Payment status (PAY_0 to PAY_6)
- Bill amounts (BILL_AMT1 to BILL_AMT6)
- Payment amounts (PAY_AMT1 to PAY_AMT6)

### Engineered Features
- Total payment amount
- Average payment amount
- Maximum payment amount
- Average payment status
- Maximum payment delay
- Credit utilization ratio
- Payment consistency metrics

## 🔧 Methodology

1. **Data Preprocessing**
   - Handled missing values
   - Fixed data quality issues
   - Feature scaling using RobustScaler

2. **Feature Engineering**
   - Created 10 new features
   - Feature selection using chi-squared test
   - Selected top 15 features

3. **Model Training**
   - Logistic Regression
   - Random Forest
   - Gradient Boosting
   - Support Vector Machine

4. **Ensemble Methods**
   - Simple averaging
   - Weighted averaging
   - Voting classifier
   - Stacking ensemble (meta-learner)

## 📊 Key Insights

- **Class Imbalance**: 77.9% non-default, 22.1% default
- **Best Features**: Payment status history, credit utilization
- **Model Diversity**: Stacking ensemble slightly improves performance by learning optimal model weights
- **Trade-off**: Gradient Boosting alone is nearly as good with much less complexity

## 🛠️ Technologies Used

- **Python 3.8+**
- **scikit-learn**: Model training and evaluation
- **pandas**: Data manipulation
- **numpy**: Numerical computations
- **matplotlib/seaborn**: Visualization
- **jupyter**: Interactive development

## 📝 Future Improvements

- [ ] Add XGBoost and LightGBM models
- [ ] Implement hyperparameter tuning (GridSearchCV/RandomizedSearchCV)
- [ ] Add more diverse base models for ensemble
- [ ] Deploy model as REST API
- [ ] Create interactive dashboard for predictions
- [ ] Implement SHAP values for model interpretability

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- Inspiration from various Kaggle kernels and ML tutorials

