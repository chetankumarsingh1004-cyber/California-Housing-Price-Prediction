#  California Housing Price Prediction Using Machine Learning

An end-to-end Machine Learning project that predicts California house prices using housing and demographic data. The project focuses on data preprocessing, exploratory data analysis, feature engineering, and regression algorithms to estimate property values.

# Problem Statement

Estimating house prices accurately is challenging because property values depend on multiple factors, including location, median income, housing density, population, and housing characteristics.

The objective is to build a Machine Learning model that learns patterns from historical housing data and predicts median house values based on relevant features.

# Proposed Solution

This project uses Machine Learning regression techniques to predict California housing prices.

It includes data cleaning, feature engineering, and model training to identify relationships between housing characteristics and property values.

# Demo Link
Try the demo link - https://california-housing-price-prediction-6zxf.onrender.com


# Key Features

- Data Preprocessing: Handles missing values and prepares data for modeling.
- Exploratory Data Analysis: Analyzes housing patterns and feature relationships.
- Feature Engineering: Creates income categories from median income for better data analysis.
- Stratified Sampling: Uses StratifiedShuffleSplit to maintain representative income-category distributions in training and testing datasets.
- Regression Modeling: Applies Machine Learning algorithms to estimate house prices.
- Model Evaluation: Evaluates predictions using regression performance metrics.

# Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Type | Regression |


# Machine Learning Workflow

1. Data Collection: Load the California housing dataset.
2. Data Exploration: Understand dataset structure and feature distributions.
3. Data Cleaning: Handle missing values and prepare features.
4. Feature Engineering: Create income categories using median_income.
5. Stratified Train-Test Split:Apply StratifiedShuffleSplit with a test size of 20% and random state 42.
6. Data Preprocessing: Prepare numerical and categorical features.
7. Model Training: Train regression algorithms.
8. Model Evaluation: Evaluate predictions using regression metrics.

# Machine Learning Approach

The project explores regression-based Machine Learning techniques to understand and predict housing prices using historical data.

The models are trained to learn relationships between housing features and median house values.

# Project Objectives

- Understand real-world housing datasets.
- Perform effective data preprocessing and feature engineering.
- Apply stratified sampling for representative data splitting.
- Build regression models for house price prediction.
- Evaluate Machine Learning model performance.

# Future Improvements

- Experiment with advanced ensemble regression algorithms.
- Improve prediction accuracy through hyperparameter tuning.
- Develop a Flask-based web application for interactive house price prediction.
- Explore additional geographical and demographic features.

# Author

Chetan Kumar Singh

B.Tech – Artificial Intelligence and Data Science

GitHub: https://github.com/chetankumarsingh1004-cyber/California-Housing-Price-Prediction

---

⭐ If you find this project useful, consider giving the repository a star!
