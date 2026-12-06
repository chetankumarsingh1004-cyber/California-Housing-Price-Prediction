import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

#1. load the dataset
housing = pd.read_csv("housing.csv")

#2. Create a stratified test set
housing['income_cat']= pd.cut(housing["median_income"],
                              bins = [0.0,1.5,3.0,4.5,6.0, np.inf],
                              labels = [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits=1,test_size = 0.2, random_state=42)

for train_index, test_index in split.split(housing,housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)
    start_test_set = housing.loc[test_index].drop("income_cat", axis =1)

#3 we will work on the copy of trainig data

housing_labels = housing["median_house_value"].copy()
housing= housing.drop("median_house_value", axis =1)


print(housing, housing_labels)
#4 seperate numerical and categorical columns
num_attribs = housing.drop("ocean_proximity", axis =1 ).columns.tolist()

#5lets make the pipeline

#for numerical columns
num_pipline = Pipeline([
    ('imputer',SimpleImputer(strategy= "median")),
    ("scaler", StandardScaler())
])

#for categorial columns
cat_pipline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown= "ignore"))
])


# construct the full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_Pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs)
])

#6 Transform the data
housing_prpared = full_pipeline.fit_transform(housing)
print(housing_prpared)
