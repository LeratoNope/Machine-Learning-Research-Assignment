# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Part C: Data Preparation and Preprocessing
# MAGIC
# MAGIC ## Titanic Dataset Project
# MAGIC
# MAGIC This notebook demonstrates the essential data preparation and preprocessing steps required before building machine learning models. The Titanic dataset is used to explore, clean, transform, and prepare data for analysis.
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Import Libraries
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

import pandas as pd
import numpy as np
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load the Dataset
# MAGIC
# MAGIC The Titanic dataset is loaded using Seaborn. This dataset contains passenger information including age, fare, passenger class, gender, and survival status.

# COMMAND ----------

df = sns.load_dataset('titanic')

df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Explore the Dataset
# MAGIC
# MAGIC The dataset is explored to understand its structure, dimensions, data types, and missing values before any preprocessing is performed.
# MAGIC

# COMMAND ----------

print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Handle Missing Values
# MAGIC
# MAGIC Missing values can negatively affect machine learning models. The Age column contains missing values, which will be replaced using the median age. The median is chosen because it is less affected by outliers than the mean.

# COMMAND ----------

df['age'] = df['age'].fillna(df['age'].median())

print(df['age'].isnull().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Encode Categorical Data
# MAGIC
# MAGIC Machine learning algorithms require numerical input. The Sex column is converted into numeric values using Label Encoding.

# COMMAND ----------

encoder = LabelEncoder()

df['sex'] = encoder.fit_transform(df['sex'])

df[['sex']].head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Select Features and Target Variable
# MAGIC
# MAGIC The selected features will be used as input variables (X), while the Survived column will be used as the target variable (y).

# COMMAND ----------

X = df[['pclass', 'age', 'fare', 'sex']]

y = df['survived']

print(X.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Split the Dataset
# MAGIC
# MAGIC The dataset is divided into training and testing sets. An 80/20 ratio is used, where 80% of the data is used for training and 20% is reserved for testing.

# COMMAND ----------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Set:", X_train.shape)
print("Testing Set:", X_test.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Scale Numeric Features
# MAGIC
# MAGIC Feature scaling improves the performance of many machine learning algorithms. Age and Fare are scaled using StandardScaler. Scaling is performed after the train-test split to prevent data leakage.

# COMMAND ----------

scaler = StandardScaler()

X_train[['age', 'fare']] = scaler.fit_transform(
    X_train[['age', 'fare']]
)

X_test[['age', 'fare']] = scaler.transform(
    X_test[['age', 'fare']]
)

print(X_train.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conclusion
# MAGIC
# MAGIC The Titanic dataset was successfully prepared for machine learning. Missing values were handled, categorical data was encoded, numerical features were scaled, and the data was split into training and testing sets. These preprocessing steps create a clean and consistent dataset suitable for model development.