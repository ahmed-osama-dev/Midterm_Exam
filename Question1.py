
# Question 1

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Create dataset
data = {
    'Age': [22, 25, np.nan, 35, 40, 28, 50, 45, 30, np.nan],
    'Salary': [2500, 3000, 4000, np.nan, 6000, 3500, 8000, 7500, 4200, 5000],
    'Experience': [1, 2, 3, 8, 12, 4, 20, 15, 5, 7],
    'Purchased': [0, 0, 0, 1, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# 1. Identify all missing values
print("Missing Values:")
print(df.isnull().sum())

# 2. Replace missing numerical values using the median
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Salary'] = df['Salary'].fillna(df['Salary'].median())

print("\nData after filling missing values:")
print(df)

# 3. Detect outliers using the IQR method
for col in ['Age', 'Salary', 'Experience']:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print("\nOutliers in", col)
    print(outliers[col])

# 4. Normalize Age and Salary using MinMaxScaler
original_salary = df['Salary'].copy()

scaler = MinMaxScaler()

df[['Age', 'Salary']] = scaler.fit_transform(
    df[['Age', 'Salary']]
)

print("\nData after normalization:")
print(df)

# 5. Create a new feature using original salary
df['Salary_Per_Experience'] = original_salary / df['Experience']

print("\nData after creating new feature:")
print(df)

# 6. Separate input features and target variable
X = df.drop('Purchased', axis=1)
y = df['Purchased']

print("\nInput Features:")
print(X)

print("\nTarget Variable:")
print(y)

# 7. Explain why preprocessing is important

# Preprocessing is important because raw data often contains missing values,
# outliers, and features with different scales. Handling missing values allows
# algorithms to use all samples. Detecting outliers helps find errors or unusual
# values that may distort the model. Scaling prevents large-valued features such
# as Salary from dominating distance-based algorithms such as KNN and SVM.
# These steps improve data quality and usually improve model performance.
