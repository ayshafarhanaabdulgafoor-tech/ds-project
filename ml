import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
df = pd.read_csv('/content/Amazon.csv')
df = df.drop(
    ['OrderID', 'CustomerID', 'CustomerName', 'ProductID', 'SellerID'],
    axis=1
)
df['OrderDate'] = pd.to_datetime(df['OrderDate'], errors='coerce')
df['OrderYear'] = df['OrderDate'].dt.year
df['OrderMonth'] = df['OrderDate'].dt.month
df['OrderDay'] = df['OrderDate'].dt.day
df['OrderWeekday'] = df['OrderDate'].dt.weekday
df = df.drop('OrderDate', axis=1)
df.isna().sum()
df.duplicated().sum()
num_cols = df.select_dtypes(include=['number']).columns.to_list()
cat_cols = df.select_dtypes(include=['object']).drop('ProductName', axis=1).columns.to_list()
columns = 3
rows = (len(num_cols) + columns - 1) // columns

fig, axes = plt.subplots(rows, columns, figsize=(5*columns, 4*rows))
axes = axes.flatten()

plt.suptitle('Histograms - Numerical Columns')

for i, col in enumerate(num_cols):
    sns.histplot(df[col], bins=30, kde=True, ax=axes[i])
    axes[i].set_title(f'Distribution of {col}')

for ax in axes[len(num_cols):]:
    ax.set_visible(False)
plt.tight_layout()
plt.show()
Q1 = df[num_cols].quantile(0.25)
Q3 = df[num_cols].quantile(0.75)
IQR = Q3 - Q1

outlier_mask = ((df[num_cols] < (Q1 - 1.5*IQR)) | (df[num_cols] > (Q3 + 1.5*IQR))).any(axis=1)
outlier_mask.sum()
skew = df[num_cols].skew()
kurt = df[num_cols].kurtosis()

pd.DataFrame({'Skewness': skew, 'Kurtosis': kurt})
columns = 3
rows = (len(cat_cols) + columns - 1) // columns

fig, axes = plt.subplots(rows, columns, figsize=(5*columns, 4*rows))
axes = axes.flatten()

plt.suptitle('Countplots - Numerical Columns')

for i, col in enumerate(cat_cols):
    sns.countplot(y=df[col], ax=axes[i], palette='Set2')
    axes[i].set_title(f'Distribution of {col}')

for ax in axes[len(cat_cols): ]:
    ax.set_visible(False)
    plt.title('Spread of Total Amount')

sns.violinplot(df['TotalAmount'], color='skyblue')

plt.show()
plt.figure(figsize=(12,9))

sns.heatmap(df[num_cols].corr(), annot=True, linewidth=0.9, cmap='YlOrRd')

plt.title('Correlation Matrix')

plt.show()
x_cols = [col for col in num_cols if col != 'TotalAmount']
y = 'TotalAmount'

columns = 3
rows = (len(x_cols) + columns - 1) // columns

fig, axes = plt.subplots(rows, columns, figsize=(5*columns, 4*rows))
axes = axes.flatten()

for i, x in enumerate(x_cols):
    sns.scatterplot(data=df.sample(4500), x=x, y=y, ax=axes[i])
    axes[i].set_title(f'{x} on {y}')

for ax in axes[len(x_cols): ]:
    ax.set_visible(False)
plt.tight_layout()
plt.show()
X = df.drop('TotalAmount', axis=1)
y = df['TotalAmount']

num_cols = X.select_dtypes(include=['number']).columns
cat_cols = X.select_dtypes(include=['object']).columns

preprocessor = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ('num', StandardScaler(), num_cols)
])

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    objective="reg:squarederror",
    random_state=42
)
pipeline = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('xgb', model)
])

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42
)

pipeline.fit(X_train, y_train)

prediction = pipeline.predict(X_val)

r2_score(y_val, prediction), mean_absolute_error(y_val, prediction)
