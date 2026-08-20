import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv('house_price_prediction_dataset.csv')
print("\nDataset Head:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())
df.columns = df.columns.str.strip()

print("\nCleaned Column Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())
df = df.drop_duplicates()

price_columns = [
    col for col in df.columns
    if 'price' in col.lower()
]

print("\nPossible Price Columns:")
print(price_columns)

target_column = price_columns[0]
print("\nTarget Column Selected:", target_column)

y = df[target_column]
X = df.drop(columns=[target_column])

id_columns = []

for column in X.columns:
    column_lower = column.lower().replace(" ", "").replace("_", "")
    if column_lower in [
        'id',
        'houseid',
        'propertyid',
        'serialnumber',
        'index'
    ]:
        id_columns.append(column)
if len(id_columns) > 0:

    print("\nRemoving ID Columns:")
    print(id_columns)

    X = X.drop(columns=id_columns)

categorical_columns = X.select_dtypes(
    include=['object', 'category']
).columns

print("\nCategorical Columns:")
print(categorical_columns.tolist())

X = pd.get_dummies(
    X,
    columns=categorical_columns,
    drop_first=True
)

for column in X.columns:
    if X[column].isnull().any():
        X[column] = X[column].fillna(
            X[column].median()
        )

X = X.apply(
    pd.to_numeric,
    errors='coerce'
)
X = X.fillna(0)

print("\nFinal Feature Count:")
print(X.shape[1])

print("\nFinal Features:")
print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)
print("\nTesting Data Shape:")
print(X_test.shape)

model = LinearRegression()
model.fit(
    X_train,
    y_train
)
y_pred = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)
r2 = r2_score(
    y_test,
    y_pred
)

print("MODEL PERFORMANCE")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")

plt.figure(figsize=(10, 6))
plt.scatter(
    y_test,
    y_pred,
    alpha=0.6,
    label='Predicted'
)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    linewidth=2,
    label='Actual / Perfect Prediction'
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title(
    "Actual vs Predicted House Prices"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
plt.scatter(
    y_pred,
    residuals,
    alpha=0.6,
    label='Actual Residuals'
)

plt.axhline(
    y=0,
    color='red',
    linestyle='--',
    linewidth=2,
    label='Zero Residual'
)

plt.xlabel("Predicted House Price")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Predicted House Price vs Residuals")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()