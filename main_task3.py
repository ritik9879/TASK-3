import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print('Loading housing.csv')
df = pd.read_csv('housing.csv')
df['bathrooms'].fillna(df['bathrooms'].median(), inplace=True)
df['location_score'].fillna(df['location_score'].median(), inplace=True)
X = df[['area','bedrooms','bathrooms','age','location_score']]
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression(); model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f'MAE: {mae:.2f}')
print(f'MSE: {mse:.2f}')
print(f'R2: {r2:.4f}')
with open('metrics.txt','w') as f: f.write(f'MAE: {mae:.2f}\nMSE: {mse:.2f}\nR2: {r2:.4f}\n')
print('Saved metrics.txt')
