import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

df = pd.read_csv("house_prices.csv")
def preprocess_data(df):
    # Calculate the median of the 'condition' field and fill missing values in “condition” with it
    df['condition'] = df['condition'].fillna(df['condition'].median())
    return df
def split_data(x,y):
    # Split the data
    return train_test_split(X,y,test_size=0.2,random_state=42)
def train_data(x_train,y_train):
    # Create an instance of the LinearRegression model
    model = LinearRegression()
    # Fit the model
    model.fit(x_train, y_train)
    return model
df = preprocess_data(df)

# Display the first 5 rows of the DataFrame
df.head()
# Display column names and data types
df.info()
# Summary statistics of numerical columns
df.describe()
# Observe data types of df
df.dtypes
# Show where and how many missing values are in data set
df.isnull().sum()


# Display the DataFrame head (after filling in code in the above line)
df.head()
# Select relevant features and target variable
X = df[['sqft_living','bedrooms','bathrooms','floors']]
y = df['price']
# Check shape of features and target
print(f'Shape of X: {X.shape}')
print(f'Shape of y: {y.shape}')

X_train, X_test, y_train, y_test = split_data(x,y)


# Check shape of splits
print(f'Shape of X_train: {X_train.shape}')
print(f'Shape of X_test: {X_test.shape}')

model = train_data(X_train, y_train)

y_pred = model.predict(X_test)

# Calculate the Mean Squared Error (MSE)
mse = mean_squared_error(y_test, y_pred)
# Calculate the R-squared value
r_squared = r2_score(y_test, y_pred)
# Calculate the Mean Absolute Error (MAE)
mae = mean_absolute_error(y_test, y_pred)

# Test values (provided for you)
print(f"Your Mean Squared Error (MSE): {mse}")

print(f"Your R-squared: {r_squared}")

print(f"Your Mean Absolute Error (MAE): {mae}")

# Check residual stats -- y test values minus y predicted values
residuals = y_test - y_pred

print(f'Residual mean: {residuals.mean()}')

print(f'Residual std deviation: {residuals.std()}')

coefficients = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
comparison = pd.DataFrame({"Actual:": y_test, "Predicted:": y_pred})
print(comparison.head())