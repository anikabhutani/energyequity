#to run, make sure all required libraries are installed on the terminal

import joblib

pip install pandas numpy scikit-learn tensorflow folium flask
import pandas as pd
population_density_df = pd.read_csv("populationDensity.csv", skiprows = [0])

print (population_density_df.head())

f_clean = population_density_df.dropna()
print(f_clean.columns)

import statsmodels.api as sm

import pandas as pd
import statsmodels.api as sm

f_clean['Population Density (people per square km)'] = pd.to_numeric(
    f_clean['Population Density (people per square km)'], errors='coerce')

f_clean = f_clean.dropna(subset=['Population Density (people per square km)'])
f_clean['Country Code'] = f_clean['Country Code'].astype(str)

X = pd.get_dummies(f_clean['Country Code'], drop_first=True).astype(float)
y = f_clean['Population Density (people per square km)'].astype(float)
X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

import seaborn as sns
import matplotlib.pyplot as plt

corr_matrix = X.corr()
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=False, cmap="coolwarm", linewidths=0.5)
plt.show()

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
y_pred = model.predict(X_test)
print(f'R² Score: {r2_score(y_test, y_pred)}')
print(f'MAE: {mean_absolute_error(y_test, y_pred)}')
print(f'MSE: {mean_squared_error(y_test, y_pred)}')

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print(f'Linear Regression R²: {r2_score(y_test, y_pred_lr)}')

import pandas as pd
df_pop = pd.read_csv("populationDensity.csv", skiprows=1)
df_solar = pd.read_csv("solar_stats.csv")

df_pop.rename(columns={"Country Code": "Country Code"}, inplace=True)
df_solar.rename(columns={"ISO_A3": "Country Code"}, inplace=True)

print(df_pop.columns)
print(df_solar.columns)

set1 = set(df_pop["Country Code"].dropna().astype(str).str.strip())
set2 = set(df_solar["Country Code"].dropna().astype(str).str.strip())

only_in_file1 = set1 - set2
only_in_file2 = set2 - set1

print("Values only in file1:", only_in_file1)
print("Values only in file2:", only_in_file2)

df_merged = pd.merge(df_pop, df_solar, on="Country Code", how="inner")
df_merged = df_merged.dropna()

y = df_merged["Average practical potential \n(PVOUT Level 1, \nkWh/kWp/day), long-term"]

X = df_merged[["Population Density (people per square km)",
        "Average theoretical potential (GHI, kWh/m2/day), \nlong-term",
        "Average economic potential (LCOE, USD/kWh), 2018",
        "Average PV \nseasonality index, long-term",
        "Access to electricity\n(% of rural population), 2016"
       ]]

X = X.dropna()
y = y[X.index]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"R² Score: {r2}")
print(f"Mean Absolute Error: {mae}")
print(f"Mean Squared Error: {mse}")

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
y_pred = model.predict(X_test)
print(f'R² Score: {r2_score(y_test, y_pred)}')
print(f'MAE: {mean_absolute_error(y_test, y_pred)}')
print(f'MSE: {mean_squared_error(y_test, y_pred)}')

joblib.dump(model, "GWC_solar_energy_equity_model.pkl")

from flask import Flask, request, render_template

app = Flask(__name__)

model = joblib.load("GWC_solar_energy_equity_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    recommendation = ""
    if request.method == "POST":
        population_density = float(request.form["population_density"])
        grid_access = int(request.form["grid_access"])
        solar_irradiance = float(request.form["solar_irradiance"])
        wind_speed = float(request.form["wind_speed"])

        input_data = np.array([[population_density, grid_access, solar_irradiance, wind_speed]])

        prediction = model.predict(input_data)[0]

        if prediction == 1:
            recommendation = "Your region is classified as energy-poor. Solar power is a recommended option."
        else:
            recommendation = "Your region is not classified as energy-poor. Solar power may not be essential."

    return render_template("index.html", recommendation=recommendation)
