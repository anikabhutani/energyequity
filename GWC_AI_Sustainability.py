#to run, make sure all of the libraries are installed on the terminal

import pandas as pd
df_pop = pd.read_csv("populationDensity.csv", skiprows=1)
df_solar = pd.read_csv("solar_stats.csv")

df_pop.rename(columns={"Country Code": "Country Code"}, inplace=True)
df_solar.rename(columns={"ISO_A3": "Country Code"}, inplace=True)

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