import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Wczytanie danych
df = pd.read_csv("projekt_dane3.csv")

# Podstawowa eksploracja danych
print(df.head())
print(df.info())
print(df.describe())

# Kodowanie danych tekstowych
for col in ["Gene", "Reference_Base", "Alternate_Base"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Dodanie długości sekwencji
df["Sequence_Length"] = df["DNA_Sequence"].apply(len)

# Usunięcie sekwencji DNA
df = df.drop("DNA_Sequence", axis=1)

# Podział na cechy i zmienną docelową
X = df.drop("Expression_Level", axis=1)
y = df["Expression_Level"]

# Podział na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Budowa modelu
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Predykcja
y_pred = model.predict(X_test)

# Ewaluacja
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# Ważność cech
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print(importance)
