import pandas as pd
df = pd.read_csv(r"C:\Users\Diana\Bioinformatyka\ML\dane_projekt1.csv")
print(df.describe())

from sklearn.model_selection import train_test_split

X = df.drop(columns=["Gene_ID", "Gene_Function"])
y = df["Gene_Function"]

X_train, X_temp, y_train, y_temp = train_test_split (X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print("\nTraining set:")
print(X_train.shape, y_train.shape)

print("\nValidation set:")
print(X_val.shape, y_val.shape)

print("\nTest set:")
print(X_test.shape, y_test.shape)
