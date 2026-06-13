import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Dane wejściowe

data = {
    'TP53_expr': [2.1, 8.5, 1.8, 6.2, 7.9, 3.1, 9.2, 2.8, 6.8, 4.3, 7.5, 3.6, 5.2, 8.1, 1.9, 3.7, 5.9, 2.2, 6.5, 7.8],
    'BRCA1_expr': [3.4, 7.2, 2.5, 6.1, 6.8, 4.0, 7.9, 3.9, 6.6, 4.2, 7.0, 4.1, 5.8, 7.3, 2.2, 3.8, 5.5, 3.0, 6.0, 7.1],
    'TF_motifs': [2, 6, 1, 4, 5, 2, 6, 3, 5, 3, 5, 2, 3, 6, 1, 3, 4, 2, 5, 5],
    'MYC_expr': [1.5, 4.8, 1.2, 3.9, 5.1, 2.0, 4.9, 1.8, 3.8, 2.4, 4.5, 2.2, 3.1, 4.7, 1.3, 2.5, 3.7, 1.6, 4.1, 5.0],
    'CDKN2A_expr': [0.8, 2.3, 0.6, 1.7, 2.5, 1.0, 2.4, 0.9, 1.8, 1.2, 2.1, 1.1, 1.6, 2.2, 0.7, 1.3, 1.9, 0.8, 2.0, 2.6],
    'Promoter_methylation': [70, 20, 85, 30, 25, 65, 15, 75, 35, 60, 18, 55, 40, 22, 80, 58, 33, 68, 28, 19],
    'Chromatin_accessibility': [0.35, 0.92, 0.25, 0.78, 0.89, 0.42, 0.94, 0.31, 0.74, 0.45, 0.90, 0.50, 0.63, 0.91, 0.22, 0.47, 0.70, 0.38, 0.81, 0.93],
    'Cancer_status': [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
}

df = pd.DataFrame(data)


# Przygotowanie danych

X = df.drop(columns='Cancer_status')
y = df['Cancer_status']


# Konfiguracje eksperymentów

test_sizes = [0.25, 0.40]

configs = [
    {
        "name": "Model bazowy",
        "hidden_layer_sizes": (8, 4),
        "activation": "relu",
        "max_iter": 1000
    },
    {
        "name": "Więcej neuronów",
        "hidden_layer_sizes": (16, 8),
        "activation": "relu",
        "max_iter": 2000
    },
    {
        "name": "Aktywacja tanh",
        "hidden_layer_sizes": (10, 5),
        "activation": "tanh",
        "max_iter": 1500
    }
]

results = []

# Testowanie modeli

for test_size in test_sizes:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42
    )

    for config in configs:

        print("\n" + "=" * 60)
        print(f"Model: {config['name']}")
        print(f"Test size: {test_size}")
        print(f"Neurony: {config['hidden_layer_sizes']}")
        print(f"Aktywacja: {config['activation']}")
        print(f"Iteracje: {config['max_iter']}")
        print("=" * 60)

        mlp = MLPClassifier(
            hidden_layer_sizes=config["hidden_layer_sizes"],
            activation=config["activation"],
            max_iter=config["max_iter"],
            random_state=42
        )

        mlp.fit(X_train, y_train)

        y_pred = mlp.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        conf_matrix = confusion_matrix(y_test, y_pred)

        print("Accuracy :", round(accuracy, 3))
        print("Precision:", round(precision, 3))
        print("Recall   :", round(recall, 3))
        print("F1-score :", round(f1, 3))

        results.append({
            "Podział testowy": test_size,
            "Model": config["name"],
            "Neurony": str(config["hidden_layer_sizes"]),
            "Aktywacja": config["activation"],
            "Iteracje": config["max_iter"],
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

   
        # Macierz pomyłek
     
        plt.figure(figsize=(5, 4))

        sns.heatmap(
            conf_matrix,
            annot=True,
            fmt='d',
            cmap='Purples',
            xticklabels=['Zdrowy', 'Rak'],
            yticklabels=['Zdrowy', 'Rak']
        )

        plt.xlabel('Przewidziana klasa')
        plt.ylabel('Rzeczywista klasa')
        plt.title(
            f"Macierz pomyłek\n"
            f"{config['name']} | test_size={test_size}"
        )

        plt.tight_layout()
        plt.show()


# Tabela wyników

results_df = pd.DataFrame(results)

print("\n\nPODSUMOWANIE WYNIKÓW")
print("=" * 100)
print(results_df)


# Wykres porównania metryk

results_df["Wariant"] = (
    results_df["Model"] +
    "\nTest=" +
    results_df["Podział testowy"].astype(str)
)

results_plot = results_df.melt(
    id_vars=["Wariant"],
    value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
    var_name="Metryka",
    value_name="Wartość"
)

plt.figure(figsize=(14, 6))

sns.barplot(
    data=results_plot,
    x="Wariant",
    y="Wartość",
    hue="Metryka",
    palette="Purples"
)

plt.ylim(0, 1.05)
plt.xlabel("Konfiguracja modelu")
plt.ylabel("Wartość metryki")
plt.title("Porównanie metryk dla różnych konfiguracji MLP")
plt.xticks(rotation=20)

plt.tight_layout()
plt.show()


# Wnioski

# 1. Przetestowano dwa podziały danych (75/25 oraz 60/40)
#    i trzy różne konfiguracje sieci neuronowej.
#
# 2. Wszystkie modele osiągnęły takie same wyniki:
#    Accuracy = 1.00
#    Precision = 1.00
#    Recall = 1.00
#    F1-score = 1.00
#
# 3. Zwiększenie liczby neuronów oraz zmiana funkcji
#    aktywacji z ReLU na tanh nie wpłynęły na wyniki modelu.
#
# 4. Zmiana podziału danych treningowych i testowych
#    również nie spowodowała zmian w skuteczności klasyfikacji.
#
# 5. Najlepszym wyborem jest model bazowy, ponieważ uzyskał
#    takie same wyniki jak bardziej złożone modele.
#
# 6. Otrzymane wyniki pokazują, że dane są łatwe do
#    sklasyfikowania, jednak zbiór danych jest bardzo mały
#    (20 próbek), dlatego wyniki należy interpretować ostrożnie.
#
