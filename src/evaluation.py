import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.svm import SVR

from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error

X_train = pd.read_csv("data/processed/X_train_svr.csv")
X_test = pd.read_csv("data/processed/X_test_svr.csv")

y_train = pd.read_csv("data/processed/y_train.csv")["Price"]
y_test = pd.read_csv("data/processed/y_test.csv")["Price"]

X_train_kmeans = pd.read_csv("data/processed/X_train_kmeans.csv")
X_test_kmeans = pd.read_csv("data/processed/X_test_kmeans.csv")

C_optimal = 500000
gamma_optimal = 0.1
epsilon_optimal = 100000

# SVR global

svr_global = SVR(
    kernel="rbf",
    C=C_optimal,
    gamma=gamma_optimal,
    epsilon=epsilon_optimal
)

svr_global.fit(X_train, y_train)

y_pred_global = svr_global.predict(X_test)

# K-Means

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

clusters_train = kmeans.fit_predict(X_train_kmeans)
clusters_test = kmeans.predict(X_test_kmeans)

# SVR par cluster

modeles = {}

y_pred_clusters = np.zeros(len(X_test))

for k in range(3):

    indices_train = clusters_train == k
    indices_test = clusters_test == k

    X_cluster = X_train[indices_train]
    y_cluster = y_train[indices_train]

    modele = SVR(
        kernel="rbf",
        C=C_optimal,
        gamma=gamma_optimal,
        epsilon=epsilon_optimal
    )

    modele.fit(X_cluster, y_cluster)

    modeles[k] = modele

    if indices_test.any():
        y_pred_clusters[indices_test] = modele.predict(
            X_test[indices_test]
        )

# Evaluation des performances

def evaluation(y_test, y_pred):

    return {
        "R2": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAPE": mean_absolute_percentage_error(y_test, y_pred)*100
    }

resultats = pd.DataFrame({
    "SVR global": evaluation(y_test, y_pred_global),
    "K-Means + SVR": evaluation(y_test, y_pred_clusters)
})

print("\nEffectifs des clusters du Test :")
print(pd.Series(clusters_test).value_counts().sort_index())

print("\nComparaison des performances sur le Test :")
print(resultats.round(4))

# Amelioration du RMSE

rmse_global = resultats.loc["RMSE", "SVR global"]
rmse_clusters = resultats.loc["RMSE", "K-Means + SVR"]

amelioration = (rmse_global - rmse_clusters) / rmse_global * 100

print("\nAmelioration du RMSE :", round(amelioration, 2), "%")

# Graphique SVR global

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred_global, alpha=0.4)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.xlabel("Prix reels")
plt.ylabel("Prix predits")
plt.title("SVR global - Test")
plt.grid()
plt.show()

# Graphique K-Means + SVR

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred_clusters, alpha=0.4)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.xlabel("Prix reels")
plt.ylabel("Prix predits")
plt.title("K-Means + SVR - Test")
plt.grid()
plt.show()

# Comparaison du RMSE

plt.figure(figsize=(7, 5))

plt.bar(
    ["SVR global", "K-Means + SVR"],
    [rmse_global, rmse_clusters],
    color=["steelblue", "orange"]
)

plt.ylabel("RMSE (AUD)")
plt.title("Comparaison des performances")
plt.grid(axis="y")
plt.show()