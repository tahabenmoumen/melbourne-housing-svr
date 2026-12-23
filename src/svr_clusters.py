import pandas as pd

from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error

import numpy as np

X_train = pd.read_csv("data/processed/X_train_svr.csv")
y_train = pd.read_csv("data/processed/y_train.csv")["Price"]

data = pd.read_csv("data/processed/train_clusters.csv")
clusters = data["Cluster"]

C_optimal = 500000
gamma_optimal = 0.1
epsilon_optimal = 100000

modeles = {}
resultats = []

for k in range(3):

    indices = clusters == k

    X_cluster = X_train[indices]
    y_cluster = y_train[indices]

    modele = SVR(
        kernel="rbf",
        C=C_optimal,
        gamma=gamma_optimal,
        epsilon=epsilon_optimal
    )

    modele.fit(X_cluster, y_cluster)

    modeles[k] = modele

    y_pred = modele.predict(X_cluster)

    resultats.append({
        "Cluster": k,
        "Effectif": len(X_cluster),
        "R2": r2_score(y_cluster, y_pred),
        "MAE": mean_absolute_error(y_cluster, y_pred),
        "MSE": mean_squared_error(y_cluster, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_cluster, y_pred)),
        "MAPE": mean_absolute_percentage_error(y_cluster, y_pred)*100
    })

resultats = pd.DataFrame(resultats)

print(resultats.round(4))
