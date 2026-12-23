import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import r2_score

print("\n1. Chargement des donnees")

X_train = pd.read_csv("data/processed/X_train_svr.csv")

y_train = pd.read_csv("data/processed/y_train.csv")["Price"]

print("X_train :", X_train.shape)
print("y_train :", y_train.shape)

print("\n2. Construction du modele SVR")

modele = SVR(
    kernel="rbf",
    C=100000,
    gamma="scale",
    epsilon=50000
)

print(modele)

print("\n3. Entrainement du modele")

modele.fit(X_train, y_train)

print("Entrainement termine")
print("Vecteurs supports :", len(modele.support_))

print("\n4. Prediction")

y_pred = modele.predict(X_train)

resultats = pd.DataFrame({
    "Prix reel": y_train,
    "Prix predit": y_pred
})

print(resultats.head(10).round(2))

print("\n5. Evaluation sur le Train")

mae = mean_absolute_error(y_train, y_pred)
mse = mean_squared_error(y_train, y_pred)
rmse = np.sqrt(mse)
mape = mean_absolute_percentage_error(y_train, y_pred)
r2 = r2_score(y_train, y_pred)

print("MAE :", round(mae, 2), "AUD")
print("RMSE :", round(rmse, 2), "AUD")
print("MAPE :", round(mape * 100, 2), "%")
print("MSE :", round(mse, 2), "AUD^2")
print("R2 :", round(r2, 4))

print("\n6. Visualisation des predictions")

plt.figure(figsize=(8, 6))

plt.scatter(y_train, y_pred, alpha=0.3)

minimum = min(y_train.min(), y_pred.min())
maximum = max(y_train.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red",
    linestyle="--"
)

plt.xlabel("Prix reels (AUD)")
plt.ylabel("Prix predits (AUD)")
plt.title("SVR initial - Donnees d'apprentissage")
plt.grid()
plt.tight_layout()
plt.savefig("rapport/captures/svr_initial_apprentissage.png", dpi=160)
plt.show()
