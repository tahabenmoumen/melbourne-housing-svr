import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = pd.read_csv("data/processed/X_train_kmeans.csv")

inerties = []
silhouettes = []

K = range(2, 11)

for k in K:
    modele = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = modele.fit_predict(data)
    inerties.append(modele.inertia_)
    silhouettes.append(silhouette_score(data, labels))

resultats = pd.DataFrame({
    "K": K,
    "Inertie": inerties,
    "Silhouette": silhouettes
})
print(resultats.round(4).to_string(index=False))

plt.figure(figsize=(7, 4))
plt.plot(K, inerties, marker="o")
plt.xticks(K)
plt.xlabel("Nombre de clusters")
plt.ylabel("Inertie")
plt.title("Méthode du coude")
plt.grid()
plt.tight_layout()
plt.savefig("rapport/captures/kmeans_coude.png", dpi=160)

plt.figure(figsize=(7, 4))
plt.plot(K, silhouettes, marker="o")
plt.xticks(K)
plt.xlabel("Nombre de clusters")
plt.ylabel("Score de silhouette")
plt.title("Score de silhouette")
plt.grid()
plt.tight_layout()
plt.savefig("rapport/captures/kmeans_silhouette.png", dpi=160)

k_optimal = resultats.loc[resultats["Silhouette"].idxmax(), "K"]
print("\nK retenu selon la silhouette :", k_optimal)

modele = KMeans(n_clusters=int(k_optimal), random_state=42, n_init=10)
data["Cluster"] = modele.fit_predict(data)

print("\nEffectifs des clusters :")
print(data["Cluster"].value_counts().sort_index().to_string())

print("\nCentroïdes standardisés :")
print(data.groupby("Cluster").mean().round(2).to_string())

plt.figure(figsize=(7, 4))
for cluster in sorted(data["Cluster"].unique()):
    groupe = data[data["Cluster"] == cluster]
    plt.scatter(groupe["Distance"], groupe["Rooms"], s=9,
                alpha=0.35, label=f"Cluster {cluster}")
plt.xlabel("Distance standardisée")
plt.ylabel("Nombre de pièces standardisé")
plt.title("Segmentation des biens immobiliers")
plt.legend()
plt.tight_layout()
plt.savefig("rapport/captures/kmeans_clusters.png", dpi=160)

variables = ["Rooms", "Distance", "Bathroom", "Car"]
train = pd.read_csv("data/processed/train.csv", usecols=variables)
if len(train) != len(data):
    raise ValueError("Les deux fichiers Train ne correspondent pas.")

train["Cluster"] = data["Cluster"]

print("\nCaracteristiques moyennes par cluster :")
print(train.groupby("Cluster")[variables].mean().round(2).to_string())

data.to_csv("data/processed/train_clusters.csv", index=False)
plt.show()
