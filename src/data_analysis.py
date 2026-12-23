import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("data/raw/Melbourne_housing_FULL.csv")
data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
numeriques = data.select_dtypes("number")
variables = ["Rooms", "Price", "Distance", "Landsize", "BuildingArea", "YearBuilt"]
statistiques = numeriques[variables].describe()

print("Dimensions :", data.shape)
print(data.head(3))
data.info(memory_usage=False)
print()

print(statistiques.round(2))

comparaison = pd.DataFrame({
    "Moyenne": statistiques.loc["mean"],
    "Mediane": statistiques.loc["50%"]
})
comparaison["Ecart"] = comparaison["Moyenne"] - comparaison["Mediane"]
print(comparaison.round(2))

zeros = (numeriques == 0).sum()
print(zeros[zeros > 0])

manquants = data.isna().sum()
print(manquants[manquants > 0])

print(data.duplicated().sum())
print(data["Type"].value_counts())
print((data["Type"].value_counts(normalize=True) * 100).round(2))

fig, ax = plt.subplots(figsize=(10, 5))
manquants[manquants > 0].plot(kind="bar", ax=ax)
ax.set(title="Valeurs manquantes", xlabel="Variables",
       ylabel="Nombre de valeurs manquantes")
fig.tight_layout()

fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=data, x="Price", ax=ax)
ax.set(title="Distribution des prix", xlabel="Prix (AUD)", ylabel="Nombre de biens")
fig.tight_layout()

fig, axes = plt.subplots(3, 2, figsize=(10, 8))
sns.boxplot(data=data, y="Price", ax=axes[0, 0])
sns.boxplot(data=data, y="Landsize", ax=axes[0, 1])
sns.boxplot(data=data, y="BuildingArea", ax=axes[1, 0])
sns.boxplot(data=data, y="YearBuilt", ax=axes[1, 1])
sns.boxplot(data=data, y="Rooms", ax=axes[2, 0])
sns.boxplot(data=data, y="Distance", ax=axes[2, 1])
axes[0, 0].set(title="Prix", ylabel="Prix (AUD)")
axes[0, 1].set(title="Terrain", ylabel="Surface (m2)")
axes[1, 0].set(title="Surface construite", ylabel="Surface (m2)")
axes[1, 1].set(title="Annee de construction", ylabel="Annee")
axes[2, 0].set(title="Nombre de pieces", ylabel="Pieces")
axes[2, 1].set(title="Distance au centre", ylabel="Distance (km)")
fig.tight_layout()

fig, ax = plt.subplots(figsize=(7, 6))
correlations = data[["Price", "Rooms", "Distance", "Bedroom2", "Bathroom",
                     "Car", "Landsize", "BuildingArea", "YearBuilt"]].corr()
sns.heatmap(correlations, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set(title="Correlations de Pearson")
fig.tight_layout()

plt.show()

