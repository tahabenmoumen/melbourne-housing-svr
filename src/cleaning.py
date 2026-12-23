from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit

data = pd.read_csv("data/raw/Melbourne_housing_FULL.csv")

data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")

dimensions_initiales = data.shape

print("\nDimensions initiales :", dimensions_initiales)


print("\n1. Traitement des doublons")

print("Doublons avant :", data.duplicated().sum())

data = data.drop_duplicates(ignore_index=True)

print("Doublons apres :", data.duplicated().sum())
print("Dimensions :", data.shape)


print("\n2. Traitement des prix manquants")

print("Prix manquants avant :", data["Price"].isna().sum())

data = data.dropna(subset=["Price"])

print("Prix manquants apres :", data["Price"].isna().sum())
print("Dimensions :", data.shape)

groupes = (data["Suburb"].str.strip().str.lower() + " | "
           + data["Address"].str.strip().str.lower().str.replace(r"\s+", " ", regex=True))

print("\n3. Suppression des colonnes")

colonnes = ["Address", "BuildingArea", "YearBuilt"]

print("Dimensions avant :", data.shape)

data = data.drop(columns=colonnes)

print("Colonnes supprimees :", colonnes)
print("Dimensions apres :", data.shape)


print("\n4. Verification des valeurs nulles")

numeriques = data.select_dtypes("number")

zeros = (numeriques == 0).sum()

print(zeros[zeros > 0])

print(data.loc[data["Landsize"] == 0,
               ["Type", "Rooms", "Landsize"]].head(10))


print("\n5. Verification des valeurs atypiques")

variables = ["Price", "Landsize", "Rooms", "Distance"]

print(data[variables].describe().round(2))

print(data.loc[data["Price"] > 5000000,
               ["Type", "Rooms", "Price"]].head(10))

print(data.loc[data["Landsize"] > 10000,
               ["Type", "Rooms", "Landsize"]].head(10))

print(data.loc[data["Rooms"] > 7,
               ["Type", "Rooms", "Price"]].head(10))

print(data.loc[data["Distance"] > 25,
               ["Suburb", "Distance", "Price"]].head(10))

print("Surfaces negatives :", (data["Landsize"] < 0).sum())

data.loc[data["Landsize"] < 0, "Landsize"] = np.nan


print("\n6. Separation des donnees")

separation = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
indices_train, indices_test = next(separation.split(data, groups=groupes))
train = data.iloc[indices_train].copy()
test = data.iloc[indices_test].copy()
communs = set(groupes.iloc[indices_train]) & set(groupes.iloc[indices_test])
print("Adresses communes au train et au test :", len(communs))

print("Dimensions train :", train.shape)
print("Dimensions test :", test.shape)


print("\n7. Traitement des valeurs numeriques manquantes")

variables_numeriques = [
    "Distance", "Bedroom2", "Bathroom",
    "Car", "Landsize", "Lattitude",
    "Longtitude", "Propertycount"
]

for variable in variables_numeriques:

    avant_train = train[variable].isna().sum()
    avant_test = test[variable].isna().sum()

    mediane = train[variable].median()

    train[variable] = train[variable].fillna(mediane)
    test[variable] = test[variable].fillna(mediane)

    print("\nVariable :", variable)
    print("Mediane :", mediane)
    print("Valeurs remplacees train :",
          avant_train - train[variable].isna().sum())
    print("Valeurs remplacees test :",
          avant_test - test[variable].isna().sum())


print("\n8. Traitement des valeurs categorielles manquantes")

variables_categorielles = [
    "Postcode", "CouncilArea", "Regionname"
]

for variable in variables_categorielles:

    avant_train = train[variable].isna().sum()
    avant_test = test[variable].isna().sum()

    mode = train[variable].mode()[0]

    train[variable] = train[variable].fillna(mode)
    test[variable] = test[variable].fillna(mode)

    print("\nVariable :", variable)
    print("Mode :", mode)
    print("Valeurs remplacees train :",
          avant_train - train[variable].isna().sum())
    print("Valeurs remplacees test :",
          avant_test - test[variable].isna().sum())


print("\n9. Transformation logarithmique")

terrain_avant = train["Landsize"].copy()

print("Avant transformation :")
print(train["Landsize"].describe().round(2))

train["Landsize"] = np.log1p(train["Landsize"])
test["Landsize"] = np.log1p(test["Landsize"])

print("Apres transformation :")
print(train["Landsize"].describe().round(2))

print("Valeurs non nulles transformees train :", (terrain_avant != 0).sum())
print("Zeros avant et apres :", (terrain_avant == 0).sum(), (train["Landsize"] == 0).sum())

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

sns.boxplot(y=terrain_avant, ax=axes[0])
sns.boxplot(y=train["Landsize"], ax=axes[1])

axes[0].set_title("Terrain avant transformation")
axes[0].set_ylabel("Surface (m2)")

axes[1].set_title("Terrain apres transformation")
axes[1].set_ylabel("Logarithme de la surface")

plt.tight_layout()


print("\n10. Verification finale")

print("Dimensions initiales :", dimensions_initiales)

print("Dimensions finales train :", train.shape)
print("Dimensions finales test :", test.shape)

print("Nombre total de lignes conservees :",
      train.shape[0] + test.shape[0])

print("Nombre de lignes supprimees :",
      dimensions_initiales[0] - train.shape[0] - test.shape[0])

print("Valeurs manquantes train :",
      train.isna().sum().sum())

print("Valeurs manquantes test :",
      test.isna().sum().sum())

print("Manquants restants train :")
print(train.isna().sum()[train.isna().sum() > 0])

print("Manquants restants test :")
print(test.isna().sum()[test.isna().sum() > 0])

print("Doublons train :", train.duplicated().sum())
print("Doublons test :", test.duplicated().sum())


print("\n11. Enregistrement des donnees")

Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("rapport/captures").mkdir(parents=True, exist_ok=True)
fig.savefig("rapport/captures/cleaning_landsize.png", dpi=170, bbox_inches="tight")

train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

if plt.get_backend().lower() != "agg":
    plt.show()
